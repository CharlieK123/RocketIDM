"""Build the B2-Replicated Counterfactual Physics Truth Suite (>=1,200 screened
decisions + 180 verified 10-step rollout anchors) for the Production B2 IDM.

Every episode records BOTH clean 15 Hz RocketSim states AND exact Backblaze
async ~12 Hz car RBState + ~30 Hz env.dt jitter + b2_carball_f16 + B2 actor flags,
so we can grade any checkpoint on true 1-step RocketSim physics match and
10-step closed-loop rollout drift under REAL Backblaze replication!
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import pickle
import random
from time import perf_counter

import numpy as np
import torch

from actions import N_CLASSES, read_table
from diagnostics.counterfactual_diagnostics import (
    native_controls,
    near_tolerance,
    numeric_tolerance,
    ordered_cars,
    replay,
)
from diagnostics.gpu_counterfactual import restore_arena_into, serialize_arena
from diagnostics.gpu_features import round_states_for_bc_test
from diagnostics.replay_sweep import endpoints
from production_b2.b2_collect import (
    CAR_RB_CHOICES,
    CAR_RB_PROBS,
    NATIVE_STEP_CHOICES,
    NATIVE_STEP_PROBS,
    _assemble_b2_state,
    _copy_car_rb_slice,
    extract_actor_flags,
)
from production_b2.sampler import ContactAwareSampler
from simulation import AGENTS, Nexto, RocketSimEngine, TICKS_PER_DECISION, pack_state, reset

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = ROOT / "runs" / "production_b2" / "counterfactual_suite"
DEFAULT_NEXTO = ROOT / ".local" / "nexto"
_, TABLE = read_table(ROOT / "actions_279.csv")


def _run_cohort(
    cohort_id: int,
    cohort_name: str,
    explore: float,
    burst_prob: float,
    seed: int,
    episodes: int,
    ep_offset: int,
    stride: int,
    out_dir: Path,
    nexto_dir: Path,
    target_ground_anchors: int = 45,
    target_air_anchors: int = 45,
    horizon: int = 10,
) -> dict:
    torch.set_num_threads(1)
    ep_dir = out_dir / "episodes"
    ep_dir.mkdir(parents=True, exist_ok=True)

    bot = Nexto(nexto_dir)
    sampler = ContactAwareSampler(ROOT / "actions_279.csv", bot.table)
    controls_rs = native_controls(TABLE)

    engine = RocketSimEngine(rlbot_delay=False)
    reset(engine)
    scratch = engine._arena.clone()
    verify_arena = engine._arena.clone()

    counts = np.zeros(N_CLASSES, dtype=np.int64)
    random.seed(seed)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    picker = np.random.default_rng(seed + 100)

    rejected = dict(live=0, clone=0, alternative=0, repeated=0)
    rows = []
    anchors_saved = []
    n_ground_anchors = 0
    n_air_anchors = 0
    t0 = perf_counter()

    try:
        for i in range(episodes):
            ep_idx = ep_offset + i
            phase = int(picker.integers(stride))
            anchors = {}

            state = reset(engine)
            zero_ctrl = np.zeros((2, 8), dtype=np.float32)
            s0 = pack_state(state)
            a0, hit_team = extract_actor_flags(engine, zero_ctrl, 0)

            rb_buf = [_copy_car_rb_slice(s0, 0), _copy_car_rb_slice(s0, 1)]
            next_rb_tick = [int(rng.integers(4, 11)), int(rng.integers(4, 11))]
            native_ticks = [0]
            native_b2_states = [_assemble_b2_state(s0, rb_buf)]
            native_actors = [a0]
            native_hit_teams = [hit_team]
            next_native_tick = int(rng.choice(NATIVE_STEP_CHOICES, p=NATIVE_STEP_PROBS))

            clean_states = [s0]
            clean_actors = [a0]
            clean_hit_teams = [hit_team]
            labels_l, grounded_l, empty_l = [], [], []
            previous = zero_ctrl.copy()
            hold_bins = np.zeros(2, dtype=np.int64)
            hold_rem = np.zeros(2, dtype=np.int32)
            sim_tick = 0

            for t in range(300):
                if t % stride == phase:
                    anchors[t] = engine._arena.clone()
                cars = (engine._cars[AGENTS[0]], engine._cars[AGENTS[1]])
                init_cs = [c.get_state() for c in cars]
                on_ground_start = np.array([cs.is_on_ground for cs in init_cs], dtype=bool)
                g_all = np.array([cs.is_on_ground for cs in init_cs], dtype=bool)
                e_all = np.array([cs.boost <= 0.0 for cs in init_cs], dtype=bool)

                proposed = bot.decide(state, previous, beta=0.65)
                label = sampler.sample(
                    proposed,
                    on_ground_start,
                    explore,
                    rng,
                    counts,
                    hold_bins=hold_bins,
                    hold_remaining=hold_rem,
                    burst_prob=burst_prob,
                )
                ctrl = sampler.controls[label]
                inputs = dict(zip(AGENTS, ctrl[:, None, :], strict=True))

                for _tick in range(TICKS_PER_DECISION):
                    state = engine.step(inputs, {})
                    sim_tick += 1
                    cs_now = [c.get_state() for c in cars]
                    g_all &= [cs.is_on_ground for cs in cs_now]
                    e_all &= [cs.boost <= 0.0 for cs in cs_now]
                    if (sim_tick >= next_rb_tick[0]) or (sim_tick >= next_rb_tick[1]) or (sim_tick >= next_native_tick):
                        s_now = pack_state(state)
                        for p in (0, 1):
                            if sim_tick >= next_rb_tick[p]:
                                rb_buf[p] = _copy_car_rb_slice(s_now, p)
                                next_rb_tick[p] = sim_tick + int(rng.choice(CAR_RB_CHOICES, p=CAR_RB_PROBS))
                        if sim_tick >= next_native_tick:
                            a_now, hit_team = extract_actor_flags(engine, ctrl, hit_team)
                            native_ticks.append(sim_tick)
                            native_b2_states.append(_assemble_b2_state(s_now, rb_buf))
                            native_actors.append(a_now)
                            native_hit_teams.append(hit_team)
                            next_native_tick = sim_tick + int(rng.choice(NATIVE_STEP_CHOICES, p=NATIVE_STEP_PROBS))

                s_end = pack_state(state)
                a_end, hit_team = extract_actor_flags(engine, ctrl, hit_team)
                clean_states.append(s_end)
                clean_actors.append(a_end)
                clean_hit_teams.append(hit_team)
                labels_l.append(label)
                grounded_l.append(g_all)
                empty_l.append(e_all)
                np.add.at(counts, label, 1)
                previous = ctrl
                if state.goal_scored:
                    break

            if native_ticks[-1] < sim_tick:
                native_ticks.append(sim_tick)
                native_b2_states.append(_assemble_b2_state(clean_states[-1], rb_buf))
                native_actors.append(clean_actors[-1])
                native_hit_teams.append(clean_hit_teams[-1])

            T = len(labels_l)
            nt = np.asarray(native_ticks, dtype=np.int32)
            target_ticks = np.arange(T + 1, dtype=np.int32) * TICKS_PER_DECISION
            idx = np.clip(np.searchsorted(nt, target_ticks, side="left"), 0, len(nt) - 1)
            sampled_ticks = nt[idx]
            b2_dt = np.empty(T + 1, dtype=np.float32)
            b2_dt[0] = TICKS_PER_DECISION / 120.0
            b2_dt[1:] = (sampled_ticks[1:] - sampled_ticks[:-1]) / 120.0
            b2_states = round_states_for_bc_test(
                np.stack([native_b2_states[j] for j in idx], axis=0).astype(np.float32), "b2_carball_f16"
            )
            b2_actors = np.stack([native_actors[j] for j in idx], axis=0).astype(np.uint8)
            b2_hit = np.asarray([native_hit_teams[j] for j in idx], dtype=np.int8)

            states = np.asarray(clean_states, dtype=np.float32)
            labels = np.asarray(labels_l, dtype=np.int16)
            grounded_th = np.asarray(grounded_l, dtype=bool)
            empty_th = np.asarray(empty_l, dtype=bool)

            np.savez_compressed(
                ep_dir / f"ep-{ep_idx:04}.npz",
                states=states,
                actors=np.asarray(clean_actors, dtype=np.uint8),
                hit_team=np.asarray(clean_hit_teams, dtype=np.int8),
                b2_states=b2_states,
                b2_actors=b2_actors,
                b2_hit_team=b2_hit,
                b2_dt=b2_dt,
                labels=labels,
                grounded_throughout=grounded_th,
                empty_boost_throughout=empty_th,
                cohort=np.int8(cohort_id),
            )

            ground_only = grounded_th & (TABLE[labels, 5] == 0)
            flags = ground_only.astype(np.int8) + 2 * empty_th.astype(np.int8)

            for t, anchor in anchors.items():
                reference = replay(anchor.clone(), labels[t : t + 1], TABLE)[0]
                if not np.all(np.abs(reference - states[t + 1]) <= near_tolerance):
                    rejected["live"] += 2
                    continue
                if not np.all(
                    np.abs(reference - replay(anchor.clone(), labels[t : t + 1], TABLE)[0]) <= numeric_tolerance
                ):
                    rejected["repeated"] += 2
                    continue

                for p in range(2):
                    y_true = int(labels[t, p])
                    ends = endpoints(anchor, scratch, controls_rs, labels[t], p)
                    fit = np.all(np.abs(ends - reference) <= numeric_tolerance, axis=1)
                    if not fit[y_true]:
                        rejected["clone"] += 1
                        continue
                    alt_bin = int(picker.integers(N_CLASSES))
                    if alt_bin == y_true:
                        alt_bin = (alt_bin + 1) % N_CLASSES
                    alt = labels[t : t + 1].copy()
                    alt[0, p] = alt_bin
                    check = replay(anchor.clone(), alt, TABLE)[0]
                    if not np.all(np.abs(check - ends[alt_bin]) <= numeric_tolerance):
                        rejected["alternative"] += 1
                        continue
                    rows.append(
                        dict(
                            episode_idx=ep_idx,
                            cohort=cohort_id,
                            t=int(t),
                            player=p,
                            y_true=y_true,
                            condition=int(flags[t, p]),
                            is_added=bool(y_true in sampler.added),
                            fit=fit,
                            ends=ends.astype(np.float32),
                            reference=reference.astype(np.float32),
                        )
                    )

                if t + horizon <= len(labels) and (
                    n_ground_anchors < target_ground_anchors or n_air_anchors < target_air_anchors
                ):
                    blob = None
                    for p in range(2):
                        is_air = not bool(np.all(ground_only[t : t + horizon, p]))
                        if is_air and n_air_anchors >= target_air_anchors:
                            continue
                        if (not is_air) and n_ground_anchors >= target_ground_anchors:
                            continue
                        if blob is None:
                            blob = serialize_arena(anchor)
                            restore_arena_into(verify_arena, blob)
                            restored_traj = replay(verify_arena, labels[t : t + horizon], TABLE)
                            if not np.all(np.abs(restored_traj - states[t + 1 : t + horizon + 1]) <= near_tolerance):
                                blob = False
                        if blob is False:
                            break
                        anchors_saved.append(
                            dict(
                                episode_idx=ep_idx,
                                cohort=cohort_id,
                                t=int(t),
                                player=p,
                                horizon=horizon,
                                is_airborne=is_air,
                                arena_blob=blob,
                                true_bins=labels[t : t + horizon].copy(),
                                true_traj=restored_traj.astype(np.float32),
                            )
                        )
                        if is_air:
                            n_air_anchors += 1
                        else:
                            n_ground_anchors += 1

            if (i + 1) % 5 == 0 or i + 1 == episodes:
                dt = perf_counter() - t0
                print(
                    f"[b2_cf:{cohort_name}] {i + 1}/{episodes} eps | {len(rows)} screened | "
                    f"anchors g={n_ground_anchors} a={n_air_anchors} | {dt:.1f}s",
                    flush=True,
                )
    finally:
        engine.close()

    return dict(
        cohort_id=cohort_id,
        cohort_name=cohort_name,
        episodes=episodes,
        rejected=rejected,
        rows=rows,
        anchors=anchors_saved,
        seconds=round(perf_counter() - t0, 2),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--nexto-dir", type=Path, default=DEFAULT_NEXTO)
    parser.add_argument("--episodes-per-cohort", type=int, default=30)
    parser.add_argument("--stride", type=int, default=16)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    t0 = perf_counter()
    cfg = [
        (0, "native", 0.00, 0.00, 5301, args.episodes_per_cohort, 0),
        (1, "contact45", 0.45, 0.35, 5302, args.episodes_per_cohort, args.episodes_per_cohort),
    ]
    results = []
    with ProcessPoolExecutor(max_workers=2) as pool:
        futs = [
            pool.submit(_run_cohort, cid, cname, exp, bp, seed, eps, off, args.stride, args.output, args.nexto_dir)
            for cid, cname, exp, bp, seed, eps, off in cfg
        ]
        for f in futs:
            results.append(f.result())

    results.sort(key=lambda r: r["cohort_id"])
    all_rows = [row for r in results for row in r["rows"]]
    all_anchors = [a for r in results for a in r["anchors"]]

    np.savez_compressed(
        args.output / "truth.npz",
        episode_idx=np.array([r["episode_idx"] for r in all_rows], dtype=np.int32),
        cohort=np.array([r["cohort"] for r in all_rows], dtype=np.int8),
        t=np.array([r["t"] for r in all_rows], dtype=np.int32),
        player=np.array([r["player"] for r in all_rows], dtype=np.int8),
        y_true=np.array([r["y_true"] for r in all_rows], dtype=np.int16),
        condition=np.array([r["condition"] for r in all_rows], dtype=np.int8),
        is_added=np.array([r["is_added"] for r in all_rows], dtype=bool),
        fit=np.stack([r["fit"] for r in all_rows]).astype(bool),
        ends=np.stack([r["ends"] for r in all_rows]).astype(np.float32),
        reference=np.stack([r["reference"] for r in all_rows]).astype(np.float32),
    )
    with (args.output / "rollout_anchors.pkl").open("wb") as f:
        pickle.dump(all_anchors, f, protocol=pickle.HIGHEST_PROTOCOL)

    fit_all = np.stack([r["fit"] for r in all_rows])
    meta = {
        "total_seconds": round(perf_counter() - t0, 2),
        "total_screened": len(all_rows),
        "single_fit_count": int((fit_all.sum(axis=1) == 1).sum()),
        "multi_fit_count": int((fit_all.sum(axis=1) > 1).sum()),
        "rollout_anchors_total": len(all_anchors),
        "rollout_anchors_ground": sum(1 for a in all_anchors if not a["is_airborne"]),
        "rollout_anchors_airborne": sum(1 for a in all_anchors if a["is_airborne"]),
        "cohorts": {r["cohort_name"]: {"screened": len(r["rows"]), "rejected": r["rejected"]} for r in results},
    }
    (args.output / "suite_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
