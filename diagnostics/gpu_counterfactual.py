"""Build the fixed Counterfactual Physics Truth Suite (>=1,000 screened decisions)
and 5-10-step RocketSim rollout anchors for the RTX 3060 GPU experiment.

Every GPU model checkpoint can be evaluated on this exact saved fit[N, 279]
truth table and ends[N, 279, 41] tensor without re-running the 279-bin sweep.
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
import RocketSim as rs
import torch

from actions import ActionSpace, N_CLASSES, read_table
from diagnostics.accuracy import MASKS
from diagnostics.counterfactual_diagnostics import (
    native_controls,
    near_tolerance,
    numeric_tolerance,
    ordered_cars,
    replay,
)
from diagnostics.observability import BETA, RecordActor, rollout
from diagnostics.policy_ambiguity import distribution
from diagnostics.replay_sweep import endpoints
from simulation import Nexto, RocketSimEngine, reset

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = ROOT / "runs" / "gpu_3060" / "counterfactual_suite"
DEFAULT_NEXTO = ROOT / ".local" / "nexto"
_, TABLE = read_table(ROOT / "actions_279.csv")

CAR_SCALARS = (
    "is_on_ground",
    "wheels_with_contact",
    "has_jumped",
    "has_double_jumped",
    "has_flipped",
    "jump_time",
    "flip_time",
    "is_flipping",
    "is_jumping",
    "air_time",
    "air_time_since_jump",
    "boost",
    "time_spent_boosting",
    "is_supersonic",
    "supersonic_time",
    "handbrake_val",
    "is_auto_flipping",
    "auto_flip_timer",
    "auto_flip_torque_scale",
    "has_world_contact",
    "car_contact_cooldown_timer",
    "is_demoed",
    "demo_respawn_timer",
    "boosting_time",
)


def _dump_vec(v) -> np.ndarray:
    return np.array([v.x, v.y, v.z], dtype=np.float32)


def _dump_mat(m) -> np.ndarray:
    return np.array([_dump_vec(m.forward), _dump_vec(m.right), _dump_vec(m.up)], dtype=np.float32)


def _dump_controls(c) -> tuple:
    return (
        float(c.throttle),
        float(c.steer),
        float(c.pitch),
        float(c.yaw),
        float(c.roll),
        bool(c.jump),
        bool(c.boost),
        bool(c.handbrake),
    )


def serialize_arena(arena) -> dict:
    b = arena.ball.get_state()
    ball = dict(
        pos=_dump_vec(b.pos),
        vel=_dump_vec(b.vel),
        ang_vel=_dump_vec(b.ang_vel),
        rot_mat=_dump_mat(b.rot_mat),
    )
    cars = []
    for c in ordered_cars(arena):
        s = c.get_state()
        cd = dict(
            team=int(c.team),
            pos=_dump_vec(s.pos),
            vel=_dump_vec(s.vel),
            ang_vel=_dump_vec(s.ang_vel),
            rot_mat=_dump_mat(s.rot_mat),
            flip_rel_torque=_dump_vec(s.flip_rel_torque),
            world_contact_normal=_dump_vec(s.world_contact_normal),
            last_controls=_dump_controls(s.last_controls),
        )
        for k in CAR_SCALARS:
            v = getattr(s, k)
            if k == "wheels_with_contact":
                cd[k] = tuple(bool(x) for x in v)
            elif isinstance(v, bool):
                cd[k] = bool(v)
            else:
                cd[k] = float(v)
        cars.append(cd)
    pads = [(bool(p.get_state().is_active), float(p.get_state().cooldown)) for p in arena.get_boost_pads()]
    return dict(ball=ball, cars=cars, pads=pads)


def restore_arena_into(arena, blob: dict) -> None:
    configs = [(c.team, c.get_config()) for c in ordered_cars(arena)]
    for c in arena.get_cars():
        arena.remove_car(c)
    b = arena.ball.get_state()
    b.pos = rs.Vec(*blob["ball"]["pos"])
    b.vel = rs.Vec(*blob["ball"]["vel"])
    b.ang_vel = rs.Vec(*blob["ball"]["ang_vel"])
    rm = blob["ball"]["rot_mat"]
    b.rot_mat = rs.RotMat(rs.Vec(*rm[0]), rs.Vec(*rm[1]), rs.Vec(*rm[2]))
    arena.ball.set_state(b)
    for (team, cfg), cd in zip(configs, blob["cars"], strict=True):
        c = arena.add_car(team, cfg)
        s = c.get_state()
        s.pos = rs.Vec(*cd["pos"])
        s.vel = rs.Vec(*cd["vel"])
        s.ang_vel = rs.Vec(*cd["ang_vel"])
        rm = cd["rot_mat"]
        s.rot_mat = rs.RotMat(rs.Vec(*rm[0]), rs.Vec(*rm[1]), rs.Vec(*rm[2]))
        for k in CAR_SCALARS:
            setattr(s, k, cd[k])
        s.flip_rel_torque = rs.Vec(*cd["flip_rel_torque"])
        s.world_contact_normal = rs.Vec(*cd["world_contact_normal"])
        lc = rs.CarControls()
        (
            lc.throttle,
            lc.steer,
            lc.pitch,
            lc.yaw,
            lc.roll,
            lc.jump,
            lc.boost,
            lc.handbrake,
        ) = cd["last_controls"]
        s.last_controls = lc
        c.set_state(s)
    for p, (act, cd) in zip(arena.get_boost_pads(), blob["pads"], strict=True):
        ps = p.get_state()
        ps.is_active = act
        ps.cooldown = cd
        p.set_state(ps)


def _run_cohort(
    cohort_id: int,
    cohort_name: str,
    explore: float,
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
    bot.actor = RecordActor(bot.actor)
    space = ActionSpace.load(ROOT / "actions_279.csv", ROOT / "substitutions.json", bot.table)
    controls = native_controls(TABLE)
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
            anchors = {}
            phase = int(picker.integers(stride))

            def capture(t, arena):
                if t % stride == phase:
                    anchors[t] = arena.clone()

            initial_counts = counts.copy()
            data = rollout(
                engine,
                bot,
                space,
                explore,
                rng,
                counts,
                int(picker.integers(16)),
                0,
                capture=capture,
            )
            states = np.asarray(data["states"], dtype=np.float32)
            labels = np.asarray(data["labels"], dtype=np.int16)
            proposals = np.asarray(data["proposals"], dtype=np.int16)
            proposal_probs = np.asarray(data["proposal_probs"], dtype=np.float32)
            grounded_th = np.asarray(data["grounded_throughout"], dtype=bool)
            empty_th = np.asarray(data["empty_boost_throughout"], dtype=bool)

            np.savez_compressed(
                ep_dir / f"ep-{ep_idx:04}.npz",
                states=states,
                ticks=np.asarray(data["ticks"], dtype=np.int64),
                labels=labels,
                proposals=proposals,
                proposal_probs=proposal_probs,
                grounded_throughout=grounded_th,
                empty_boost_throughout=empty_th,
                cohort=np.int8(cohort_id),
                explore=np.float32(explore),
            )

            hist = np.zeros((len(labels), N_CLASSES), dtype=np.int64)
            np.add.at(hist, (np.arange(len(labels))[:, None], labels), 1)
            prob = distribution(proposal_probs, initial_counts + hist.cumsum(0) - hist, space, explore)

            ground_only = grounded_th & (TABLE[labels, 5] == 0)
            flags = ground_only.astype(np.int8) + 2 * empty_th.astype(np.int8)

            for t, anchor in anchors.items():
                reference = replay(anchor.clone(), labels[t : t + 1], TABLE)[0]
                if not np.all(np.abs(reference - states[t + 1]) <= near_tolerance):
                    rejected["live"] += 2
                    continue
                if not np.all(
                    np.abs(reference - replay(anchor.clone(), labels[t : t + 1], TABLE)[0])
                    <= numeric_tolerance
                ):
                    rejected["repeated"] += 2
                    continue

                cars_at_t = ordered_cars(anchor)
                grounded_start = [bool(c.get_state().is_on_ground) for c in cars_at_t]

                for p in range(2):
                    y_true = int(labels[t, p])
                    ends = endpoints(anchor, scratch, controls, labels[t], p)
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
                            grounded_start=grounded_start[p],
                            is_added=bool(y_true in space.added),
                            fit=fit,
                            ends=ends.astype(np.float32),
                            reference=reference.astype(np.float32),
                            prior=prob[t, p].astype(np.float64),
                        )
                    )

                # Optionally capture verified 10-step rollout anchor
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
                            true_bins = labels[t : t + horizon]
                            restored_traj = replay(verify_arena, true_bins, TABLE)
                            live_traj = states[t + 1 : t + horizon + 1]
                            if not np.all(np.abs(restored_traj - live_traj) <= near_tolerance):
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
                    f"[cf:{cohort_name}] {i + 1}/{episodes} eps | {len(rows)} screened | "
                    f"anchors g={n_ground_anchors} a={n_air_anchors} | rejected={rejected} | {dt:.1f}s",
                    flush=True,
                )
    finally:
        engine.close()

    return dict(
        cohort_id=cohort_id,
        cohort_name=cohort_name,
        explore=explore,
        seed=seed,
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
    cohorts_cfg = [
        (0, "native", 0.00, 3301, args.episodes_per_cohort, 0),
        (1, "swap45", 0.45, 3302, args.episodes_per_cohort, args.episodes_per_cohort),
    ]

    results = []
    with ProcessPoolExecutor(max_workers=2) as pool:
        futs = [
            pool.submit(
                _run_cohort, cid, cname, exp, seed, eps, offset, args.stride, args.output, args.nexto_dir
            )
            for cid, cname, exp, seed, eps, offset in cohorts_cfg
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
        grounded_start=np.array([r["grounded_start"] for r in all_rows], dtype=bool),
        is_added=np.array([r["is_added"] for r in all_rows], dtype=bool),
        fit=np.stack([r["fit"] for r in all_rows]).astype(bool),
        ends=np.stack([r["ends"] for r in all_rows]).astype(np.float32),
        reference=np.stack([r["reference"] for r in all_rows]).astype(np.float32),
        prior=np.stack([r["prior"] for r in all_rows]).astype(np.float64),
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
        "cohorts": {
            r["cohort_name"]: {
                "episodes": r["episodes"],
                "explore": r["explore"],
                "seed": r["seed"],
                "screened": len(r["rows"]),
                "rejected": r["rejected"],
                "anchors": len(r["anchors"]),
                "seconds": r["seconds"],
            }
            for r in results
        },
    }
    (args.output / "suite_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
