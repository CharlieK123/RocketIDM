"""Fast 10-worker RocketSim collector for the Production Backblaze v2-15hz IDM.

Simulates Rocket League's exact verified asynchronous replication pipeline:
  - 120 Hz RocketSim physics stepped tick-by-tick
  - Per-car async ~12 Hz ReplicatedRBState buffer (~19% frozen rows on 15 Hz grid,
    matching shard_00000's dt_car histogram: 10t ~60%, 11t ~16%, 8t ~10%)
  - ~29 Hz native replay stream -> nearest-following 15 Hz searchsorted sampling
    (matching shard_00000's env.dt histogram + rare duplicate rows)
  - Row-exact B2 actor flags: jump_active, dodge_active, double_jump_active,
    boost_active, demolished, and ball hit_team_no
  - Contact-aware 279-bin exploration with smooth multi-step held-action bursts
  - Both all-tick equivalence flags (grounded_throughout, empty_boost_throughout)
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import random
from time import perf_counter

import numpy as np
import torch

from actions import N_CLASSES
from diagnostics.gpu_features import round_states_for_bc_test
from production_b2.sampler import ContactAwareSampler
from simulation import AGENTS, Nexto, RocketSimEngine, TICKS_PER_DECISION, pack_state, reset

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = ROOT / "runs" / "production_b2"
DEFAULT_NEXTO = ROOT / ".local" / "nexto"

# Empirical 120 Hz tick intervals matching shard_00000's verified distributions:
# 1. Native ~30 Hz replay stream steps (mostly 4 ticks -> ~58% 8-tick env.dt steps)
NATIVE_STEP_CHOICES = np.array([2, 3, 4, 5, 6, 7], dtype=np.int32)
NATIVE_STEP_PROBS = np.array([0.02, 0.06, 0.72, 0.11, 0.06, 0.03], dtype=np.float64)

# 2. Per-car async ReplicatedRBState interval in 120 Hz ticks (~19% frozen + ~60% 10-tick updates)
CAR_RB_CHOICES = np.array([8, 9, 10, 11, 12, 14, 18], dtype=np.int32)
CAR_RB_PROBS = np.array([0.14, 0.07, 0.57, 0.14, 0.05, 0.02, 0.01], dtype=np.float64)

# 10 training shards (~6,000 episodes = ~2.9M-3.0M labels) + 3 fixed holdouts
TRAIN_SHARDS = (
    ("train_w00_e15", 600, 0.15, 0.35, 5100),
    ("train_w01_e15", 600, 0.15, 0.35, 5101),
    ("train_w02_e15", 600, 0.15, 0.35, 5102),
    ("train_w03_e35", 600, 0.35, 0.35, 5103),
    ("train_w04_e35", 600, 0.35, 0.35, 5104),
    ("train_w05_e35", 600, 0.35, 0.35, 5105),
    ("train_w06_e35", 600, 0.35, 0.35, 5106),
    ("train_w07_e60", 600, 0.60, 0.40, 5107),
    ("train_w08_e60", 600, 0.60, 0.40, 5108),
    ("train_w09_e60", 600, 0.60, 0.40, 5109),
)

VAL_SHARDS = (
    ("val_native", 48, 0.00, 0.00, 5201),
    ("val_contact35", 48, 0.35, 0.35, 5202),
    ("val_contact55", 48, 0.55, 0.40, 5203),
)


def extract_actor_flags(engine: RocketSimEngine, applied_controls: np.ndarray, last_hit_team: int) -> tuple[np.ndarray, int]:
    """Read RocketSim actor flags matching Backblaze v2-15hz odd/even decoded booleans.

    Returns:
      actors[2, 5] uint8: [jump_active, dodge_active, double_jump_active, boost_active, demolished]
      hit_team int: 0=blue, 1=orange
    """
    cars = (engine._cars[AGENTS[0]], engine._cars[AGENTS[1]])
    arena_tick = int(engine._arena.tick_count)
    dj_starts = getattr(engine, "_b2_dj_start_tick", None)
    if dj_starts is None:
        dj_starts = [None, None]
        engine._b2_dj_start_tick = dj_starts

    out = np.zeros((2, 5), dtype=np.uint8)
    hit_team = last_hit_team
    best_hit_tick = -1
    for p, car in enumerate(cars):
        s = car.get_state()
        out[p, 0] = 1 if s.is_jumping else 0
        out[p, 1] = 1 if s.is_flipping else 0
        if s.has_double_jumped:
            if dj_starts[p] is None or arena_tick < dj_starts[p]:
                dj_starts[p] = arena_tick
            # Rocket League double_jump_active stays active for ~0.20s (24 ticks) from 2nd jump onset,
            # regardless of how long air_time_since_jump was since the first jump.
            out[p, 2] = 1 if (arena_tick - dj_starts[p] < 24) else 0
        else:
            dj_starts[p] = None
            out[p, 2] = 0
        out[p, 3] = 1 if (applied_controls[p, 6] > 0.5 and s.boost > 0.0) else 0
        out[p, 4] = 1 if s.is_demoed else 0
        if s.ball_hit_info.is_valid:
            ht = int(s.ball_hit_info.tick_count_when_hit)
            # Compare on RocketSim's lifetime arena clock (not episode-local RLGym tick_count)
            # and credit the most recent valid hit across both cars.
            if arena_tick - 2 <= ht <= arena_tick and ht >= best_hit_tick:
                best_hit_tick = ht
                hit_team = p
    return out, hit_team


def _copy_car_rb_slice(full_state: np.ndarray, p: int) -> np.ndarray:
    """Return the 15 rigid-body floats (pos, vel, ang_vel, fwd, up) for car p."""
    off = 9 + 16 * p
    return full_state[off : off + 15].copy()


def _assemble_b2_state(live_state: np.ndarray, rb_buf: list[np.ndarray]) -> np.ndarray:
    """Combine live ball & car boost with asynchronous ~12 Hz per-car RBState buffers."""
    out = live_state.copy()
    out[9:24] = rb_buf[0]
    out[25:40] = rb_buf[1]
    return out


def rollout_b2_episode(
    engine: RocketSimEngine,
    bot: Nexto,
    sampler: ContactAwareSampler,
    explore: float,
    burst_prob: float,
    beta: float,
    rng: np.random.Generator,
    counts: np.ndarray,
    episode_steps: int = 300,
) -> dict:
    """Run one 1v1 episode recording both clean 15 Hz states and exact B2-replicated states."""
    state = reset(engine)
    zero_ctrl = np.zeros((2, 8), dtype=np.float32)

    s0 = pack_state(state)
    a0, hit_team = extract_actor_flags(engine, zero_ctrl, 0)

    # Full 120 Hz history of (b2_assembled_state, actors, hit_team) at simulated ~29 Hz native frames
    rb_buf = [_copy_car_rb_slice(s0, 0), _copy_car_rb_slice(s0, 1)]
    next_rb_tick = [int(rng.integers(4, 11)), int(rng.integers(4, 11))]

    # Simulated ~29 Hz native replay ticks & snapshots
    native_ticks = [0]
    native_b2_states = [_assemble_b2_state(s0, rb_buf)]
    native_actors = [a0]
    native_hit_teams = [hit_team]
    next_native_tick = int(rng.choice(NATIVE_STEP_CHOICES, p=NATIVE_STEP_PROBS))

    # Clean 15 Hz snapshots (at exact tick 8*t)
    clean_states = [s0]
    clean_actors = [a0]
    clean_hit_teams = [hit_team]
    clean_ticks = [int(state.tick_count)]

    labels = []
    proposals = []
    grounded_th = []
    empty_th = []

    previous = zero_ctrl.copy()
    hold_bins = np.zeros(2, dtype=np.int64)
    hold_rem = np.zeros(2, dtype=np.int32)
    sim_tick = 0

    for _ in range(episode_steps):
        cars = (engine._cars[AGENTS[0]], engine._cars[AGENTS[1]])
        init_cs = [c.get_state() for c in cars]
        on_ground_start = np.array([cs.is_on_ground for cs in init_cs], dtype=bool)
        g_all = np.array([cs.is_on_ground for cs in init_cs], dtype=bool)
        e_all = np.array([cs.boost <= 0.0 for cs in init_cs], dtype=bool)

        proposed = bot.decide(state, previous, beta=beta)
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
        controls = sampler.controls[label]
        inputs = dict(zip(AGENTS, controls[:, None, :], strict=True))

        for _tick in range(TICKS_PER_DECISION):
            state = engine.step(inputs, {})
            sim_tick += 1
            cs_now = [c.get_state() for c in cars]
            g_all &= [cs.is_on_ground for cs in cs_now]
            e_all &= [cs.boost <= 0.0 for cs in cs_now]

            need_pack = (sim_tick >= next_rb_tick[0]) or (sim_tick >= next_rb_tick[1]) or (sim_tick >= next_native_tick)
            if need_pack:
                s_now = pack_state(state)
                for p in (0, 1):
                    if sim_tick >= next_rb_tick[p]:
                        rb_buf[p] = _copy_car_rb_slice(s_now, p)
                        next_rb_tick[p] = sim_tick + int(rng.choice(CAR_RB_CHOICES, p=CAR_RB_PROBS))
                if sim_tick >= next_native_tick:
                    a_now, hit_team = extract_actor_flags(engine, controls, hit_team)
                    native_ticks.append(sim_tick)
                    native_b2_states.append(_assemble_b2_state(s_now, rb_buf))
                    native_actors.append(a_now)
                    native_hit_teams.append(hit_team)
                    next_native_tick = sim_tick + int(rng.choice(NATIVE_STEP_CHOICES, p=NATIVE_STEP_PROBS))

        s_end = pack_state(state)
        a_end, hit_team = extract_actor_flags(engine, controls, hit_team)
        clean_states.append(s_end)
        clean_actors.append(a_end)
        clean_hit_teams.append(hit_team)
        clean_ticks.append(int(state.tick_count))
        labels.append(label)
        proposals.append(proposed)
        grounded_th.append(g_all)
        empty_th.append(e_all)
        np.add.at(counts, label, 1)
        previous = controls
        if state.goal_scored:
            break

    # Ensure final tick is present in native stream so searchsorted never falls short
    if native_ticks[-1] < sim_tick:
        native_ticks.append(sim_tick)
        native_b2_states.append(_assemble_b2_state(clean_states[-1], rb_buf))
        native_actors.append(clean_actors[-1])
        native_hit_teams.append(clean_hit_teams[-1])

    # Resample onto 15 Hz nominal 8-tick grid using exact Backblaze nearest-following searchsorted!
    T = len(labels)
    nt = np.asarray(native_ticks, dtype=np.int32)
    target_ticks = np.arange(T + 1, dtype=np.int32) * TICKS_PER_DECISION
    idx = np.clip(np.searchsorted(nt, target_ticks, side="left"), 0, len(nt) - 1)
    sampled_ticks = nt[idx]

    b2_dt = np.empty(T + 1, dtype=np.float32)
    b2_dt[0] = TICKS_PER_DECISION / 120.0
    b2_dt[1:] = (sampled_ticks[1:] - sampled_ticks[:-1]) / 120.0

    b2_states_raw = np.stack([native_b2_states[i] for i in idx], axis=0).astype(np.float32)
    b2_states_q = round_states_for_bc_test(b2_states_raw, "b2_carball_f16")
    b2_actors_arr = np.stack([native_actors[i] for i in idx], axis=0).astype(np.uint8)
    b2_hit_arr = np.asarray([native_hit_teams[i] for i in idx], dtype=np.int8)

    return {
        "states": np.asarray(clean_states, dtype=np.float32),
        "actors": np.asarray(clean_actors, dtype=np.uint8),
        "hit_team": np.asarray(clean_hit_teams, dtype=np.int8),
        "ticks": np.asarray(clean_ticks, dtype=np.int64),
        "b2_states": b2_states_q.astype(np.float32),
        "b2_actors": b2_actors_arr,
        "b2_hit_team": b2_hit_arr,
        "b2_dt": b2_dt,
        "labels": np.asarray(labels, dtype=np.int16),
        "proposals": np.asarray(proposals, dtype=np.int16),
        "grounded_throughout": np.asarray(grounded_th, dtype=bool),
        "empty_boost_throughout": np.asarray(empty_th, dtype=bool),
    }


def collect_shard(
    name: str,
    episodes: int,
    explore: float,
    burst_prob: float,
    seed: int,
    out_root: Path,
    nexto_dir: Path,
    beta: float = 0.65,
) -> dict:
    torch.set_num_threads(1)
    out_dir = out_root / name
    meta_path = out_dir / "collection.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text())
        if meta.get("episodes") == episodes and len(list(out_dir.glob("episode-*.npz"))) == episodes:
            print(f"[{name}] already complete ({episodes} eps, {meta['labels']:,} labels), skipping.", flush=True)
            return {"name": name, "skipped": True, **meta}

    out_dir.mkdir(parents=True, exist_ok=True)
    random.seed(seed)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    bot = Nexto(nexto_dir)
    sampler = ContactAwareSampler(ROOT / "actions_279.csv", bot.table)
    engine = RocketSimEngine(rlbot_delay=False)
    counts = np.zeros(N_CLASSES, dtype=np.int64)
    t0 = perf_counter()

    try:
        for ep in range(episodes):
            data = rollout_b2_episode(engine, bot, sampler, explore, burst_prob, beta, rng, counts)
            np.savez_compressed(out_dir / f"episode-{ep:05}.npz", **data)
            if (ep + 1) % 100 == 0 or ep + 1 == episodes:
                dt = perf_counter() - t0
                print(
                    f"[{name}] {ep + 1:3d}/{episodes} eps | {counts.sum():,} labels | "
                    f"{dt:.1f}s ({dt / (ep + 1):.2f}s/ep)",
                    flush=True,
                )
    finally:
        engine.close()

    summary = {
        "table_sha256": sampler.fingerprint,
        "nexto_to_bin": sampler.nexto_to_bin.tolist(),
        "added_ids": sampler.added.tolist(),
        "seed": seed,
        "exploration_probability": explore,
        "burst_probability": burst_prob,
        "contact_aware_sampler": True,
        "b2_async_replication": True,
        "nexto_beta": beta,
        "episodes": episodes,
        "ticks_per_decision": TICKS_PER_DECISION,
        "records_ground_contact": True,
        "records_empty_boost": True,
        "labels": int(counts.sum()),
        "nexto_bins_seen": int(np.count_nonzero(counts[sampler.nexto_to_bin])),
        "added_bins_seen": int(np.count_nonzero(counts[sampler.added])),
        "missing_added_ids": sampler.added[counts[sampler.added] == 0].tolist(),
        "bin_counts": counts.tolist(),
        "seconds": round(perf_counter() - t0, 2),
    }
    meta_path.write_text(json.dumps(summary, indent=2) + "\n")
    return {"name": name, "skipped": False, **summary}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--nexto-dir", type=Path, default=DEFAULT_NEXTO)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    all_specs = list(VAL_SHARDS) + list(TRAIN_SHARDS)
    t0 = perf_counter()
    results = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {
            pool.submit(collect_shard, name, eps, exp, bp, seed, args.output, args.nexto_dir): name
            for name, eps, exp, bp, seed in all_specs
        }
        for fut in as_completed(futs):
            res = fut.result()
            results[res["name"]] = {
                "episodes": res["episodes"],
                "labels": res["labels"],
                "explore": res["exploration_probability"],
                "nexto_bins_seen": res["nexto_bins_seen"],
                "added_bins_seen": res["added_bins_seen"],
                "missing_added": len(res["missing_added_ids"]),
                "seconds": res.get("seconds"),
            }
            print(f"DONE {res['name']}: {results[res['name']]}", flush=True)

    train_labels = sum(v["labels"] for k, v in results.items() if k.startswith("train_"))
    val_labels = sum(v["labels"] for k, v in results.items() if k.startswith("val_"))
    manifest = {
        "total_seconds": round(perf_counter() - t0, 2),
        "train_episodes": sum(v["episodes"] for k, v in results.items() if k.startswith("train_")),
        "train_labels": train_labels,
        "val_labels": val_labels,
        "splits": results,
    }
    (args.output / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
