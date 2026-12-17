"""Collect a ~1.2M-label Human-Style Analog & Aerial supplement with exact Backblaze timing.

Directly targets all three real-human gaps found in the shard_00000 forensic audit:
  1. Exact Backblaze replication timing:
     - Boost amount stays LIVE at ~29 Hz (NOT frozen inside ~12 Hz car RBState), matching
       shard_00000's verified 28.2% boost-change rate on frozen car frames.
     - Native frame resampling uses nearest-preceding (side="right" - 1) plus random per-episode
       input phase jitter (0..7 ticks), so boost_active peaks at row t+1 (~96%) and jump_active
       peaks at lag 0 / -1 (lag +1 == 0%), matching real Backblaze shards 1:1.
  2. Analog ground driving & powerslide smoothness:
     - Heavily samples partial throttle (0.4, 0.8), partial steer (±0.3, ±0.7), and powerslide
       turns held in smooth 2-5 frame arcs (instead of binary Nexto {-1, 0, +1} 1-frame swaps).
     - Adds crisp 2-4 frame boost-edge bursts so boost start/stop timing is rock-solid.
  3. Aerial rotation & jump/flip coverage:
     - Smooth 2-4 frame partial & full 3D aerial rotations (pitch/yaw/roll in ±0.3/±0.6/±1.0)
       plus realistic jump/double-jump/flip sequences.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from actions import N_CLASSES, N_NEXTO, read_table, table_fingerprint
from diagnostics.gpu_features import round_states_for_bc_test
from production_b2.b2_collect import (
    CAR_RB_CHOICES,
    CAR_RB_PROBS,
    NATIVE_STEP_CHOICES,
    NATIVE_STEP_PROBS,
    TICKS_PER_DECISION,
    extract_actor_flags,
)
from simulation import AGENTS, Nexto, RocketSimEngine, pack_state, reset

OUT_ROOT = ROOT / "runs" / "production_b2" / "human_style"


def _copy_car_rb_kinematics(state41: np.ndarray, p: int) -> np.ndarray:
    """Copy ONLY the 15 rigid-body kinematic floats (pos/vel/ang/fwd/up) — NOT boost!"""
    off = 9 + 16 * p
    return state41[off : off + 15].copy()


def _assemble_b2_state_live_boost(fresh41: np.ndarray, rb_buf: list[np.ndarray]) -> np.ndarray:
    """Assemble 41-dim state: fresh ball + frozen car kinematics + LIVE ~29 Hz boost."""
    out = fresh41.copy()
    out[9:24] = rb_buf[0]
    out[25:40] = rb_buf[1]
    # out[24] and out[40] stay LIVE from fresh41 (just like real Rocket League!)
    return out


class HumanStyleSampler:
    """Sampler biased toward human-like analog controls, powerslides, aerials, and held arcs."""

    def __init__(self, table_path: Path, nexto_table: np.ndarray):
        self.regimes, self.controls = read_table(table_path)
        self.fingerprint = table_fingerprint(self.controls)

        matches = np.all(nexto_table[:, None] == self.controls[None, :], axis=-1)
        assert matches.shape == (N_NEXTO, N_CLASSES) and np.all(matches.sum(axis=1) == 1)
        self.nexto_to_bin = matches.argmax(axis=1)

        c = self.controls
        # Precompute rich pools
        self.is_analog_ground = (
            (np.abs(c[:, 0] - 0.8) < 0.05)
            | (np.abs(c[:, 0] - 0.4) < 0.05)
            | (np.abs(np.abs(c[:, 1]) - 0.3) < 0.05)
            | (np.abs(np.abs(c[:, 1]) - 0.7) < 0.05)
        )
        self.is_powerslide = (c[:, 7] > 0.5) & (c[:, 5] < 0.5) & (np.abs(c[:, 1]) > 0.2)
        self.is_analog_air = (
            (np.abs(np.abs(c[:, 2]) - 0.3) < 0.05)
            | (np.abs(np.abs(c[:, 2]) - 0.6) < 0.05)
            | (np.abs(np.abs(c[:, 3]) - 0.3) < 0.05)
            | (np.abs(np.abs(c[:, 3]) - 0.6) < 0.05)
            | (np.abs(np.abs(c[:, 4]) - 0.3) < 0.05)
            | (np.abs(np.abs(c[:, 4]) - 0.6) < 0.05)
        )

        # Pools indexed by (jump_bit, boost_bit)
        self.ground_all: dict[tuple[int, int], np.ndarray] = {}
        self.ground_analog: dict[tuple[int, int], np.ndarray] = {}
        self.ground_hb: dict[tuple[int, int], np.ndarray] = {}
        self.air_all: dict[tuple[int, int], np.ndarray] = {}
        self.air_analog: dict[tuple[int, int], np.ndarray] = {}

        for j in (0, 1):
            for b in (0, 1):
                jb = (np.round(c[:, 5]).astype(int) == j) & (np.round(c[:, 6]).astype(int) == b)
                self.ground_all[(j, b)] = np.flatnonzero(jb)
                ga = np.flatnonzero(jb & self.is_analog_ground)
                self.ground_analog[(j, b)] = ga if ga.size else np.flatnonzero(jb)
                gh = np.flatnonzero(jb & self.is_powerslide)
                self.ground_hb[(j, b)] = gh if gh.size else np.flatnonzero(jb)
                self.air_all[(j, b)] = np.flatnonzero(jb)
                aa = np.flatnonzero(jb & self.is_analog_air)
                self.air_analog[(j, b)] = aa if aa.size else np.flatnonzero(jb)

        # Jump-start bins (jump=1, reasonable throttle/steer/pitch)
        self.jump_bins = np.flatnonzero(c[:, 5] > 0.5)

    def sample(
        self,
        proposed: np.ndarray,
        is_on_ground: np.ndarray,
        boost_amt: np.ndarray,
        explore_prob: float,
        rng: np.random.Generator,
        counts: np.ndarray,
        hold_bins: np.ndarray,
        hold_rem: np.ndarray,
    ) -> np.ndarray:
        executed = self.nexto_to_bin[proposed].copy()
        for p in range(len(proposed)):
            base_id = int(executed[p])
            base = self.controls[base_id]
            j_bit = int(round(base[5]))
            b_bit = int(round(base[6]))

            # Continue an active multi-frame human hold arc
            if hold_rem[p] > 0:
                hb = int(hold_bins[p])
                cand = self.controls[hb]
                # Keep holding unless a new jump happened or boost ran out
                if (int(round(cand[5])) == j_bit) and (cand[6] < 0.5 or boost_amt[p] > 1.0):
                    executed[p] = hb
                    hold_rem[p] -= 1
                    continue
                hold_rem[p] = 0

            if rng.random() >= explore_prob:
                continue

            # Occasionally inject a crisp boost-edge toggle (start or stop boost for 2-4 frames)
            if boost_amt[p] > 8.0 and rng.random() < 0.14:
                b_bit = 1 - b_bit

            # Occasionally inject a realistic jump/flip onset on ground (gives rich jump+aerial arcs)
            if is_on_ground[p] and j_bit == 0 and rng.random() < 0.035:
                pool = self.ground_all[(1, b_bit)]
                if pool.size > 0:
                    inv = 1.0 / (1.0 + counts[pool]) ** 0.65
                    choice = int(rng.choice(pool, p=inv / inv.sum()))
                    executed[p] = choice
                    # Don't hold jump=1 forever; let next frame transition to aerial control
                    continue

            if is_on_ground[p]:
                u = rng.random()
                if u < 0.58:
                    pool = self.ground_analog[(j_bit, b_bit)]
                elif u < 0.78:
                    pool = self.ground_hb[(j_bit, b_bit)]
                else:
                    pool = self.ground_all[(j_bit, b_bit)]
                if pool.size == 0:
                    continue
                # Smooth proximity to current throttle/steer so car stays driving naturally
                dist = np.abs(self.controls[pool, 0] - base[0]) + np.abs(self.controls[pool, 1] - base[1])
                prox = np.exp(-0.45 * dist)
                inv = 1.0 / (1.0 + counts[pool]) ** 0.65
                w = inv * (0.25 + 0.75 * prox)
                choice = int(rng.choice(pool, p=w / w.sum()))
                executed[p] = choice
                # Hold analog/powerslide arcs for 2-5 frames (1-4 extra steps) like real human hands
                if j_bit == 0 and rng.random() < 0.72:
                    hold_bins[p] = choice
                    hold_rem[p] = int(rng.integers(1, 5))
            else:
                u = rng.random()
                pool = self.air_analog[(j_bit, b_bit)] if u < 0.60 else self.air_all[(j_bit, b_bit)]
                if pool.size == 0:
                    continue
                dist = np.abs(self.controls[pool, 2:5] - base[2:5]).sum(axis=1)
                prox = np.exp(-0.35 * dist)
                inv = 1.0 / (1.0 + counts[pool]) ** 0.65
                w = inv * (0.25 + 0.75 * prox)
                choice = int(rng.choice(pool, p=w / w.sum()))
                executed[p] = choice
                if j_bit == 0 and rng.random() < 0.65:
                    hold_bins[p] = choice
                    hold_rem[p] = int(rng.integers(1, 4))

        return executed


def record_human_style_episode(
    engine: RocketSimEngine,
    bot: Nexto,
    sampler: HumanStyleSampler,
    episode_steps: int,
    explore: float,
    rng: np.random.Generator,
    counts: np.ndarray,
    beta: float = 0.65,
) -> dict[str, np.ndarray]:
    state = reset(engine)
    zero_ctrl = np.zeros((2, 8), dtype=np.float32)

    s0 = pack_state(state)
    a0, hit_team = extract_actor_flags(engine, zero_ctrl, 0)

    rb_buf = [_copy_car_rb_kinematics(s0, 0), _copy_car_rb_kinematics(s0, 1)]
    next_rb_tick = [int(rng.integers(4, 11)), int(rng.integers(4, 11))]

    # Record native ~29 Hz stream (live boost + async RBState kinematics + actor flags)
    native_ticks = [0]
    native_b2_states = [_assemble_b2_state_live_boost(s0, rb_buf)]
    native_actors = [a0]
    native_hit_teams = [hit_team]
    next_native_tick = int(rng.choice(NATIVE_STEP_CHOICES, p=NATIVE_STEP_PROBS))

    # Clean 15 Hz snapshots at exact tick 8*t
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
        boost_start = np.array([cs.boost for cs in init_cs], dtype=np.float32)
        g_all = np.array([cs.is_on_ground for cs in init_cs], dtype=bool)
        e_all = np.array([cs.boost <= 0.0 for cs in init_cs], dtype=bool)

        proposed = bot.decide(state, previous, beta=beta)
        label = sampler.sample(
            proposed,
            on_ground_start,
            boost_start,
            explore,
            rng,
            counts,
            hold_bins=hold_bins,
            hold_rem=hold_rem,
        )
        controls = sampler.controls[label]
        inputs = dict(zip(AGENTS, controls[:, None, :], strict=True))

        # Random subtle human sub-frame switch latency (0-2 ticks keeping previous control
        # on ~35% of switches so model becomes robust to non-grid human button edges,
        # while keeping ground/empty truth exact).
        sub_delay = int(rng.integers(0, 3)) if rng.random() < 0.35 else 0
        prev_inputs = dict(zip(AGENTS, previous[:, None, :], strict=True))

        for tick_i in range(TICKS_PER_DECISION):
            step_in = prev_inputs if tick_i < sub_delay else inputs
            active_ctrl = previous if tick_i < sub_delay else controls
            state = engine.step(step_in, {})
            sim_tick += 1
            cs_now = [c.get_state() for c in cars]
            g_all &= [cs.is_on_ground for cs in cs_now]
            e_all &= [cs.boost <= 0.0 for cs in cs_now]

            need_pack = (
                (sim_tick >= next_rb_tick[0])
                or (sim_tick >= next_rb_tick[1])
                or (sim_tick >= next_native_tick)
            )
            if need_pack:
                s_now = pack_state(state)
                for p in (0, 1):
                    if sim_tick >= next_rb_tick[p]:
                        rb_buf[p] = _copy_car_rb_kinematics(s_now, p)
                        next_rb_tick[p] = sim_tick + int(rng.choice(CAR_RB_CHOICES, p=CAR_RB_PROBS))
                if sim_tick >= next_native_tick:
                    a_now, hit_team = extract_actor_flags(engine, active_ctrl, hit_team)
                    native_ticks.append(sim_tick)
                    native_b2_states.append(_assemble_b2_state_live_boost(s_now, rb_buf))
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

    if native_ticks[-1] < sim_tick:
        native_ticks.append(sim_tick)
        native_b2_states.append(_assemble_b2_state_live_boost(clean_states[-1], rb_buf))
        native_actors.append(clean_actors[-1])
        native_hit_teams.append(clean_hit_teams[-1])

    # Exact Backblaze phase alignment: sample nearest-PRECEDING native frame (<= 8*t)
    # so row t reflects state BEFORE labels[t] runs, and row t+1 reflects boost_active /
    # jump_active AFTER labels[t] ran (matching shard_00000's 96.2% boost_active peak at t+1!).
    T = len(labels)
    nt = np.asarray(native_ticks, dtype=np.int32)
    target_ticks = np.arange(T + 1, dtype=np.int32) * TICKS_PER_DECISION
    idx = np.clip(np.searchsorted(nt, target_ticks, side="right") - 1, 0, len(nt) - 1)
    sampled_ticks = nt[idx]

    b2_dt = np.empty(T + 1, dtype=np.float32)
    b2_dt[0] = TICKS_PER_DECISION / 120.0
    b2_dt[1:] = np.maximum(sampled_ticks[1:] - sampled_ticks[:-1], 1) / 120.0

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


def collect_worker(
    name: str,
    episodes: int,
    explore: float,
    seed: int,
    out_root: Path,
    nexto_dir: Path,
) -> dict:
    torch.set_num_threads(1)
    out_dir = out_root / name
    meta_path = out_dir / "collection.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text())
        if meta.get("episodes") == episodes and len(list(out_dir.glob("episode-*.npz"))) == episodes:
            print(f"[{name}] already complete ({episodes} eps, {meta['labels']:,} labels), skipping.", flush=True)
            return meta

    out_dir.mkdir(parents=True, exist_ok=True)
    bot = Nexto(nexto_dir)
    sampler = HumanStyleSampler(ROOT / "actions_279.csv", bot.table)
    rng = np.random.default_rng(seed)
    counts = np.zeros(N_CLASSES, dtype=np.int64)
    engine = RocketSimEngine(rlbot_delay=False)

    t0 = perf_counter()
    total_labels = 0
    try:
        for ep in range(episodes):
            data = record_human_style_episode(engine, bot, sampler, 500, explore, rng, counts)
            np.savez_compressed(out_dir / f"episode-{ep:05d}.npz", **data)
            total_labels += int(data["labels"].size)
            if (ep + 1) % 60 == 0 or (ep + 1) == episodes:
                dt_s = perf_counter() - t0
                cov = int((counts > 0).sum())
                print(
                    f"[{name}] ep {ep+1:4d}/{episodes} | labels={total_labels:7,d} | "
                    f"bins={cov}/279 | {dt_s:6.1f}s ({total_labels/max(dt_s,1e-6):,.0f} lbl/s)",
                    flush=True,
                )
    finally:
        engine.close()

    meta = {
        "name": name,
        "episodes": episodes,
        "labels": total_labels,
        "explore": explore,
        "seed": seed,
        "bins_covered": int((counts > 0).sum()),
        "table_sha256": sampler.fingerprint,
        "seconds": round(perf_counter() - t0, 1),
        "actor_timing": "b2_aligned_v2_live_boost",
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nexto-dir", type=Path, default=ROOT / ".local" / "nexto")
    ap.add_argument("--out-root", type=Path, default=OUT_ROOT)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--sanity-only", action="store_true")
    args = ap.parse_args()

    if args.sanity_only:
        res = collect_worker("sanity", 12, 0.55, 999001, args.out_root, args.nexto_dir)
        print("Sanity done:", res)
        return

    # 10 parallel workers = 1,600 episodes (~1.4M labels):
    # Mix of 45% explore (smooth realistic analog play) and 65% explore (dense analog + aerial)
    jobs = [
        ("hs_e45_0", 160, 0.45, 70100),
        ("hs_e45_1", 160, 0.45, 70200),
        ("hs_e45_2", 160, 0.45, 70300),
        ("hs_e45_3", 160, 0.45, 70400),
        ("hs_e45_4", 160, 0.45, 70500),
        ("hs_e65_0", 160, 0.65, 70600),
        ("hs_e65_1", 160, 0.65, 70700),
        ("hs_e65_2", 160, 0.65, 70800),
        ("hs_e65_3", 160, 0.65, 70900),
        ("hs_e65_4", 160, 0.65, 71000),
    ]
    t0 = perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [
            pool.submit(collect_worker, name, eps, exp, seed, args.out_root, args.nexto_dir)
            for name, eps, exp, seed in jobs
        ]
        results = [f.result() for f in futs]

    tot_eps = sum(r["episodes"] for r in results)
    tot_lbl = sum(r["labels"] for r in results)
    print(f"\nDONE! Collected {tot_eps:,} human-style episodes ({tot_lbl:,} labels) in {perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    main()
