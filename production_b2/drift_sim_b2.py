"""Open-loop RocketSim drift simulator for uploaded Backblaze v2-15hz-idm labels.

Directly tests the ACTUAL uploaded `v2-15hz-idm/{gc,champ3}/*.idm.npz.zst` action targets
(zero model inference!) by comparing:
  - Ground-truth human state rollout: `state[t0 .. t0 + H]` from `v2-15hz/*.zst`
  vs
  - State init at `t0` + open-loop RocketSim action rollout (NO state resets!) across
    horizons H = 1, 3, 5, 10, 15 steps (~0.07s, 0.20s, 0.33s, 0.67s, 1.00s).

Evaluates 4 arms on the exact same real human anchors:
  1. `idm_top1`:        Both cars replay uploaded `top1[:, 0]` & `top1[:, 1]`.
  2. `idm_top5_sample`: Target car samples each step from renormalized uploaded `topk_probs`
                        (simulates a stochastic BC policy trained with Top-5 soft CE).
  3. `coast`:           Target car executes zero controls (inertia-only baseline).
  4. `oracle_279`:      Greedy per-step 279-bin RocketSim oracle (irreducible UE3/f16/
                        hidden-state floor, evaluated on horizons 1, 3, 5).

Reports position drift (uu), velocity drift (uu/s), heading error (deg), and boost drift
split by:
  - `gc` vs `champ3`
  - Player (`col 0`) vs Opponent (`col 1`)
  - Ground (floor/wall/ceiling) vs Air
  - Exact-tick (fresh RBState endpoints) AND ±2-tick (±16.7ms) time-aligned drift
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import RocketSim as rs
import zstandard as zstd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from actions import read_table
from diagnostics.gpu_features import ARENA_X, ARENA_Y, ARENA_Z, CORNER_SUM, _rotation_frame
from production_b2.b2_features import shard_to_b2_inputs
from production_b2.label_shards import B2Client
from rlgym.rocket_league.sim import RocketSimEngine
from simulation import reset

_, TABLE = read_table(ROOT / "actions_279.csv")
TABLE = TABLE.astype(np.float32)


def _make_rs_controls(row: np.ndarray) -> rs.CarControls:
    cc = rs.CarControls()
    cc.throttle = float(row[0])
    cc.steer = float(row[1])
    cc.pitch = float(row[2])
    cc.yaw = float(row[3])
    cc.roll = float(row[4])
    cc.jump = bool(row[5] > 0.5)
    cc.boost = bool(row[6] > 0.5)
    cc.handbrake = bool(row[7] > 0.5)
    return cc


RS_TABLE = [_make_rs_controls(TABLE[i]) for i in range(len(TABLE))]
RS_COAST = _make_rs_controls(np.zeros(8, dtype=np.float32))


def detect_surface_contact(pos: np.ndarray, up: np.ndarray) -> tuple[bool, str]:
    x, y, z = float(pos[0]), float(pos[1]), float(pos[2])
    ux, uy, uz = float(up[0]), float(up[1]), float(up[2])
    if z < 28.0 and uz > 0.85:
        return True, "floor"
    if (ARENA_Z - z) < 30.0 and uz < -0.85:
        return True, "ceiling"
    if (ARENA_X - abs(x)) < 35.0 and ((-np.sign(x) * ux) > 0.80):
        return True, "wall"
    if (ARENA_Y - abs(y)) < 35.0 and (abs(x) > 893.0 or z > 642.0) and ((-np.sign(y) * uy) > 0.80):
        return True, "wall"
    d_corner = (CORNER_SUM - (abs(x) + abs(y))) / np.sqrt(2.0)
    if d_corner < 38.0:
        nx = -np.sign(x) / np.sqrt(2.0)
        ny = -np.sign(y) / np.sqrt(2.0)
        if (nx * ux + ny * uy) > 0.80:
            return True, "wall"
    if z < 180.0 and (ARENA_X - abs(x) < 220.0 or ARENA_Y - abs(y) < 220.0) and uz > 0.15:
        return False, "ramp"
    return False, "air"


def init_arena_from_state(ar, cars, s41: np.ndarray, actors_row: np.ndarray) -> None:
    """Initialize RocketSim ball + both cars cleanly from a single real human frame.

    Constructs fresh BallState / CarState instances (and resets boost pads) so zero
    hidden state (last_controls.jump, flip_rel_torque, air timers, pad cooldowns)
    can leak from prior rollouts or candidate evaluations.
    """
    b = rs.BallState()
    b.pos = rs.Vec(float(s41[0]), float(s41[1]), float(s41[2]))
    b.vel = rs.Vec(float(s41[3]), float(s41[4]), float(s41[5]))
    b.ang_vel = rs.Vec(float(s41[6]), float(s41[7]), float(s41[8]))
    ar.ball.set_state(b)

    for pad in ar.get_boost_pads():
        pad.set_state(rs.BoostPadState())

    for p in range(2):
        off = 9 + 16 * p
        cs = rs.CarState()
        pos = s41[off : off + 3]
        vel = s41[off + 3 : off + 6]
        ang = s41[off + 6 : off + 9]
        fwd = s41[off + 9 : off + 12]
        up = s41[off + 12 : off + 15]

        cs.pos = rs.Vec(float(pos[0]), float(pos[1]), float(pos[2]))
        cs.vel = rs.Vec(float(vel[0]), float(vel[1]), float(vel[2]))
        cs.ang_vel = rs.Vec(float(ang[0]), float(ang[1]), float(ang[2]))
        R = _rotation_frame(fwd, up)
        cs.rot_mat = rs.RotMat(
            rs.Vec(float(R[0, 0]), float(R[0, 1]), float(R[0, 2])),
            rs.Vec(float(R[1, 0]), float(R[1, 1]), float(R[1, 2])),
            rs.Vec(float(R[2, 0]), float(R[2, 1]), float(R[2, 2])),
        )
        cs.boost = float(s41[off + 15])
        on_s, _ = detect_surface_contact(pos, up)
        cs.is_on_ground = on_s
        cs.wheels_with_contact = (on_s, on_s, on_s, on_s)
        cs.is_jumping = bool(actors_row[p, 0] > 0.5)
        cs.is_flipping = bool(actors_row[p, 1] > 0.5)
        cs.has_jumped = not on_s
        cs.has_double_jumped = bool(actors_row[p, 2] > 0.5)
        cs.has_flipped = bool(actors_row[p, 1] > 0.5)
        cs.jump_time = 0.0
        cs.flip_time = 0.0
        cs.air_time = 0.0
        cs.air_time_since_jump = 0.0
        cs.handbrake_val = 0.0
        cs.is_supersonic = bool(float(np.linalg.norm(vel)) >= 2200.0)
        cs.supersonic_time = 0.0
        cs.is_auto_flipping = False
        cs.is_demoed = False
        cs.last_controls = rs.CarControls()
        cars[p].set_state(cs)
        cars[p].set_controls(RS_COAST)


def _read_car_snapshot(car) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    cs = car.get_state()
    pos = np.array([cs.pos.x, cs.pos.y, cs.pos.z], dtype=np.float32)
    vel = np.array([cs.vel.x, cs.vel.y, cs.vel.z], dtype=np.float32)
    fwd = np.array([cs.rot_mat.forward.x, cs.rot_mat.forward.y, cs.rot_mat.forward.z], dtype=np.float32)
    return pos, vel, fwd, float(cs.boost)


def _heading_deg(f1: np.ndarray, f2: np.ndarray) -> float:
    n1 = float(np.linalg.norm(f1))
    n2 = float(np.linalg.norm(f2))
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    cos = float(np.clip(np.dot(f1, f2) / (n1 * n2), -1.0, 1.0))
    return float(np.degrees(np.arccos(cos)))


def rollout_open_loop(
    ar,
    cars,
    raw41_seg: np.ndarray,       # [H+1, 41]
    actors_seg: np.ndarray,      # [H+1, 2, 5]
    dt_steps: np.ndarray,        # [H] seconds for each step k -> k+1
    rb_upd_seg: np.ndarray,      # [H] bool: True if target car RBState updated at step k -> k+1
    actions_0: list[rs.CarControls],
    actions_1: list[rs.CarControls],
    target_p: int,
    horizons: tuple[int, ...],
) -> dict[int, dict[str, float]]:
    """Init RocketSim once at k=0, roll out H steps open-loop, record drift at each horizon."""
    H = len(dt_steps)
    init_arena_from_state(ar, cars, raw41_seg[0], actors_seg[0])

    # Step tick-by-tick (+2 extra ticks past H so ±2-tick alignment works at max horizon)
    tick_hist: list[tuple[np.ndarray, np.ndarray, np.ndarray, float]] = [_read_car_snapshot(cars[target_p])]
    step_end_tick: list[int] = [0]

    for k in range(H):
        n_ticks = int(np.clip(round(float(dt_steps[k]) * 120.0), 1, 14))
        cars[0].set_controls(actions_0[k])
        cars[1].set_controls(actions_1[k])
        for _ in range(n_ticks):
            ar.step(1)
            tick_hist.append(_read_car_snapshot(cars[target_p]))
        step_end_tick.append(len(tick_hist) - 1)

    # 2 extra lookahead ticks using final action for ±2-tick alignment at max(horizons)
    for _ in range(2):
        ar.step(1)
        tick_hist.append(_read_car_snapshot(cars[target_p]))

    off = 9 + 16 * target_p
    out: dict[int, dict[str, float]] = {}
    for h in horizons:
        gt_pos = raw41_seg[h, off : off + 3]
        gt_vel = raw41_seg[h, off + 3 : off + 6]
        gt_fwd = raw41_seg[h, off + 9 : off + 12]
        gt_bst = float(raw41_seg[h, off + 15])

        t_exact = step_end_tick[h]
        sp, sv, sf, sb = tick_hist[t_exact]
        exact_pos = float(np.linalg.norm(sp - gt_pos))
        exact_vel = float(np.linalg.norm(sv - gt_vel))
        exact_deg = _heading_deg(sf, gt_fwd)
        exact_bst = abs(sb - gt_bst)

        # ±2 tick time-aligned error (accounts for ~12 Hz async RBState phase jitter)
        lo = max(0, t_exact - 2)
        hi = min(len(tick_hist) - 1, t_exact + 2)
        best_p = exact_pos
        best_v = exact_vel
        best_d = exact_deg
        for ti in range(lo, hi + 1):
            tp, tv, tf, _ = tick_hist[ti]
            pe = float(np.linalg.norm(tp - gt_pos))
            if pe < best_p:
                best_p = pe
                best_v = float(np.linalg.norm(tv - gt_vel))
                best_d = _heading_deg(tf, gt_fwd)

        out[h] = {
            "is_fresh": bool(rb_upd_seg[h - 1]),
            "exact_pos": exact_pos,
            "exact_vel": exact_vel,
            "exact_deg": exact_deg,
            "exact_bst": exact_bst,
            "aligned_pos": best_p,
            "aligned_vel": best_v,
            "aligned_deg": best_d,
        }
    return out


def rollout_oracle_279(
    ar,
    cars,
    raw41_seg: np.ndarray,
    actors_seg: np.ndarray,
    dt_steps: np.ndarray,
    rb_upd_seg: np.ndarray,
    opp_actions: list[rs.CarControls],
    target_p: int,
    horizons: tuple[int, ...],
) -> dict[int, dict[str, float]]:
    """Greedy per-step 279-bin RocketSim oracle open-loop rollout (irreducible sim/f16 floor).

    Saves and restores ball + car states in-place (zero arena clones -> ~100x faster!).
    """
    H = max(horizons)
    init_arena_from_state(ar, cars, raw41_seg[0], actors_seg[0])

    off = 9 + 16 * target_p
    tick_hist: list[tuple[np.ndarray, np.ndarray, np.ndarray, float]] = [_read_car_snapshot(cars[target_p])]
    step_end_tick: list[int] = [0]

    k = 0
    while k < H:
        # Advance across frozen RBState gaps to the next fresh car update so Oracle never brakes toward stale packets
        k_end = k + 1
        while k_end < H and not rb_upd_seg[k_end - 1]:
            k_end += 1
        ticks_list = [int(np.clip(round(float(dt_steps[j]) * 120.0), 1, 14)) for j in range(k, k_end)]
        tot_ticks = sum(ticks_list)

        gt_pos = raw41_seg[k_end, off : off + 3]
        gt_vel = raw41_seg[k_end, off + 3 : off + 6]
        gt_fwd = raw41_seg[k_end, off + 9 : off + 12]

        # Snapshot current arena state once, sweep all 279 bins in-place
        snap_ball = ar.ball.get_state()
        snap_c0 = cars[0].get_state()
        snap_c1 = cars[1].get_state()

        best_cost = 1e18
        best_bin = 0
        for b_idx in range(len(RS_TABLE)):
            ar.ball.set_state(snap_ball)
            cars[0].set_state(snap_c0)
            cars[1].set_state(snap_c1)
            if target_p == 0:
                cars[0].set_controls(RS_TABLE[b_idx])
                cars[1].set_controls(opp_actions[k])
            else:
                cars[0].set_controls(opp_actions[k])
                cars[1].set_controls(RS_TABLE[b_idx])
            ar.step(tot_ticks)
            sp, sv, sf, _ = _read_car_snapshot(cars[target_p])
            pe = float(np.linalg.norm(sp - gt_pos))
            ve = float(np.linalg.norm(sv - gt_vel))
            de = _heading_deg(sf, gt_fwd)
            cost = pe + 0.05 * ve + 0.15 * de
            if cost < best_cost:
                best_cost = cost
                best_bin = b_idx

        # Restore snapshot and advance cleanly tick-by-tick using winning bin
        ar.ball.set_state(snap_ball)
        cars[0].set_state(snap_c0)
        cars[1].set_state(snap_c1)
        for j_rel, n_ticks in enumerate(ticks_list):
            j = k + j_rel
            if target_p == 0:
                cars[0].set_controls(RS_TABLE[best_bin])
                cars[1].set_controls(opp_actions[j])
            else:
                cars[0].set_controls(opp_actions[j])
                cars[1].set_controls(RS_TABLE[best_bin])
            for _ in range(n_ticks):
                ar.step(1)
                tick_hist.append(_read_car_snapshot(cars[target_p]))
            step_end_tick.append(len(tick_hist) - 1)
        k = k_end

    for _ in range(2):
        ar.step(1)
        tick_hist.append(_read_car_snapshot(cars[target_p]))

    out: dict[int, dict[str, float]] = {}
    for h in horizons:
        gt_pos = raw41_seg[h, off : off + 3]
        gt_vel = raw41_seg[h, off + 3 : off + 6]
        gt_fwd = raw41_seg[h, off + 9 : off + 12]
        gt_bst = float(raw41_seg[h, off + 15])

        t_exact = step_end_tick[h]
        sp, sv, sf, sb = tick_hist[t_exact]
        exact_pos = float(np.linalg.norm(sp - gt_pos))
        exact_vel = float(np.linalg.norm(sv - gt_vel))
        exact_deg = _heading_deg(sf, gt_fwd)
        exact_bst = abs(sb - gt_bst)

        lo = max(0, t_exact - 2)
        hi = min(len(tick_hist) - 1, t_exact + 2)
        best_p, best_v, best_d = exact_pos, exact_vel, exact_deg
        for ti in range(lo, hi + 1):
            tp, tv, tf, _ = tick_hist[ti]
            pe = float(np.linalg.norm(tp - gt_pos))
            if pe < best_p:
                best_p = pe
                best_v = float(np.linalg.norm(tv - gt_vel))
                best_d = _heading_deg(tf, gt_fwd)

        out[h] = {
            "is_fresh": bool(rb_upd_seg[h - 1]),
            "exact_pos": exact_pos,
            "exact_vel": exact_vel,
            "exact_deg": exact_deg,
            "exact_bst": exact_bst,
            "aligned_pos": best_p,
            "aligned_vel": best_v,
            "aligned_deg": best_d,
        }
    return out


def _agg_records(recs: list[dict], horizons: tuple[int, ...], arm: str) -> dict:
    sub = [r for r in recs if arm in r["arms"]]
    if not sub:
        return {"n": 0}
    res: dict[str, object] = {"n": len(sub)}
    for h in horizons:
        # Grade strictly on fresh (non-frozen) car RBState endpoints at horizon h
        hs = [r["arms"][arm][h] for r in sub if h in r["arms"][arm] and r["arms"][arm][h].get("is_fresh", True)]
        if not hs:
            continue
        ep = np.array([x["exact_pos"] for x in hs], dtype=np.float64)
        ap = np.array([x["aligned_pos"] for x in hs], dtype=np.float64)
        av = np.array([x["aligned_vel"] for x in hs], dtype=np.float64)
        ad = np.array([x["aligned_deg"] for x in hs], dtype=np.float64)
        eb = np.array([x["exact_bst"] for x in hs], dtype=np.float64)
        res[f"h{h}"] = {
            "time_s": round(h / 15.0, 2),
            "exact_pos_med_uu": round(float(np.median(ep)), 2),
            "exact_pos_p90_uu": round(float(np.percentile(ep, 90)), 2),
            "aligned_pos_med_uu": round(float(np.median(ap)), 2),
            "aligned_pos_p75_uu": round(float(np.percentile(ap, 75)), 2),
            "aligned_pos_p90_uu": round(float(np.percentile(ap, 90)), 2),
            "under_20uu_rate": round(float((ap <= 20.0).mean()), 4),
            "under_50uu_rate": round(float((ap <= 50.0).mean()), 4),
            "under_100uu_rate": round(float((ap <= 100.0).mean()), 4),
            "aligned_vel_med_uus": round(float(np.median(av)), 1),
            "aligned_deg_med": round(float(np.median(ad)), 2),
            "boost_med_err": round(float(np.median(eb)), 2),
        }
    return res


def run_split_drift(
    b2: B2Client,
    ar,
    cars,
    split: str,
    shard_stems: list[str],
    horizons: tuple[int, ...],
    oracle_horizons: tuple[int, ...],
    anchors_target: int,
    oracle_target: int,
    seed: int,
    idm_root: str = "v2-15hz-idm",
) -> dict:
    src_pref = f"v2-15hz/{split}/"
    idm_pref = f"{idm_root.rstrip('/')}/{split}/"
    max_H = max(horizons)
    rng = np.random.default_rng(seed)

    records: list[dict] = []
    oracle_done = 0
    per_shard_quota = max(1, (anchors_target + len(shard_stems) - 1) // len(shard_stems))

    with tempfile.TemporaryDirectory(prefix=f"drift_{split}_") as tmpdir:
        tmp = Path(tmpdir)
        for stem in shard_stems:
            if len(records) >= anchors_target:
                break
            t0_sh = time.perf_counter()
            print(f"\n[DriftSim {split}] Downloading {stem} (.zst + .json + .idm.npz.zst) ...", flush=True)
            src_zst = b2.download(f"{src_pref}{stem}.zst", tmp / f"{stem}.zst")
            src_json = b2.download(f"{src_pref}{stem}.json", tmp / f"{stem}.json")
            idm_zst = b2.download(f"{idm_pref}{stem}.idm.npz.zst", tmp / f"{stem}.idm.npz.zst")

            try:
                meta = json.loads(src_json.read_text(encoding="utf-8"))
                N, D = int(meta["shape"][0]), int(meta["shape"][1])
                c_idx = {name: i for i, name in enumerate(meta["feature_names"])}
                with open(src_zst, "rb") as f:
                    arr = np.frombuffer(zstd.ZstdDecompressor().stream_reader(f).read(), dtype=np.float16).reshape(N, D)
                with open(idm_zst, "rb") as f:
                    lbl = np.load(io.BytesIO(zstd.ZstdDecompressor().stream_reader(f).read()))
                    top1 = lbl["top1"]
                    topk_ids = lbl["topk_ids"]
                    topk_probs = lbl["topk_probs"]
                    valid = lbl["valid"]

                # Sample replays uniformly across the shard
                replays = meta["replays"]
                rep_order = rng.permutation(len(replays))
                picked_sh = 0
                for ri in rep_order:
                    if picked_sh >= per_shard_quota or len(records) >= anchors_target:
                        break
                    rep = replays[int(ri)]
                    s, L = int(rep["start"]), int(rep["length"])
                    if s + L > N or L < max_H + 50:
                        continue

                    blk = arr[s : s + L]
                    v_rep = valid[s : s + L]
                    self_team = rep.get("self_team", "blue")
                    t1_rep = top1[s : s + L]
                    tk_ids_rep = topk_ids[s : s + L]
                    tk_prb_rep = topk_probs[s : s + L]
                    # Saved labels are player-first (col 0 = player, col 1 = opponent),
                    # while raw41/cars are blue-first (0 = blue, 1 = orange).
                    if self_team == "orange":
                        t1_rep = t1_rep[:, ::-1]
                        tk_ids_rep = tk_ids_rep[:, ::-1]
                        tk_prb_rep = tk_prb_rep[:, ::-1]
                    raw41, actors, _, dt = shard_to_b2_inputs(blk, self_team)
                    kickoff = blk[:, c_idx["env.kickoff"]] > 0

                    # Alternate player (0) and opponent (1) anchors within each replay
                    for p in (0, 1):
                        if picked_sh >= per_shard_quota or len(records) >= anchors_target:
                            break
                        off = 9 + 16 * p
                        demo = actors[:, p, 4] > 0.5
                        dp = np.linalg.norm(raw41[1:, off : off + 3] - raw41[:-1, off : off + 3], axis=-1)
                        dv = np.linalg.norm(raw41[1:, off + 3 : off + 6] - raw41[:-1, off + 3 : off + 6], axis=-1)
                        rb_upd = (dp > 0.05) | (dv > 0.5)

                        # Candidate anchor start indices t0
                        cands_gnd = []
                        cands_air = []
                        for t0 in range(30, L - max_H - 3, 25):
                            if not v_rep[t0 : t0 + max_H].all():
                                continue
                            if not rb_upd[t0 - 1]:  # require fresh non-frozen initial state
                                continue
                            # Also require non-frozen endpoint at h=5 for clean comparison
                            if not rb_upd[t0 + 4]:
                                continue
                            if kickoff[t0 : t0 + max_H + 1].any() or demo[t0 : t0 + max_H + 1].any():
                                continue
                            dt_win = dt[t0 + 1 : t0 + max_H + 1]
                            if (dt_win < 0.03).any() or (dt_win > 0.12).any():
                                continue
                            # Skip direct ball-touch starts (within 210 uu of ball at t0..t0+1) to separate car control from ball bounce jitter
                            d_b0 = float(np.linalg.norm(raw41[t0, 0:3] - raw41[t0, off : off + 3]))
                            if d_b0 < 210.0:
                                continue
                            on_s, surf = detect_surface_contact(raw41[t0, off : off + 3], raw41[t0, off + 12 : off + 15])
                            if on_s:
                                cands_gnd.append((t0, surf))
                            elif surf == "air":
                                cands_air.append((t0, surf))

                        # Pick up to 2 ground + 1 air per (replay, car) for balanced coverage
                        chosen = []
                        if cands_gnd:
                            idxs = rng.choice(len(cands_gnd), size=min(2, len(cands_gnd)), replace=False)
                            for ci in idxs:
                                chosen.append(cands_gnd[int(ci)])
                        if cands_air:
                            ci = int(rng.integers(len(cands_air)))
                            chosen.append(cands_air[ci])

                        for t0, surf in chosen:
                            if picked_sh >= per_shard_quota or len(records) >= anchors_target:
                                break
                            r41_seg = raw41[t0 : t0 + max_H + 1]
                            act_seg = actors[t0 : t0 + max_H + 1]
                            dt_seg = dt[t0 + 1 : t0 + max_H + 1]
                            rb_seg = rb_upd[t0 : t0 + max_H]

                            # Uploaded top1 actions for BOTH players
                            act0_top1 = [RS_TABLE[int(t1_rep[t0 + k, 0])] for k in range(max_H)]
                            act1_top1 = [RS_TABLE[int(t1_rep[t0 + k, 1])] for k in range(max_H)]

                            # Uploaded top5 soft-sampled actions for target car
                            act_t_samp = []
                            for k in range(max_H):
                                pr = tk_prb_rep[t0 + k, p].astype(np.float64)
                                pr = np.maximum(pr, 0.0)
                                s_pr = pr.sum()
                                if s_pr > 0:
                                    pr /= s_pr
                                    pick_i = int(rng.choice(len(pr), p=pr))
                                    act_t_samp.append(RS_TABLE[int(tk_ids_rep[t0 + k, p, pick_i])])
                                else:
                                    act_t_samp.append(RS_TABLE[int(t1_rep[t0 + k, p])])

                            act_coast = [RS_COAST] * max_H

                            if p == 0:
                                res_top1 = rollout_open_loop(ar, cars, r41_seg, act_seg, dt_seg, rb_seg, act0_top1, act1_top1, 0, horizons)
                                res_samp = rollout_open_loop(ar, cars, r41_seg, act_seg, dt_seg, rb_seg, act_t_samp, act1_top1, 0, horizons)
                                res_cst = rollout_open_loop(ar, cars, r41_seg, act_seg, dt_seg, rb_seg, act_coast, act1_top1, 0, horizons)
                                opp_for_oracle = act1_top1
                            else:
                                res_top1 = rollout_open_loop(ar, cars, r41_seg, act_seg, dt_seg, rb_seg, act0_top1, act1_top1, 1, horizons)
                                res_samp = rollout_open_loop(ar, cars, r41_seg, act_seg, dt_seg, rb_seg, act0_top1, act_t_samp, 1, horizons)
                                res_cst = rollout_open_loop(ar, cars, r41_seg, act_seg, dt_seg, rb_seg, act0_top1, act_coast, 1, horizons)
                                opp_for_oracle = act0_top1

                            arms = {
                                "idm_top1": res_top1,
                                "idm_top5_sample": res_samp,
                                "coast": res_cst,
                            }

                            if oracle_done < oracle_target:
                                arms["oracle_279"] = rollout_oracle_279(
                                    ar, cars, r41_seg, act_seg, dt_seg, rb_seg, opp_for_oracle, p, oracle_horizons
                                )
                                oracle_done += 1

                            is_player_car = (p == 0) if self_team == "blue" else (p == 1)
                            records.append({
                                "shard": stem,
                                "persp": "player" if is_player_car else "opponent",
                                "regime": "ground" if surf in ("floor", "wall", "ceiling") else "air",
                                "surf": surf,
                                "arms": arms,
                            })
                            picked_sh += 1

                print(
                    f"  {split}/{stem}: collected {picked_sh} anchors (total={len(records)}, oracle={oracle_done}) "
                    f"in {time.perf_counter()-t0_sh:.1f}s",
                    flush=True,
                )
            finally:
                src_zst.unlink(missing_ok=True)
                src_json.unlink(missing_ok=True)
                idm_zst.unlink(missing_ok=True)

    # Build clean subgroup views
    subsets = {
        "all": records,
        "player": [r for r in records if r["persp"] == "player"],
        "opponent": [r for r in records if r["persp"] == "opponent"],
        "ground": [r for r in records if r["regime"] == "ground"],
        "air": [r for r in records if r["regime"] == "air"],
        "oracle_subset": [r for r in records if "oracle_279" in r["arms"]],
        "oracle_clean_h5_le20uu": [
            r for r in records
            if "oracle_279" in r["arms"] and r["arms"]["oracle_279"][5]["aligned_pos"] <= 20.0
        ],
    }

    out = {
        "split": split,
        "shards": shard_stems,
        "total_anchors": len(records),
        "oracle_anchors": oracle_done,
        "subsets": {},
    }
    for sub_name, sub_recs in subsets.items():
        arm_dict = {}
        for arm in ("idm_top1", "idm_top5_sample", "coast", "oracle_279"):
            hs = oracle_horizons if arm == "oracle_279" else horizons
            agg = _agg_records(sub_recs, hs, arm)
            if agg["n"] > 0:
                arm_dict[arm] = agg
        out["subsets"][sub_name] = arm_dict
    return out


def print_drift_report(report: dict) -> None:
    print("\n" + "=" * 86)
    print("OPEN-LOOP DRIFT SIM: GROUND-TRUTH STATE ROLLOUT vs STATE INIT + UPLOADED IDM ACTIONS")
    print("=" * 86)
    for sp, data in report["splits"].items():
        print(f"\n>>> {sp.upper()} ({data['total_anchors']} anchors across {data['shards']}, {data['oracle_anchors']} oracle)")
        for sub_name in ("all", "player", "opponent", "ground", "air", "oracle_clean_h5_le20uu"):
            sub = data["subsets"].get(sub_name, {})
            if not sub or "idm_top1" not in sub:
                continue
            n_sub = sub["idm_top1"]["n"]
            print(f"\n  [{sub_name}] (N={n_sub})")
            print(
                f"  {'Horizon':>7s} | {'Arm':<15s} | {'Med Pos':>8s} | {'p90 Pos':>8s} | "
                f"{'<=20uu':>7s} | {'<=50uu':>7s} | {'Med Vel':>8s} | {'Heading':>7s} | {'Boost':>6s}"
            )
            print("  " + "-" * 84)
            for h in report["horizons"]:
                hk = f"h{h}"
                for arm in ("oracle_279", "idm_top1", "idm_top5_sample", "coast"):
                    if arm not in sub or hk not in sub[arm]:
                        continue
                    m = sub[arm][hk]
                    print(
                        f"  {h:2d} ({m['time_s']:.2f}s) | {arm:<15s} | "
                        f"{m['aligned_pos_med_uu']:6.1f}uu | {m['aligned_pos_p90_uu']:6.1f}uu | "
                        f"{m['under_20uu_rate']*100:6.1f}% | {m['under_50uu_rate']*100:6.1f}% | "
                        f"{m['aligned_vel_med_uus']:6.0f}/s | {m['aligned_deg_med']:5.1f}dg | {m['boost_med_err']:5.1f}"
                    )
    print("=" * 86)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--splits", nargs="+", default=["gc", "champ3"])
    ap.add_argument("--idm-root", type=str, default="v2-15hz-idm")
    ap.add_argument("--gc-shards", nargs="+", default=["shard_00000", "shard_00541"])
    ap.add_argument("--champ3-shards", nargs="+", default=["shard_00000", "shard_00227"])
    ap.add_argument("--anchors-per-split", type=int, default=240)
    ap.add_argument("--oracle-anchors", type=int, default=80)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=ROOT / "diagnostics" / "results" / "b2_drift_sim.json")
    args = ap.parse_args()

    t0 = time.perf_counter()
    horizons = (1, 3, 5, 10, 15)
    oracle_horizons = (1, 3, 5)

    eng = RocketSimEngine(rlbot_delay=False)
    reset(eng)
    ar = eng._arena.clone()
    eng.close()
    cars = sorted(ar.get_cars(), key=lambda c: 0 if c.team == rs.Team.BLUE else 1)

    b2 = B2Client()
    shard_map = {"gc": args.gc_shards, "champ3": args.champ3_shards}
    splits_out = {}
    for idx, sp in enumerate(args.splits):
        stems = shard_map.get(sp, ["shard_00000"])
        splits_out[sp] = run_split_drift(
            b2,
            ar,
            cars,
            sp,
            stems,
            horizons=horizons,
            oracle_horizons=oracle_horizons,
            anchors_target=args.anchors_per_split,
            oracle_target=args.oracle_anchors,
            seed=args.seed + idx * 100,
            idm_root=args.idm_root,
        )

    report = {
        "elapsed_seconds": round(time.perf_counter() - t0, 1),
        "horizons": list(horizons),
        "oracle_horizons": list(oracle_horizons),
        "splits": splits_out,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print_drift_report(report)
    print(f"\nSaved drift sim report to {args.out}")


if __name__ == "__main__":
    main()
