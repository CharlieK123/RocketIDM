"""Rigorous real-human Backblaze v2-15hz evaluation (Top-1/3/5 Physics Match + Fixed 1- & 5-Step Drift).

Fixes two bugs from the quick human check in b2_eval.py:
  1. Surface-contact initialization: properly detects floor, side walls, back walls, corners,
     and ceiling using distance + car_up dot surface_normal (instead of floor-only z < 25).
  2. Asynchronous ~12 Hz RBState clock alignment on 5-step rollouts: steps RocketSim along
     the car's actual non-frozen RBState updates using dt_car (instead of summing env.dt,
     which skews by 2-5 ticks = 40-60 uu at Champ-3 speed).

Computes on real Champ-3 human games from Backblaze shard_00000.zst (+ shard_00001.zst):
  - Full 279-bin RocketSim physics sweep on 400+ real human transitions ->
    Top-1 / Top-3 / Top-5 Physics-Match Rate (relative to the 279-bin RocketSim oracle),
    plus Top-1 / Top-3 / Top-5 median/p90 position, velocity, and spin error vs Oracle & Coast.
  - Fixed 1-step & 5-step real-human drift: exact-tick AND ±2-tick time-aligned spatial drift,
    directly compared against the 279-Bin Per-Step Oracle (irreducible UE3/f16 floor) and Coast.
  - Real-human Boost & Jump/Dodge flag agreement across Top-1 / Top-3 / Top-5.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import RocketSim as rs
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from actions import read_table
from diagnostics.b2_physics_audit import load_first_rows
from diagnostics.gpu_features import ARENA_X, ARENA_Y, ARENA_Z, CORNER_SUM, _rotation_frame
from production_b2.b2_eval import B2ModelWrapper
from production_b2.b2_features import extract_b2_features, shard_to_b2_inputs
from rlgym.rocket_league.sim.rocketsim_engine import RocketSimEngine
from simulation import reset

_, TABLE = read_table(ROOT / "actions_279.csv")
TABLE = TABLE.astype(np.float32)  # [279, 8]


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
    """Check whether car is resting on floor, side wall, back wall, corner, or ceiling."""
    x, y, z = float(pos[0]), float(pos[1]), float(pos[2])
    ux, uy, uz = float(up[0]), float(up[1]), float(up[2])

    # Floor
    if z < 28.0 and uz > 0.85:
        return True, "floor"
    # Ceiling
    if (ARENA_Z - z) < 30.0 and uz < -0.85:
        return True, "ceiling"
    # Side walls (|x| ~ 4096)
    if (ARENA_X - abs(x)) < 35.0 and ((-np.sign(x) * ux) > 0.80):
        return True, "wall"
    # Back walls (|y| ~ 5120, outside goal mouth |x| > 893 or z > 642)
    if (ARENA_Y - abs(y)) < 35.0 and (abs(x) > 893.0 or z > 642.0) and ((-np.sign(y) * uy) > 0.80):
        return True, "wall"
    # 45-degree corner walls (|x| + |y| ~ 8064)
    d_corner = (CORNER_SUM - (abs(x) + abs(y))) / np.sqrt(2.0)
    if d_corner < 38.0:
        nx = -np.sign(x) / np.sqrt(2.0)
        ny = -np.sign(y) / np.sqrt(2.0)
        if (nx * ux + ny * uy) > 0.80:
            return True, "wall"
    # Curved floor-to-wall / wall-to-ceiling ramp zone
    if z < 180.0 and (ARENA_X - abs(x) < 220.0 or ARENA_Y - abs(y) < 220.0) and uz > 0.15:
        return False, "ramp"
    return False, "air"


def set_arena_fast(ar, cars, s41: np.ndarray, actors_row: np.ndarray) -> None:
    """Clean in-place state restoration for ball + 2 cars using fresh BallState/CarState.

    Avoids hidden-state contamination (last_controls.jump, flip_rel_torque, air timers, pads)
    across repeated candidate evaluations.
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


def estimate_update_ticks(
    p0: np.ndarray,
    p1: np.ndarray,
    v0: np.ndarray,
    v1: np.ndarray,
    env_dt_sum: float,
) -> tuple[int, bool]:
    """Estimate exact 120 Hz physics ticks elapsed between two non-frozen car RBStates."""
    dp = p1 - p0
    v_mid = 0.5 * (v0 + v1)
    spd = float(np.linalg.norm(v_mid))
    env_ticks = int(round(env_dt_sum * 120.0))
    if spd >= 250.0 and float(np.linalg.norm(dp)) >= 4.0:
        dt_est = float(np.dot(dp, v_mid) / (spd * spd))
        t_est = int(round(dt_est * 120.0))
        if 4 <= t_est <= 20 and abs(t_est - env_ticks) <= 6:
            return t_est, True
    if 4 <= env_ticks <= 20:
        return env_ticks, False
    return -1, False


def sweep_279_human_step(
    ar,
    cars,
    s41_t: np.ndarray,
    actors_t: np.ndarray,
    s41_next: np.ndarray,
    p_idx: int,
    opp_ctrl: rs.CarControls,
    ticks: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run all 279 actions in RocketSim for `ticks` ticks from real human state t.
    Returns per-bin (pos_err, vel_err, ang_err, rot_deg, combined_score) each [279].
    """
    off = 9 + 16 * p_idx
    p_tgt = s41_next[off : off + 3]
    v_tgt = s41_next[off + 3 : off + 6]
    w_tgt = s41_next[off + 6 : off + 9]
    f_tgt = s41_next[off + 9 : off + 12]
    f_tgt = f_tgt / max(float(np.linalg.norm(f_tgt)), 1e-6)
    opp_idx = 1 - p_idx

    pos_err = np.empty(279, dtype=np.float32)
    vel_err = np.empty(279, dtype=np.float32)
    ang_err = np.empty(279, dtype=np.float32)
    rot_deg = np.empty(279, dtype=np.float32)

    for a in range(279):
        set_arena_fast(ar, cars, s41_t, actors_t)
        cars[p_idx].set_controls(RS_TABLE[a])
        cars[opp_idx].set_controls(opp_ctrl)
        ar.step(ticks)
        cs = cars[p_idx].get_state()
        ps = cs.pos.as_numpy()
        vs = cs.vel.as_numpy()
        ws = cs.ang_vel.as_numpy()
        fs = cs.rot_mat.forward.as_numpy()
        fs = fs / max(float(np.linalg.norm(fs)), 1e-6)

        pos_err[a] = float(np.linalg.norm(ps - p_tgt))
        vel_err[a] = float(np.linalg.norm(vs - v_tgt))
        ang_err[a] = float(np.linalg.norm(ws - w_tgt))
        rot_deg[a] = float(np.degrees(np.arccos(np.clip(float(np.dot(fs, f_tgt)), -1.0, 1.0))))

    score = pos_err / 4.0 + vel_err / 25.0 + ang_err / 0.35 + rot_deg / 2.0
    return pos_err, vel_err, ang_err, rot_deg, score


def eval_human_ballchasing(
    ckpt_path: Path,
    shards: list[str],
    max_replays_per_shard: int = 20,
    max_1step_anchors: int = 400,
    max_5step_anchors: int = 250,
    device: str = "cuda",
) -> dict:
    t0 = time.time()
    wrapper = B2ModelWrapper(ckpt_path, device=torch.device(device))

    eng = RocketSimEngine(rlbot_delay=False)
    reset(eng)
    ar = eng._arena.clone()
    eng.close()
    # Canonical ordering: blue=0, orange=1
    cars = sorted(ar.get_cars(), key=lambda c: int(c.team))

    # Flag Top-1/3/5 metrics across ALL live frames
    total_live = 0
    boost_fuel_n = 0
    boost_top1_acc = 0
    boost_top3_hit = 0
    boost_top5_hit = 0
    jump_onsets = 0
    jump_pm1_top1 = 0
    jump_pm1_top3 = 0
    jump_pm1_top5 = 0

    # 1-step 279-bin sweep records
    step1_records = []
    # 5-step drift records
    step5_records = []

    replays_seen = 0
    for shard_name in shards:
        meta, arr, _ = load_first_rows(shard_name, max_rows=140_000)
        c = {n: i for i, n in enumerate(meta["feature_names"])}

        for rep in meta["replays"][:max_replays_per_shard]:
            s, L = rep["start"], rep["length"]
            if s + L > len(arr) or not rep.get("boost_ok", False):
                continue
            replays_seen += 1
            blk = arr[s : s + L]
            raw41, actors, hit_team, dt = shard_to_b2_inputs(blk, rep["self_team"])
            feats = extract_b2_features(raw41, actors, hit_team, dt, quantize_b2=False)
            logits = wrapper.predict_feature_list([feats])[0]  # [L-1, 2, 279]

            p_idx = 0 if rep["self_team"] == "blue" else 1
            opp_idx = 1 - p_idx
            off = 9 + 16 * p_idx

            # Softmax + Top-5 predictions for player
            lg_p = logits[:, p_idx]  # [L-1, 279]
            top5_p = np.argpartition(-lg_p, kth=5, axis=-1)[:, :5]
            top5_scores = np.take_along_axis(lg_p, top5_p, axis=-1)
            order = np.argsort(-top5_scores, axis=-1)
            top5_p = np.take_along_axis(top5_p, order, axis=-1)  # [L-1, 5] sorted desc
            pred_opp = logits[:, opp_idx].argmax(axis=-1)

            lg_shift = lg_p - lg_p.max(axis=-1, keepdims=True)
            probs_p = np.exp(lg_shift)
            probs_p /= probs_p.sum(axis=-1, keepdims=True)
            conf_p = probs_p.max(axis=-1)

            live = (
                (dt[1:] > 0.03)
                & (dt[1:] < 0.12)
                & (blk[:-1, c["env.kickoff"]] == 0)
                & (blk[1:, c["env.kickoff"]] == 0)
                & (blk[:-1, c["player.demolished"]] == 0)
                & (blk[1:, c["player.demolished"]] == 0)
            )
            total_live += int(live.sum())

            # ---- Boost Top-1 / Top-3 / Top-5 ----
            has_fuel = live & ((raw41[:-1, off + 15] > 0.5) | (raw41[1:, off + 15] > 0.5))
            gt_b = (actors[:-1, p_idx, 3] > 0.5) | (actors[1:, p_idx, 3] > 0.5)
            pr_b_top5 = TABLE[top5_p, 6] > 0.5  # [L-1, 5]
            boost_fuel_n += int(has_fuel.sum())
            boost_top1_acc += int((has_fuel & (pr_b_top5[:, 0] == gt_b)).sum())
            boost_top3_hit += int((has_fuel & np.any(pr_b_top5[:, :3] == gt_b[:, None], axis=1)).sum())
            boost_top5_hit += int((has_fuel & np.any(pr_b_top5[:, :5] == gt_b[:, None], axis=1)).sum())

            # ---- Jump/Dodge onset recall Top-1 / Top-3 / Top-5 (±1 frame) ----
            ja = actors[:, p_idx, 0] > 0.5
            da = actors[:, p_idx, 1] > 0.5
            dja = actors[:, p_idx, 2] > 0.5
            gt_j_on = live & (((~ja[:-1]) & ja[1:]) | ((~da[:-1]) & da[1:]) | ((~dja[:-1]) & dja[1:]))
            pr_j_top5 = TABLE[top5_p, 5] > 0.5  # [L-1, 5]
            jump_onsets += int(gt_j_on.sum())
            for k_idx, acc_name in ((1, "t1"), (3, "t3"), (5, "t5")):
                any_k = np.any(pr_j_top5[:, :k_idx], axis=1)
                slack = any_k.copy()
                if len(slack) > 1:
                    slack[1:] |= any_k[:-1]
                    slack[:-1] |= any_k[1:]
                hits = int((gt_j_on & slack).sum())
                if acc_name == "t1":
                    jump_pm1_top1 += hits
                elif acc_name == "t3":
                    jump_pm1_top3 += hits
                else:
                    jump_pm1_top5 += hits

            # Detect non-frozen car RBState transitions
            dp_all = np.linalg.norm(raw41[1:, off : off + 3] - raw41[:-1, off : off + 3], axis=-1)
            dv_all = np.linalg.norm(raw41[1:, off + 3 : off + 6] - raw41[:-1, off + 3 : off + 6], axis=-1)
            rb_upd = (dp_all > 0.05) | (dv_all > 0.5)

            # ---- 1-Step 279-Bin Real Human Physics Sweep ----
            picked_1 = 0
            for t in range(40, L - 12, 35):
                if picked_1 >= 12 or len(step1_records) >= max_1step_anchors:
                    break
                if not live[t] or not rb_upd[t]:
                    continue
                # Avoid obvious ball-touch frame (ball within 220 uu of car)
                d_ball0 = float(np.linalg.norm(raw41[t, 0:3] - raw41[t, off : off + 3]))
                d_ball1 = float(np.linalg.norm(raw41[t + 1, 0:3] - raw41[t + 1, off : off + 3]))
                ball_touch = (d_ball0 < 230.0) or (d_ball1 < 230.0)
                if ball_touch:
                    continue
                # Skip mid-flip/mid-jump unobservable timer starts (still track separately? let's note cleanly)
                # Keep ALL non-ball-touch states, just tag whether mid-flip/jump or surface!
                ticks_1, kin_ok = estimate_update_ticks(
                    raw41[t, off : off + 3],
                    raw41[t + 1, off : off + 3],
                    raw41[t, off + 3 : off + 6],
                    raw41[t + 1, off + 3 : off + 6],
                    float(dt[t + 1]),
                )
                if ticks_1 < 6 or ticks_1 > 13 or not kin_ok:
                    continue

                on_s, surf = detect_surface_contact(raw41[t, off : off + 3], raw41[t, off + 12 : off + 15])
                mid_ability = bool(actors[t, p_idx, 0] > 0.5 or actors[t, p_idx, 1] > 0.5)
                opp_cc = RS_TABLE[int(pred_opp[t])]

                pos_e, vel_e, ang_e, rot_d, score = sweep_279_human_step(
                    ar, cars, raw41[t], actors[t], raw41[t + 1], p_idx, opp_cc, ticks_1
                )

                # Also test coast (zero controls)
                set_arena_fast(ar, cars, raw41[t], actors[t])
                cars[p_idx].set_controls(RS_COAST)
                cars[opp_idx].set_controls(opp_cc)
                ar.step(ticks_1)
                cs_c = cars[p_idx].get_state()
                coast_p = float(np.linalg.norm(cs_c.pos.as_numpy() - raw41[t + 1, off : off + 3]))
                coast_v = float(np.linalg.norm(cs_c.vel.as_numpy() - raw41[t + 1, off + 3 : off + 6]))

                best_bin = int(np.argmin(score))
                t5 = top5_p[t]
                # Near-oracle physics match mask among all 279 bins
                fit_mask = (
                    (pos_e <= pos_e[best_bin] + 2.5)
                    & (vel_e <= vel_e[best_bin] + 25.0)
                    & (ang_e <= ang_e[best_bin] + 0.40)
                )
                # Slightly looser match for human mid-interval timing / float16 jitter
                fit_loose = (
                    (pos_e <= pos_e[best_bin] + 4.0)
                    & (vel_e <= vel_e[best_bin] + 45.0)
                    & (ang_e <= ang_e[best_bin] + 0.65)
                )

                step1_records.append(
                    {
                        "surf": surf,
                        "on_surface": on_s,
                        "mid_ability": mid_ability,
                        "ticks": ticks_1,
                        "conf": float(conf_p[t]),
                        "oracle_pos": float(pos_e[best_bin]),
                        "oracle_vel": float(vel_e[best_bin]),
                        "oracle_ang": float(ang_e[best_bin]),
                        "oracle_rot": float(rot_d[best_bin]),
                        "coast_pos": coast_p,
                        "coast_vel": coast_v,
                        "top1_pos": float(pos_e[t5[0]]),
                        "top1_vel": float(vel_e[t5[0]]),
                        "top1_ang": float(ang_e[t5[0]]),
                        "top3_pos": float(pos_e[t5[:3]].min()),
                        "top3_vel": float(vel_e[t5[:3]].min()),
                        "top5_pos": float(pos_e[t5[:5]].min()),
                        "top5_vel": float(vel_e[t5[:5]].min()),
                        "tight_top1": bool(fit_mask[t5[0]]),
                        "tight_top3": bool(np.any(fit_mask[t5[:3]])),
                        "tight_top5": bool(np.any(fit_mask[t5[:5]])),
                        "loose_top1": bool(fit_loose[t5[0]]),
                        "loose_top3": bool(np.any(fit_loose[t5[:3]])),
                        "loose_top5": bool(np.any(fit_loose[t5[:5]])),
                        "n_tight_fits": int(fit_mask.sum()),
                    }
                )
                picked_1 += 1

            # ---- Fixed 5-Step Real Human Rollout Drift (IDM vs 279-Bin Per-Step Oracle vs Coast) ----
            picked_5 = 0
            for t in range(45, L - 15, 55):
                if picked_5 >= 8 or len(step5_records) >= max_5step_anchors:
                    break
                if not np.all(live[t : t + 8]):
                    continue
                # Require car actually updated entering t (so t is a fresh RBState, not stale!)
                if not rb_upd[t - 1]:
                    continue

                # Build sequence of 5 consecutive actual car RBState updates: u_0=t, u_1, u_2, u_3, u_4, u_5
                upd_rows = [t]
                cur = t
                while len(upd_rows) < 6 and cur + 1 < L - 1:
                    if not live[cur]:
                        break
                    cur += 1
                    if rb_upd[cur - 1]:
                        upd_rows.append(cur)
                if len(upd_rows) < 6:
                    continue
                end_row = upd_rows[-1]
                if end_row - t > 9:  # too many frozen frames in window
                    continue

                # Check no ball touch or demo across window
                ball_d = np.linalg.norm(
                    raw41[t : end_row + 1, 0:3] - raw41[t : end_row + 1, off : off + 3], axis=-1
                )
                if float(ball_d.min()) < 230.0:
                    continue

                # Estimate true car physics ticks for each of the 5 RBState updates
                seg_ticks = []
                valid_seg = True
                for m in range(5):
                    r0, r1 = upd_rows[m], upd_rows[m + 1]
                    env_sum = float(dt[r0 + 1 : r1 + 1].sum())
                    tk, _ = estimate_update_ticks(
                        raw41[r0, off : off + 3],
                        raw41[r1, off : off + 3],
                        raw41[r0, off + 3 : off + 6],
                        raw41[r1, off + 3 : off + 6],
                        env_sum,
                    )
                    if tk < 5 or tk > 16:
                        valid_seg = False
                        break
                    seg_ticks.append(tk)
                if not valid_seg:
                    continue

                on_s0, surf0 = detect_surface_contact(raw41[t, off : off + 3], raw41[t, off + 12 : off + 15])
                mid_ab0 = bool(actors[t, p_idx, 0] > 0.5 or actors[t, p_idx, 1] > 0.5)

                # Helper to step a control schedule and record exact-tick AND ±2-tick aligned error at step 1 and step 5
                def _rollout_5(mode: str):
                    set_arena_fast(ar, cars, raw41[t], actors[t])
                    p_end_tgt = raw41[end_row, off : off + 3]
                    v_end_tgt = raw41[end_row, off + 3 : off + 6]
                    p1_tgt = raw41[upd_rows[1], off : off + 3]
                    v1_tgt = raw41[upd_rows[1], off + 3 : off + 6]

                    total_t = sum(seg_ticks)
                    # Pre-build per-tick controls for player & opponent
                    p_sched = []
                    o_sched = []
                    for m in range(5):
                        r0, r1 = upd_rows[m], upd_rows[m + 1]
                        tk = seg_ticks[m]
                        if mode == "coast":
                            p_sched.extend([RS_COAST] * tk)
                            o_sched.extend([RS_TABLE[int(pred_opp[r0])]] * tk)
                        elif mode == "idm":
                            # Split tk ticks proportionally across rows [r0, r1)
                            n_rows = r1 - r0
                            for i_tk in range(tk):
                                r_use = r0 + min(n_rows - 1, (i_tk * n_rows) // tk)
                                p_sched.append(RS_TABLE[int(top5_p[r_use, 0])])
                                o_sched.append(RS_TABLE[int(pred_opp[r_use])])
                    # Pad 2 extra ticks using last control so we can check ±2 tick spatial alignment
                    p_sched.extend([p_sched[-1], p_sched[-1]])
                    o_sched.extend([o_sched[-1], o_sched[-1]])

                    p1_exact = v1_exact = 0.0
                    p5_exact = v5_exact = 0.0
                    p5_near = []
                    t1 = seg_ticks[0]
                    for tick_i in range(1, total_t + 3):
                        cars[p_idx].set_controls(p_sched[tick_i - 1])
                        cars[opp_idx].set_controls(o_sched[tick_i - 1])
                        ar.step(1)
                        cs = cars[p_idx].get_state()
                        if tick_i == t1:
                            p1_exact = float(np.linalg.norm(cs.pos.as_numpy() - p1_tgt))
                            v1_exact = float(np.linalg.norm(cs.vel.as_numpy() - v1_tgt))
                        if abs(tick_i - total_t) <= 2:
                            p5_near.append(float(np.linalg.norm(cs.pos.as_numpy() - p_end_tgt)))
                        if tick_i == total_t:
                            p5_exact = float(np.linalg.norm(cs.pos.as_numpy() - p_end_tgt))
                            v5_exact = float(np.linalg.norm(cs.vel.as_numpy() - v_end_tgt))
                    return p1_exact, v1_exact, p5_exact, v5_exact, float(min(p5_near))

                # Also compute greedy 279-bin per-step Oracle rollout (chained closed-loop!)
                def _rollout_5_oracle():
                    # Start from t, at each of the 5 updates pick best of 279 from current simulated state
                    set_arena_fast(ar, cars, raw41[t], actors[t])
                    # Snapshot state via get_state before each segment
                    p1_ex = p5_ex = v5_ex = 0.0
                    p5_near = []
                    for m in range(5):
                        r0, r1 = upd_rows[m], upd_rows[m + 1]
                        tk = seg_ticks[m]
                        # Save current ball & cars states
                        b_snap = ar.ball.get_state()
                        c_snaps = [cars[0].get_state(), cars[1].get_state()]
                        p_tgt = raw41[r1, off : off + 3]
                        v_tgt = raw41[r1, off + 3 : off + 6]
                        w_tgt = raw41[r1, off + 6 : off + 9]
                        opp_cc = RS_TABLE[int(pred_opp[r0])]

                        best_sc = 1e18
                        best_a = 0
                        for a in range(279):
                            ar.ball.set_state(b_snap)
                            cars[0].set_state(c_snaps[0])
                            cars[1].set_state(c_snaps[1])
                            cars[p_idx].set_controls(RS_TABLE[a])
                            cars[opp_idx].set_controls(opp_cc)
                            ar.step(tk)
                            cs = cars[p_idx].get_state()
                            sc = (
                                float(np.linalg.norm(cs.pos.as_numpy() - p_tgt)) / 4.0
                                + float(np.linalg.norm(cs.vel.as_numpy() - v_tgt)) / 25.0
                                + float(np.linalg.norm(cs.ang_vel.as_numpy() - w_tgt)) / 0.35
                            )
                            if sc < best_sc:
                                best_sc = sc
                                best_a = a

                        # Advance arena with best_a
                        ar.ball.set_state(b_snap)
                        cars[0].set_state(c_snaps[0])
                        cars[1].set_state(c_snaps[1])
                        cars[p_idx].set_controls(RS_TABLE[best_a])
                        cars[opp_idx].set_controls(opp_cc)
                        if m < 4:
                            ar.step(tk)
                            if m == 0:
                                p1_ex = float(np.linalg.norm(cars[p_idx].get_state().pos.as_numpy() - p_tgt))
                        else:
                            for sub_i in range(1, tk + 3):
                                cars[p_idx].set_controls(RS_TABLE[best_a])
                                cars[opp_idx].set_controls(opp_cc)
                                ar.step(1)
                                cs = cars[p_idx].get_state()
                                if abs(sub_i - tk) <= 2:
                                    p5_near.append(float(np.linalg.norm(cs.pos.as_numpy() - p_tgt)))
                                if sub_i == tk:
                                    p5_ex = float(np.linalg.norm(cs.pos.as_numpy() - p_tgt))
                                    v5_ex = float(np.linalg.norm(cs.vel.as_numpy() - v_tgt))
                    return p1_ex, p5_ex, v5_ex, float(min(p5_near))

                idm_p1, idm_v1, idm_p5, idm_v5, idm_p5_al = _rollout_5("idm")
                cst_p1, cst_v1, cst_p5, cst_v5, cst_p5_al = _rollout_5("coast")
                orc_p1, orc_p5, orc_v5, orc_p5_al = _rollout_5_oracle()

                step5_records.append(
                    {
                        "surf": surf0,
                        "on_surface": on_s0,
                        "mid_ability": mid_ab0,
                        "total_ticks": int(sum(seg_ticks)),
                        "idm_p1": idm_p1,
                        "idm_v1": idm_v1,
                        "idm_p5": idm_p5,
                        "idm_v5": idm_v5,
                        "idm_p5_aligned": idm_p5_al,
                        "coast_p5": cst_p5,
                        "coast_p5_aligned": cst_p5_al,
                        "oracle_p1": orc_p1,
                        "oracle_p5": orc_p5,
                        "oracle_v5": orc_v5,
                        "oracle_p5_aligned": orc_p5_al,
                    }
                )
                picked_5 += 1

    def _agg_step1(recs: list[dict]) -> dict:
        if not recs:
            return {"n": 0}
        arr_f = lambda k: np.array([r[k] for r in recs], dtype=np.float64)
        return {
            "n": len(recs),
            "tight_physics_match_top1": float(arr_f("tight_top1").mean()),
            "tight_physics_match_top3": float(arr_f("tight_top3").mean()),
            "tight_physics_match_top5": float(arr_f("tight_top5").mean()),
            "loose_physics_match_top1": float(arr_f("loose_top1").mean()),
            "loose_physics_match_top3": float(arr_f("loose_top3").mean()),
            "loose_physics_match_top5": float(arr_f("loose_top5").mean()),
            "median_pos_uu": {
                "oracle_279": float(np.median(arr_f("oracle_pos"))),
                "top1": float(np.median(arr_f("top1_pos"))),
                "top3": float(np.median(arr_f("top3_pos"))),
                "top5": float(np.median(arr_f("top5_pos"))),
                "coast": float(np.median(arr_f("coast_pos"))),
            },
            "p90_pos_uu": {
                "oracle_279": float(np.percentile(arr_f("oracle_pos"), 90)),
                "top1": float(np.percentile(arr_f("top1_pos"), 90)),
                "top3": float(np.percentile(arr_f("top3_pos"), 90)),
                "top5": float(np.percentile(arr_f("top5_pos"), 90)),
                "coast": float(np.percentile(arr_f("coast_pos"), 90)),
            },
            "median_vel_uus": {
                "oracle_279": float(np.median(arr_f("oracle_vel"))),
                "top1": float(np.median(arr_f("top1_vel"))),
                "top3": float(np.median(arr_f("top3_vel"))),
                "top5": float(np.median(arr_f("top5_vel"))),
                "coast": float(np.median(arr_f("coast_vel"))),
            },
            "p90_vel_uus": {
                "oracle_279": float(np.percentile(arr_f("oracle_vel"), 90)),
                "top1": float(np.percentile(arr_f("top1_vel"), 90)),
                "top3": float(np.percentile(arr_f("top3_vel"), 90)),
                "top5": float(np.percentile(arr_f("top5_vel"), 90)),
                "coast": float(np.percentile(arr_f("coast_vel"), 90)),
            },
        }

    def _agg_step5(recs: list[dict]) -> dict:
        if not recs:
            return {"n": 0}
        arr_f = lambda k: np.array([r[k] for r in recs], dtype=np.float64)
        return {
            "n": len(recs),
            "step1_pos_median_uu": {
                "oracle_279": float(np.median(arr_f("oracle_p1"))),
                "idm": float(np.median(arr_f("idm_p1"))),
            },
            "step5_exact_tick_pos_median_uu": {
                "oracle_279": float(np.median(arr_f("oracle_p5"))),
                "idm": float(np.median(arr_f("idm_p5"))),
                "coast": float(np.median(arr_f("coast_p5"))),
            },
            "step5_exact_tick_pos_p90_uu": {
                "oracle_279": float(np.percentile(arr_f("oracle_p5"), 90)),
                "idm": float(np.percentile(arr_f("idm_p5"), 90)),
                "coast": float(np.percentile(arr_f("coast_p5"), 90)),
            },
            "step5_aligned_pm2t_pos_median_uu": {
                "oracle_279": float(np.median(arr_f("oracle_p5_aligned"))),
                "idm": float(np.median(arr_f("idm_p5_aligned"))),
                "coast": float(np.median(arr_f("coast_p5_aligned"))),
            },
            "step5_aligned_pm2t_pos_p90_uu": {
                "oracle_279": float(np.percentile(arr_f("oracle_p5_aligned"), 90)),
                "idm": float(np.percentile(arr_f("idm_p5_aligned"), 90)),
                "coast": float(np.percentile(arr_f("coast_p5_aligned"), 90)),
            },
            "step5_under_20uu_aligned_rate": {
                "oracle_279": float((arr_f("oracle_p5_aligned") <= 20.0).mean()),
                "idm": float((arr_f("idm_p5_aligned") <= 20.0).mean()),
                "coast": float((arr_f("coast_p5_aligned") <= 20.0).mean()),
            },
            "step5_vel_median_uus": {
                "oracle_279": float(np.median(arr_f("oracle_v5"))),
                "idm": float(np.median(arr_f("idm_v5"))),
            },
        }

    # Filter subsets for transparent breakdown
    clean1 = [r for r in step1_records if r["oracle_pos"] <= 8.0 and r["oracle_vel"] <= 60.0]
    clean1_floor = [r for r in clean1 if r["surf"] == "floor"]
    clean1_wall = [r for r in clean1 if r["surf"] in ("wall", "ceiling")]
    clean1_air = [r for r in clean1 if r["surf"] in ("air", "ramp")]
    clean1_hi_conf = [r for r in clean1 if r["conf"] >= 0.70]

    clean5 = [r for r in step5_records if r["oracle_p5_aligned"] <= 20.0]
    clean5_floor = [r for r in clean5 if r["surf"] == "floor"]
    clean5_wall = [r for r in clean5 if r["surf"] in ("wall", "ceiling")]
    clean5_air = [r for r in clean5 if r["surf"] in ("air", "ramp")]

    out = {
        "checkpoint": str(ckpt_path.resolve().relative_to(ROOT)).replace("\\", "/"),
        "epoch": int(wrapper.ck.get("epoch", -1)),
        "shards": shards,
        "replays_evaluated": replays_seen,
        "live_human_frames": total_live,
        "elapsed_seconds": round(time.time() - t0, 2),
        "flag_agreement_top135": {
            "boost_fuel_available_n": boost_fuel_n,
            "boost_top1_acc": boost_top1_acc / max(boost_fuel_n, 1),
            "boost_top3_hit": boost_top3_hit / max(boost_fuel_n, 1),
            "boost_top5_hit": boost_top5_hit / max(boost_fuel_n, 1),
            "jump_dodge_onsets_n": jump_onsets,
            "jump_pm1_top1_recall": jump_pm1_top1 / max(jump_onsets, 1),
            "jump_pm1_top3_recall": jump_pm1_top3 / max(jump_onsets, 1),
            "jump_pm1_top5_recall": jump_pm1_top5 / max(jump_onsets, 1),
        },
        "step1_279bin_physics_top135": {
            "all_unfiltered": _agg_step1(step1_records),
            "oracle_valid_all": _agg_step1(clean1),
            "oracle_valid_floor": _agg_step1(clean1_floor),
            "oracle_valid_wall_ceiling": _agg_step1(clean1_wall),
            "oracle_valid_air": _agg_step1(clean1_air),
            "oracle_valid_conf_ge_070": _agg_step1(clean1_hi_conf),
        },
        "step5_fixed_rollout_drift": {
            "all_unfiltered": _agg_step5(step5_records),
            "oracle_valid_all": _agg_step5(clean5),
            "oracle_valid_floor": _agg_step5(clean5_floor),
            "oracle_valid_wall_ceiling": _agg_step5(clean5_wall),
            "oracle_valid_air": _agg_step5(clean5_air),
        },
    }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--checkpoint",
        type=Path,
        default=ROOT / "runs" / "production_b2" / "models" / "prod_b2_transformer_6m" / "best_ema_compat.pt",
    )
    ap.add_argument("--shards", nargs="+", default=["shard_00000", "shard_00001"])
    ap.add_argument("--max-replays-per-shard", type=int, default=25)
    ap.add_argument("--max-1step", type=int, default=400)
    ap.add_argument("--max-5step", type=int, default=200)
    ap.add_argument(
        "--output",
        type=Path,
        default=ROOT / "diagnostics" / "results" / "real_human_b2_eval.json",
    )
    args = ap.parse_args()

    res = eval_human_ballchasing(
        args.checkpoint,
        shards=args.shards,
        max_replays_per_shard=args.max_replays_per_shard,
        max_1step_anchors=args.max_1step,
        max_5step_anchors=args.max_5step,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved -> {args.output} in {res['elapsed_seconds']}s")

    fa = res["flag_agreement_top135"]
    print(
        f"\nREAL HUMAN FLAGS ({res['replays_evaluated']} replays, {res['live_human_frames']:,} live frames):"
        f"\n  Boost Acc  Top-1/3/5: {fa['boost_top1_acc']*100:.2f}% / {fa['boost_top3_hit']*100:.2f}% / {fa['boost_top5_hit']*100:.2f}%"
        f"\n  Jump ±1f   Top-1/3/5: {fa['jump_pm1_top1_recall']*100:.2f}% / {fa['jump_pm1_top3_recall']*100:.2f}% / {fa['jump_pm1_top5_recall']*100:.2f}%"
    )

    print("\n1-STEP REAL HUMAN 279-BIN PHYSICS MATCH (Top-1 / Top-3 / Top-5):")
    for k, v in res["step1_279bin_physics_top135"].items():
        if v["n"] == 0:
            continue
        print(
            f"  {k:26s} (N={v['n']:3d}): "
            f"Tight {v['tight_physics_match_top1']*100:5.1f}% / {v['tight_physics_match_top3']*100:5.1f}% / {v['tight_physics_match_top5']*100:5.1f}% | "
            f"Loose {v['loose_physics_match_top1']*100:5.1f}% / {v['loose_physics_match_top3']*100:5.1f}% / {v['loose_physics_match_top5']*100:5.1f}% | "
            f"med pos (Orc/T1/T3/T5/Cst): "
            f"{v['median_pos_uu']['oracle_279']:.2f}/{v['median_pos_uu']['top1']:.2f}/{v['median_pos_uu']['top3']:.2f}/{v['median_pos_uu']['top5']:.2f}/{v['median_pos_uu']['coast']:.2f} uu"
        )

    print("\n5-STEP FIXED REAL HUMAN ROLLOUT DRIFT (IDM vs 279-Bin Oracle vs Coast):")
    for k, v in res["step5_fixed_rollout_drift"].items():
        if v["n"] == 0:
            continue
        print(
            f"  {k:26s} (N={v['n']:3d}): "
            f"exact med (Orc/IDM/Cst) {v['step5_exact_tick_pos_median_uu']['oracle_279']:.1f}/{v['step5_exact_tick_pos_median_uu']['idm']:.1f}/{v['step5_exact_tick_pos_median_uu']['coast']:.1f} uu | "
            f"±2t-aligned med/p90: Orc {v['step5_aligned_pm2t_pos_median_uu']['oracle_279']:.1f}/{v['step5_aligned_pm2t_pos_p90_uu']['oracle_279']:.1f} | "
            f"IDM {v['step5_aligned_pm2t_pos_median_uu']['idm']:.1f}/{v['step5_aligned_pm2t_pos_p90_uu']['idm']:.1f} | "
            f"Coast {v['step5_aligned_pm2t_pos_median_uu']['coast']:.1f}/{v['step5_aligned_pm2t_pos_p90_uu']['coast']:.1f} uu"
        )


if __name__ == "__main__":
    main()
