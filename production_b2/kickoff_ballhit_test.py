"""Physical Ball-Hit & Goal-Scoring Open-Loop Replay Test for Uploaded B2 IDM Labels.

Directly tests whether the ACTUAL uploaded `v2-15hz-idm/{gc,champ3}/*.idm.npz.zst`
action labels physically accomplish real Rocket League objectives in RocketSim
with ZERO state feedback (blindfolded open-loop replay):

  Test A — Real Human Kickoff Ball-Hit Test (zero hidden-state init!):
    Starts at real human kickoffs (vel=0, stationary ball at (0,0,93), zero hidden timers)
    3,000–4,600 uu away from the ball, and replays uploaded IDM actions open-loop for 3.5s.
    Measures:
      - Solo Kickoff Ball-Hit Rate (opponent parked aside: did the car reach & hit the ball?)
      - Closest distance to ball center & lateral offset at midfield (y=0)
      - 1v1 Simultaneous Kickoff Ball-Hit Rate (both cars replaying uploaded IDM actions)
      - Compares `idm_top1` vs `idm_top5_sample` vs `coast`

  Test B — Real Human Shot / Goal-Scoring Approach Test (0.5s & 1.0s open-loop):
    Finds real human goal-scoring shots (ball touch -> ball enters opponent net within 2.5s)
    and general high-speed ball touches, initializes RocketSim ONCE 0.5s (8 steps) or 1.0s
    (15 steps) BEFORE the touch, and replays uploaded IDM actions open-loop through impact
    and follow-through.
    Measures:
      - Ball-Hit Rate (did the blindfolded car actually connect with the moving ball?)
      - Post-hit shot direction alignment (angle vs real human shot velocity)
      - Actual RocketSim Goal-Scored Rate on real human goal-scoring shots!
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

from production_b2.b2_features import shard_to_b2_inputs
from production_b2.drift_sim_b2 import RS_COAST, RS_TABLE, init_arena_from_state
from production_b2.label_shards import B2Client
from rlgym.rocket_league.sim import RocketSimEngine
from simulation import reset


def _park_car_away(car, team_sign: float) -> None:
    cs = car.get_state()
    cs.pos = rs.Vec(3500.0 * team_sign, 4500.0 * team_sign, 17.0)
    cs.vel = rs.Vec(0.0, 0.0, 0.0)
    cs.ang_vel = rs.Vec(0.0, 0.0, 0.0)
    cs.is_on_ground = True
    cs.wheels_with_contact = (True, True, True, True)
    car.set_state(cs)


def _sample_top5_actions(tk_ids: np.ndarray, tk_prb: np.ndarray, t1: np.ndarray, rng: np.random.Generator) -> list[rs.CarControls]:
    out = []
    for k in range(len(t1)):
        pr = np.maximum(tk_prb[k].astype(np.float64), 0.0)
        s = pr.sum()
        if s > 0:
            pr /= s
            pick = int(rng.choice(len(pr), p=pr))
            out.append(RS_TABLE[int(tk_ids[k, pick])])
        else:
            out.append(RS_TABLE[int(t1[k])])
    return out


def sim_kickoff_episode(
    ar,
    cars,
    raw41_seg: np.ndarray,
    actors_seg: np.ndarray,
    dt_steps: np.ndarray,
    act0: list[rs.CarControls],
    act1: list[rs.CarControls],
    target_p: int,
    solo: bool,
) -> dict:
    """Replay a kickoff open-loop from stationary spawn and measure ball hit & miss offset."""
    init_arena_from_state(ar, cars, raw41_seg[0], actors_seg[0])
    # Force exact clean kickoff state (stationary ball at exact center, grounded cars, zero hidden timers)
    b = rs.BallState()
    b.pos = rs.Vec(0.0, 0.0, 92.75)
    b.vel = rs.Vec(0.0, 0.0, 0.0)
    b.ang_vel = rs.Vec(0.0, 0.0, 0.0)
    ar.ball.set_state(b)
    if solo:
        _park_car_away(cars[1 - target_p], 1.0 if target_p == 0 else -1.0)

    target_car_id = cars[target_p].id
    valid_car_ids = {target_car_id} if solo else {cars[0].id, cars[1].id}
    touched_by_car = [False]

    def _on_touch(**kw):
        if kw["car"].id in valid_car_ids:
            touched_by_car[0] = True

    ar.set_ball_touch_callback(_on_touch)

    min_dist = 1e9
    hit_tick = -1
    hit_ball_spd = 0.0
    max_ball_spd = 0.0
    lat_at_y0 = None
    prev_y = None
    prev_x = None
    tot_ticks = 0

    for k in range(len(dt_steps)):
        n_ticks = int(np.clip(round(float(dt_steps[k]) * 120.0), 1, 14))
        cars[0].set_controls(act0[k] if (not solo or target_p == 0) else RS_COAST)
        cars[1].set_controls(act1[k] if (not solo or target_p == 1) else RS_COAST)
        for _ in range(n_ticks):
            ar.step(1)
            tot_ticks += 1
            bs = ar.ball.get_state()
            cs = cars[target_p].get_state()
            bp = np.array([bs.pos.x, bs.pos.y, bs.pos.z], dtype=np.float32)
            bv = np.array([bs.vel.x, bs.vel.y, bs.vel.z], dtype=np.float32)
            cp = np.array([cs.pos.x, cs.pos.y, cs.pos.z], dtype=np.float32)
            d = float(np.linalg.norm(cp - bp))
            if d < min_dist:
                min_dist = d
            bspd = float(np.linalg.norm(bv))
            if bspd > max_ball_spd:
                max_ball_spd = bspd
            if hit_tick < 0 and touched_by_car[0]:
                hit_tick = tot_ticks
                hit_ball_spd = bspd
            if lat_at_y0 is None and prev_y is not None:
                if (prev_y <= 0.0 <= cp[1]) or (prev_y >= 0.0 >= cp[1]):
                    denom = cp[1] - prev_y
                    alpha = (0.0 - prev_y) / denom if abs(denom) > 1e-6 else 0.0
                    lat_at_y0 = abs(prev_x + alpha * (cp[0] - prev_x))
            prev_x, prev_y = float(cp[0]), float(cp[1])
            if hit_tick > 0 and tot_ticks >= hit_tick + 12:
                break
        if hit_tick > 0 and tot_ticks >= hit_tick + 12:
            break

    return {
        "hit": bool(hit_tick > 0),
        "hit_time_s": round(hit_tick / 120.0, 3) if hit_tick > 0 else None,
        "hit_ball_spd": round(max_ball_spd, 1),
        "min_dist_uu": round(min_dist, 1),
        "lat_at_y0_uu": round(lat_at_y0, 1) if lat_at_y0 is not None else None,
    }


def sim_shot_approach(
    ar,
    cars,
    raw41_seg: np.ndarray,     # [K + post + 1, 41]
    actors_seg: np.ndarray,
    dt_steps: np.ndarray,      # [K + post]
    act0: list[rs.CarControls],
    act1: list[rs.CarControls],
    target_p: int,
    touch_step_k: int,         # index of real human touch within seg
    gt_post_ball_vel: np.ndarray,
    goal_y_sign: float,        # +1.0 for blue attacking +Y, -1.0 for orange attacking -Y
) -> dict:
    """Start `touch_step_k` steps BEFORE a real human shot/goal touch and replay open-loop.

    Uses RocketSim's real car-specific ball-touch callback and goal-scored callback so
    unrelated floor/wall bounces or unhit goals are never falsely credited.
    """
    init_arena_from_state(ar, cars, raw41_seg[0], actors_seg[0])

    target_car_id = cars[target_p].id
    expected_scoring_team = int(rs.Team.BLUE) if goal_y_sign > 0 else int(rs.Team.ORANGE)
    touch_flag = [False]
    goal_flag = [False]

    def _on_touch(**kw):
        if kw["car"].id == target_car_id:
            touch_flag[0] = True

    def _on_goal(**kw):
        if int(kw["team"]) == expected_scoring_team:
            goal_flag[0] = True

    ar.set_ball_touch_callback(_on_touch)
    ar.set_goal_score_callback(_on_goal)

    min_dist_win = 1e9
    hit = False
    best_ball_vel_after = None
    best_dv = 0.0
    scored = False
    scored_after_hit = False

    prev_bv = raw41_seg[0, 3:6].copy()

    # Step through touch window then let ball flight complete to check goal callback
    n_action_steps = len(dt_steps)
    for k in range(n_action_steps):
        n_ticks = int(np.clip(round(float(dt_steps[k]) * 120.0), 1, 14))
        cars[0].set_controls(act0[k])
        cars[1].set_controls(act1[k])
        for _ in range(n_ticks):
            touch_flag[0] = False
            ar.step(1)
            bs = ar.ball.get_state()
            cs = cars[target_p].get_state()
            bp = np.array([bs.pos.x, bs.pos.y, bs.pos.z], dtype=np.float32)
            bv = np.array([bs.vel.x, bs.vel.y, bs.vel.z], dtype=np.float32)
            cp = np.array([cs.pos.x, cs.pos.y, cs.pos.z], dtype=np.float32)

            d = float(np.linalg.norm(cp - bp))
            if abs(k - touch_step_k) <= 5 and d < min_dist_win:
                min_dist_win = d

            dv = float(np.linalg.norm(bv - prev_bv))
            # Genuine RocketSim car-specific touch callback within the shot window
            if touch_flag[0] and abs(k - touch_step_k) <= 6:
                hit = True
                if dv >= best_dv or best_ball_vel_after is None:
                    best_dv = dv
                    best_ball_vel_after = bv.copy()
            prev_bv = bv

            if goal_flag[0] or ((bp[1] * goal_y_sign) > 5212.75 and abs(bp[0]) < 893.0 and bp[2] < 642.0):
                scored = True
                scored_after_hit = hit
                break
        if scored:
            break

    # If shooter touched the ball and hasn't scored yet, let ball fly out another 1.5s (180 ticks)
    if hit and not scored:
        _park_car_away(cars[0], 1.0)
        _park_car_away(cars[1], -1.0)
        for _ in range(180):
            ar.step(1)
            bs = ar.ball.get_state()
            if goal_flag[0] or ((bs.pos.y * goal_y_sign) > 5212.75 and abs(bs.pos.x) < 893.0 and bs.pos.z < 642.0):
                scored = True
                scored_after_hit = True
                break

    angle_deg = None
    if hit and best_ball_vel_after is not None:
        n1 = float(np.linalg.norm(best_ball_vel_after))
        n2 = float(np.linalg.norm(gt_post_ball_vel))
        if n1 > 50.0 and n2 > 50.0:
            cos = float(np.clip(np.dot(best_ball_vel_after, gt_post_ball_vel) / (n1 * n2), -1.0, 1.0))
            angle_deg = round(float(np.degrees(np.arccos(cos))), 1)

    return {
        "hit": hit,
        "scored": scored_after_hit,
        "any_goal": scored,
        "min_dist_uu": round(min_dist_win, 1),
        "shot_angle_deg": angle_deg,
    }


def _agg_kickoffs(recs: list[dict]) -> dict:
    if not recs:
        return {"n": 0}
    hits = [r["hit"] for r in recs]
    dists = [r["min_dist_uu"] for r in recs]
    lats = [r["lat_at_y0_uu"] for r in recs if r["lat_at_y0_uu"] is not None]
    spds = [r["hit_ball_spd"] for r in recs if r["hit"]]
    return {
        "n": len(recs),
        "ball_hit_rate": round(float(np.mean(hits)), 4),
        "min_dist_med_uu": round(float(np.median(dists)), 1),
        "min_dist_p75_uu": round(float(np.percentile(dists, 75)), 1),
        "lat_y0_med_uu": round(float(np.median(lats)), 1) if lats else None,
        "hit_ball_spd_med_uus": round(float(np.median(spds)), 1) if spds else None,
    }


def _agg_shots(recs: list[dict]) -> dict:
    if not recs:
        return {"n": 0}
    hits = [r["hit"] for r in recs]
    scored = [r["scored"] for r in recs]
    dists = [r["min_dist_uu"] for r in recs]
    angs = [r["shot_angle_deg"] for r in recs if r["shot_angle_deg"] is not None]
    return {
        "n": len(recs),
        "ball_hit_rate": round(float(np.mean(hits)), 4),
        "goal_scored_rate": round(float(np.mean(scored)), 4),
        "min_dist_med_uu": round(float(np.median(dists)), 1),
        "shot_angle_med_deg": round(float(np.median(angs)), 1) if angs else None,
        "shot_within_15deg_rate": round(float(np.mean([a <= 15.0 for a in angs])), 4) if angs else None,
    }


def run_split_tests(
    b2: B2Client,
    ar,
    cars,
    split: str,
    shard_stems: list[str],
    max_kickoffs: int,
    max_goals: int,
    seed: int,
    idm_root: str = "v2-15hz-idm",
) -> dict:
    src_pref = f"v2-15hz/{split}/"
    idm_pref = f"{idm_root.rstrip('/')}/{split}/"
    rng = np.random.default_rng(seed)

    ko_solo = {"idm_top1": [], "idm_top5_sample": [], "coast": []}
    ko_1v1 = {"idm_top1": [], "idm_top5_sample": []}
    shot_05s = {"idm_top1": [], "idm_top5_sample": [], "coast": []}
    shot_10s = {"idm_top1": [], "idm_top5_sample": [], "coast": []}

    with tempfile.TemporaryDirectory(prefix=f"ko_shot_{split}_") as tmpdir:
        tmp = Path(tmpdir)
        for stem in shard_stems:
            if len(ko_solo["idm_top1"]) >= max_kickoffs and len(shot_05s["idm_top1"]) >= max_goals:
                break
            t0_sh = time.perf_counter()
            print(f"\n[Kickoff+Shot {split}] Downloading {stem} ...", flush=True)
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

                replays = meta["replays"]
                rep_order = rng.permutation(len(replays))

                for ri in rep_order:
                    if len(ko_solo["idm_top1"]) >= max_kickoffs and len(shot_05s["idm_top1"]) >= max_goals:
                        break
                    rep = replays[int(ri)]
                    s, L = int(rep["start"]), int(rep["length"])
                    if s + L > N or L < 120:
                        continue

                    blk = arr[s : s + L]
                    v_rep = valid[s : s + L]
                    self_team = rep.get("self_team", "blue")
                    t1_rep = top1[s : s + L]
                    tk_ids_rep = topk_ids[s : s + L]
                    tk_prb_rep = topk_probs[s : s + L]
                    if self_team == "orange":
                        t1_rep = t1_rep[:, ::-1]
                        tk_ids_rep = tk_ids_rep[:, ::-1]
                        tk_prb_rep = tk_prb_rep[:, ::-1]
                    raw41, actors, _, dt = shard_to_b2_inputs(blk, self_team)
                    kickoff_flag = blk[:, c_idx["env.kickoff"]] > 0

                    ball_pos = raw41[:, 0:3]
                    ball_vel = raw41[:, 3:6]
                    ball_spd = np.linalg.norm(ball_vel, axis=-1)

                    # ---- TEST A: KICKOFFS ----
                    if len(ko_solo["idm_top1"]) < max_kickoffs:
                        # Find stationary ball at (0,0) while kickoff is active, then find first car acceleration
                        at_center = (np.abs(ball_pos[:, 0]) < 8.0) & (np.abs(ball_pos[:, 1]) < 8.0) & (ball_spd < 5.0)
                        c0_spd = np.linalg.norm(raw41[:, 12:15], axis=-1)
                        c1_spd = np.linalg.norm(raw41[:, 28:31], axis=-1)

                        # Scan kickoff starts spaced at least 80 frames apart
                        t = 1
                        while t < L - 60 and len(ko_solo["idm_top1"]) < max_kickoffs:
                            # Detect start of kickoff drive: ball at center, car stationary at t and starts moving at t+1..t+3
                            if at_center[t] and c0_spd[t] < 20.0 and c1_spd[t] < 20.0 and (c0_spd[t + 2] > 80.0 or c1_spd[t + 2] > 80.0):
                                H_ko = 52  # ~3.5s
                                if not v_rep[t : t + H_ko].all():
                                    t += 30
                                    continue
                                dt_ko = dt[t + 1 : t + H_ko + 1]
                                if (dt_ko < 0.03).any() or (dt_ko > 0.12).any():
                                    t += 30
                                    continue
                                # Verify real human actually hit kickoff ball within H_ko
                                hit_frames = np.flatnonzero(ball_spd[t + 5 : t + H_ko] > 200.0)
                                if len(hit_frames) == 0:
                                    t += 30
                                    continue
                                gt_hit_k = int(hit_frames[0]) + 5

                                # Check which car(s) actually went for the kickoff (got within 260 uu of center around hit)
                                d0_hit = float(np.linalg.norm(raw41[t + gt_hit_k, 9:12] - ball_pos[t + gt_hit_k]))
                                d1_hit = float(np.linalg.norm(raw41[t + gt_hit_k, 25:28] - ball_pos[t + gt_hit_k]))

                                a0_t1 = [RS_TABLE[int(t1_rep[t + k, 0])] for k in range(H_ko)]
                                a1_t1 = [RS_TABLE[int(t1_rep[t + k, 1])] for k in range(H_ko)]
                                a0_t5 = _sample_top5_actions(tk_ids_rep[t : t + H_ko, 0], tk_prb_rep[t : t + H_ko, 0], t1_rep[t : t + H_ko, 0], rng)
                                a1_t5 = _sample_top5_actions(tk_ids_rep[t : t + H_ko, 1], tk_prb_rep[t : t + H_ko, 1], t1_rep[t : t + H_ko, 1], rng)
                                a_cst = [RS_COAST] * H_ko

                                r41_ko = raw41[t : t + H_ko + 1]
                                act_ko = actors[t : t + H_ko + 1]

                                # Test whichever car went for kickoff (or both!) in Solo mode
                                for p_go, d_go in ((0, d0_hit), (1, d1_hit)):
                                    if d_go < 260.0 and len(ko_solo["idm_top1"]) < max_kickoffs:
                                        ko_solo["idm_top1"].append(sim_kickoff_episode(ar, cars, r41_ko, act_ko, dt_ko, a0_t1, a1_t1, p_go, solo=True))
                                        ko_solo["idm_top5_sample"].append(sim_kickoff_episode(ar, cars, r41_ko, act_ko, dt_ko, a0_t5, a1_t5, p_go, solo=True))
                                        ko_solo["coast"].append(sim_kickoff_episode(ar, cars, r41_ko, act_ko, dt_ko, a_cst, a_cst, p_go, solo=True))

                                # 1v1 simultaneous kickoff when both went
                                if d0_hit < 260.0 and d1_hit < 260.0 and len(ko_1v1["idm_top1"]) < max_kickoffs:
                                    ko_1v1["idm_top1"].append(sim_kickoff_episode(ar, cars, r41_ko, act_ko, dt_ko, a0_t1, a1_t1, 0, solo=False))
                                    ko_1v1["idm_top5_sample"].append(sim_kickoff_episode(ar, cars, r41_ko, act_ko, dt_ko, a0_t5, a1_t5, 0, solo=False))

                                t += 80
                            else:
                                t += 1

                    # ---- TEST B: REAL HUMAN GOAL-SCORING SHOTS ----
                    if len(shot_05s["idm_top1"]) < max_goals:
                        # Find frames where ball enters a goal (|y| > 5050, |x| < 893, z < 642)
                        in_blue_goal = (ball_pos[:, 1] < -5050.0) & (np.abs(ball_pos[:, 0]) < 893.0) & (ball_pos[:, 2] < 642.0)
                        in_org_goal = (ball_pos[:, 1] > 5050.0) & (np.abs(ball_pos[:, 0]) < 893.0) & (ball_pos[:, 2] < 642.0)

                        ball_dv = np.zeros(L, dtype=np.float32)
                        ball_dv[1:] = np.linalg.norm(ball_vel[1:] - ball_vel[:-1], axis=-1)

                        t_g = 40
                        while t_g < L - 5 and len(shot_05s["idm_top1"]) < max_goals:
                            if in_org_goal[t_g] or in_blue_goal[t_g]:
                                scorer_p = 0 if in_org_goal[t_g] else 1
                                goal_sign = 1.0 if scorer_p == 0 else -1.0
                                off = 9 + 16 * scorer_p
                                # Walk backward up to 35 frames (~2.3s) to find the scoring touch
                                t_touch = -1
                                for tb in range(t_g - 1, max(20, t_g - 35), -1):
                                    d_car = float(np.linalg.norm(raw41[tb, off : off + 3] - ball_pos[tb]))
                                    if d_car < 230.0 and ball_dv[tb + 1] > 200.0:
                                        t_touch = tb
                                        break
                                if t_touch > 20:
                                    gt_post_v = ball_vel[min(t_touch + 2, L - 1)]
                                    for lead_k, bucket in ((8, shot_05s), (15, shot_10s)):
                                        t0 = t_touch - lead_k
                                        post_k = min(t_g - t_touch + 4, 38)
                                        H_sh = lead_k + post_k
                                        if t0 < 2 or t0 + H_sh + 1 >= L:
                                            continue
                                        if not v_rep[t0 : t0 + H_sh].all():
                                            continue
                                        if kickoff_flag[t0 : t0 + H_sh].any():
                                            continue
                                        dt_sh = dt[t0 + 1 : t0 + H_sh + 1]
                                        if (dt_sh < 0.03).any() or (dt_sh > 0.12).any():
                                            continue
                                        # Ensure shooter car starts at least 260 uu away from ball (must actually drive/aim to hit it!)
                                        d0_ball = float(np.linalg.norm(raw41[t0, off : off + 3] - ball_pos[t0]))
                                        if d0_ball < 260.0:
                                            continue

                                        r41_sh = raw41[t0 : t0 + H_sh + 1]
                                        act_sh = actors[t0 : t0 + H_sh + 1]
                                        a0_t1 = [RS_TABLE[int(t1_rep[t0 + k, 0])] for k in range(H_sh)]
                                        a1_t1 = [RS_TABLE[int(t1_rep[t0 + k, 1])] for k in range(H_sh)]
                                        a_t5 = _sample_top5_actions(
                                            tk_ids_rep[t0 : t0 + H_sh, scorer_p],
                                            tk_prb_rep[t0 : t0 + H_sh, scorer_p],
                                            t1_rep[t0 : t0 + H_sh, scorer_p],
                                            rng,
                                        )
                                        a_cst = [RS_COAST] * H_sh

                                        if scorer_p == 0:
                                            r1 = sim_shot_approach(ar, cars, r41_sh, act_sh, dt_sh, a0_t1, a1_t1, 0, lead_k, gt_post_v, goal_sign)
                                            r5 = sim_shot_approach(ar, cars, r41_sh, act_sh, dt_sh, a_t5, a1_t1, 0, lead_k, gt_post_v, goal_sign)
                                            rc = sim_shot_approach(ar, cars, r41_sh, act_sh, dt_sh, a_cst, a1_t1, 0, lead_k, gt_post_v, goal_sign)
                                        else:
                                            r1 = sim_shot_approach(ar, cars, r41_sh, act_sh, dt_sh, a0_t1, a1_t1, 1, lead_k, gt_post_v, goal_sign)
                                            r5 = sim_shot_approach(ar, cars, r41_sh, act_sh, dt_sh, a0_t1, a_t5, 1, lead_k, gt_post_v, goal_sign)
                                            rc = sim_shot_approach(ar, cars, r41_sh, act_sh, dt_sh, a0_t1, a_cst, 1, lead_k, gt_post_v, goal_sign)

                                        bucket["idm_top1"].append(r1)
                                        bucket["idm_top5_sample"].append(r5)
                                        bucket["coast"].append(rc)

                                t_g += 60
                            else:
                                t_g += 1

                print(
                    f"  {split}/{stem}: kickoffs_solo={len(ko_solo['idm_top1'])} "
                    f"kickoffs_1v1={len(ko_1v1['idm_top1'])} "
                    f"goals_0.5s={len(shot_05s['idm_top1'])} goals_1.0s={len(shot_10s['idm_top1'])} "
                    f"in {time.perf_counter()-t0_sh:.1f}s",
                    flush=True,
                )
            finally:
                src_zst.unlink(missing_ok=True)
                src_json.unlink(missing_ok=True)
                idm_zst.unlink(missing_ok=True)

    return {
        "split": split,
        "shards": shard_stems,
        "kickoff_solo": {k: _agg_kickoffs(v) for k, v in ko_solo.items()},
        "kickoff_1v1": {k: _agg_kickoffs(v) for k, v in ko_1v1.items()},
        "goal_shot_0_5s": {k: _agg_shots(v) for k, v in shot_05s.items()},
        "goal_shot_1_0s": {k: _agg_shots(v) for k, v in shot_10s.items()},
    }


def print_report(rep: dict) -> None:
    print("\n" + "=" * 84)
    print("BLINDFOLDED OPEN-LOOP KICKOFF & GOAL-SCORING REPLAY TEST (UPLOADED IDM LABELS)")
    print("=" * 84)
    for sp, d in rep["splits"].items():
        print(f"\n>>> {sp.upper()} ({d['shards']})")
        print("  [Test A1: Solo Kickoff — 3,000-4,600 uu Open-Loop Drive to Stationary Ball]")
        for arm, m in d["kickoff_solo"].items():
            if m["n"] == 0:
                continue
            print(
                f"    {arm:<16s} (N={m['n']:3d}): Ball Hit={m['ball_hit_rate']*100:5.1f}% | "
                f"MinDist med={m['min_dist_med_uu']:5.1f}uu (p75={m['min_dist_p75_uu']:5.1f}) | "
                f"Lat@y=0 med={str(m['lat_y0_med_uu']):>5s}uu | HitSpd={str(m['hit_ball_spd_med_uus']):>6s} uu/s"
            )
        print("  [Test A2: 1v1 Simultaneous Kickoff — Both Cars Replaying Uploaded IDM Labels]")
        for arm, m in d["kickoff_1v1"].items():
            if m["n"] == 0:
                continue
            print(
                f"    {arm:<16s} (N={m['n']:3d}): Ball Hit={m['ball_hit_rate']*100:5.1f}% | "
                f"MinDist med={m['min_dist_med_uu']:5.1f}uu | HitSpd={str(m['hit_ball_spd_med_uus']):>6s} uu/s"
            )
        for lbl_s, key in (("Test B1: Real Goal Shot from 0.53s (8 steps) Before Touch", "goal_shot_0_5s"),
                           ("Test B2: Real Goal Shot from 1.00s (15 steps) Before Touch", "goal_shot_1_0s")):
            print(f"  [{lbl_s}]")
            for arm, m in d[key].items():
                if m["n"] == 0:
                    continue
                print(
                    f"    {arm:<16s} (N={m['n']:3d}): Ball Hit={m['ball_hit_rate']*100:5.1f}% | "
                    f"SCORED GOAL={m['goal_scored_rate']*100:5.1f}% | "
                    f"MinDist med={m['min_dist_med_uu']:5.1f}uu | "
                    f"ShotAngle med={str(m['shot_angle_med_deg']):>5s}deg (<=15deg: "
                    f"{(m['shot_within_15deg_rate']*100 if m['shot_within_15deg_rate'] is not None else 0):4.1f}%)"
                )
    print("=" * 84)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--splits", nargs="+", default=["gc", "champ3"])
    ap.add_argument("--idm-root", type=str, default="v2-15hz-idm")
    ap.add_argument("--gc-shards", nargs="+", default=["shard_00000", "shard_00541"])
    ap.add_argument("--champ3-shards", nargs="+", default=["shard_00000", "shard_00227"])
    ap.add_argument("--max-kickoffs", type=int, default=120)
    ap.add_argument("--max-goals", type=int, default=120)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=ROOT / "diagnostics" / "results" / "b2_kickoff_goal_test.json")
    args = ap.parse_args()

    t0 = time.perf_counter()
    eng = RocketSimEngine(rlbot_delay=False)
    reset(eng)
    ar = eng._arena.clone()
    eng.close()
    cars = sorted(ar.get_cars(), key=lambda c: 0 if c.team == rs.Team.BLUE else 1)

    b2 = B2Client()
    shard_map = {"gc": args.gc_shards, "champ3": args.champ3_shards}
    splits_out = {}
    for idx, sp in enumerate(args.splits):
        splits_out[sp] = run_split_tests(
            b2, ar, cars, sp, shard_map.get(sp, ["shard_00000"]),
            max_kickoffs=args.max_kickoffs, max_goals=args.max_goals, seed=args.seed + idx * 100,
            idm_root=args.idm_root,
        )

    rep = {"elapsed_seconds": round(time.perf_counter() - t0, 1), "splits": splits_out}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print_report(rep)
    print(f"\nSaved kickoff & goal test report to {args.out}")


if __name__ == "__main__":
    main()
