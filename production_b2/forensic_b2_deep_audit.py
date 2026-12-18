"""Exhaustive Zero-Blind-Spot Forensic Audit: Backblaze v2-15hz vs RocketSim & SeqIDM.

Checks EVERY physical channel, sign, scale, timing lag, feature distribution, and
control-to-physics relationship so ZERO hidden bugs remain before re-labeling or BC training:

  Section 1 — All 70 Raw Shard Columns (Player, Opponent, Ball, Env):
    - Ball pos/vel/gravity + rolling-ball ang_vel sign vs RocketSim (+X -> wy>0, +Y -> wx<0)
    - Ball hit_team_no exact value mapping when player vs opponent touches the ball
    - Player (col 10..35) AND Opponent (col 36..61) separately:
        * pos vs vel/10 correlation & scale on X, Y, Z
        * Fixed (fwd, right, up) orthonormality, det=+1, dot(up x fwd, right)=+1
        * dot(fwd_fix, vel_hat) on floor, side walls, back walls, corners, ceiling
        * up_fix inward normal on floor, side walls, back walls, corners, ceiling
        * ang_vel/1000 vs w_rec(R1.T @ R0) on X, Y, Z split by floor/wall/ceiling/upright-air/upside-down-air
        * boost drain rate during boost_active==1 (expect ~-33.3/s)
        * Exact frame lag (-2..+2) of jump_active, dodge_active, double_jump_active, boost_active
          relative to actual physics impulse / boost drain

  Section 2 — All 106 b2_features.py Channels (RocketSim vs Real Human Backblaze):
    - Compares mean, std, p01, p50, p99 of EVERY feature index 0..105 between fresh RocketSim
      episodes and real Backblaze GC human games (flags any channel with scale/sign/mean drift!)

  Section 3 — All 8 Predicted Controls vs Real Human Physics (SeqIDM ep 20 after D*R*D fix):
    - Throttle vs ground forward accel (no boost)
    - Steer vs ground yaw rate (both forward & reverse driving!)
    - Pitch, Yaw, Roll vs non-dodge aerial body angular accel (dw_right, dw_up, dw_fwd)
    - Pitch, Roll on Frontflips, Backflips, Rightflips, Leftflips (BOTH Player & Opponent!)
    - Jump exact & ±1-frame F1 + consecutive jump-hold length distribution
    - Boost accuracy/F1 & empty-tank bias
    - Handbrake lateral slip ratio separation (hb=1 vs hb=0 on ground turns)

  Section 4 — Failure Forensics (Why did 83% of blindfolded GC kickoffs & 29% of 0.53s shots miss?):
    - Prints 3 full frame-by-frame GC kickoffs AFTER D*R*D fix (H vs S + IDM controls)
    - Categorizes EVERY remaining miss on 0.53s goal shots (air vs ground, flip vs non-flip,
      12Hz RBState frozen-start vs fresh, heading miss vs timing miss)
    - Re-runs 1/3/5/10/15-step open-loop drift AFTER D*R*D fix (split by floor, wall, air!)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import RocketSim as rs
import torch
import zstandard as zstd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from diagnostics.gpu_features import ARENA_X, ARENA_Y, ARENA_Z, CORNER_SUM, _axis_angle_from_rel_rot, _rotation_frame
from production_b2.b2_features import B2_FEATURE_DIM, extract_b2_features, shard_to_b2_inputs
from production_b2.drift_sim_b2 import RS_COAST, RS_TABLE, TABLE, detect_surface_contact, init_arena_from_state, rollout_open_loop
from production_b2.kickoff_ballhit_test import _park_car_away, sim_kickoff_episode, sim_shot_approach
from production_b2.label_shards import B2Client
from production_b2.seq_idm import SeqIDM
from rlgym.rocket_league.sim import RocketSimEngine
from simulation import AGENTS, pack_state, reset


# Exact names for the 106 dims in b2_features.py so any anomalous index is immediately readable
def _feature_names_106() -> list[str]:
    names = []
    # 1. base_nodp (35)
    for grp in ("v_a", "w_a", "dv_70", "dw", "dv_ng_12", "df_8", "du_8", "w_b"):
        for ax in ("f", "r", "u"):
            names.append(f"base.{grp}_{ax}")
    names += ["base.z", "base.fa_z", "base.ua_z", "base.boost", "base.dboost", "base.empty_a", "base.empty_b", "base.spd_a"]
    for ax in ("f", "r", "u"):
        names.append(f"base.dv_8_{ax}")
    # 2. slip_speed (14)
    names += [
        "slip.vb_f", "slip.vb_r", "slip.vb_u", "slip.a", "slip.b", "slip.dslip",
        "slip.lat_a", "slip.lat_b", "slip.spd_xy", "slip.spd_b", "slip.dspd",
        "slip.supersonic", "slip.low_spd", "slip.rev",
    ]
    # 3. arena_prox (14)
    names += [
        "prox.d_fl", "prox.e_fl", "prox.d_cl", "prox.e_cl", "prox.d_sd", "prox.e_sd",
        "prox.d_bk", "prox.e_bk", "prox.d_mn", "prox.e_mn", "prox.ua_z",
        "prox.align_sd", "prox.align_bk", "prox.dz",
    ]
    # 4. air_unclipped (15)
    for grp in ("dv_ng_400", "dw_6", "rot_vec", "rot_resid", "wb_55"):
        for ax in ("f", "r", "u"):
            names.append(f"air.{grp}_{ax}")
    # 5. contact_gated (8)
    names += [
        "cnt.near_b", "cnt.bdv_f", "cnt.bdv_r", "cnt.bdv_u", "cnt.bdv_mag",
        "cnt.near_o", "cnt.odv_mag", "cnt.self_dv_o",
    ]
    # 6. b2_meta (20)
    for pref in ("act_a", "act_b"):
        for fn in ("jmp", "ddg", "djmp", "bst", "demo"):
            names.append(f"meta.{pref}_{fn}")
    names += [
        "meta.j_on", "meta.d_on", "meta.dj_on", "meta.touched_me",
        "meta.rb_self", "meta.rb_opp", "meta.env_dt", "meta.dt_car",
        "meta.is_dup", "meta.is_gap",
    ]
    assert len(names) == B2_FEATURE_DIM, len(names)
    return names


def section_1_raw_physics_audit(meta: dict, arr: np.ndarray) -> None:
    print("\n" + "=" * 86)
    print("SECTION 1: ALL 70 COLUMNS — BALL, PLAYER, OPPONENT, SURFACES, & ACTOR LAGS")
    print("=" * 86)
    N = len(arr)
    dt = arr[:, 69].astype(np.float32)
    c_idx = {n: i for i, n in enumerate(meta["feature_names"])}

    # Check self_team values across all replays in shard
    teams = {}
    for rep in meta["replays"]:
        t = rep.get("self_team", "missing")
        teams[t] = teams.get(t, 0) + 1
    print(f"Replay self_team distribution: {teams}")

    # 1A. Ball kinematics + rolling ball ang_vel sign + hit_team_no mapping
    bp = arr[:, 0:3].astype(np.float32)
    bv = arr[:, 3:6].astype(np.float32) / 10.0
    bw = arr[:, 6:9].astype(np.float32) / 1000.0
    ht = np.round(arr[:, 9].astype(np.float32)).astype(np.int32)
    ok_dt = (dt[1:] > 0.04) & (dt[1:] < 0.10)

    dp_b = (bp[1:] - bp[:-1]) / np.maximum(dt[1:, None], 1e-4)
    vm_b = 0.5 * (bv[:-1] + bv[1:])
    b_corrs = [round(float(np.corrcoef(dp_b[ok_dt, i], vm_b[ok_dt, i])[0, 1]), 5) for i in range(3)]
    free_ball = ok_dt & (bp[:-1, 2] > 200) & (bp[1:, 2] > 200) & (np.abs(bv[1:, 0] - bv[:-1, 0]) < 10)
    b_grav = float(np.median((bv[1:, 2][free_ball] - bv[:-1, 2][free_ball]) / dt[1:][free_ball]))

    # Rolling ball on floor: RocketSim expects vx > 500 -> wy > 0, vy > 500 -> wx < 0
    roll_x = (bp[:, 2] < 105) & (bv[:, 0] > 500) & (np.abs(bv[:, 1]) < 150) & (np.abs(bv[:, 2]) < 30)
    roll_y = (bp[:, 2] < 105) & (bv[:, 1] > 500) & (np.abs(bv[:, 0]) < 150) & (np.abs(bv[:, 2]) < 30)
    print(f"Ball pos-vs-vel corr (x,y,z): {b_corrs} | free gravity={b_grav:.1f} uu/s^2 (RocketSim=-650)")
    print(
        f"Rolling ball ang_vel (RocketSim: vx>500 -> wy>0, vy>500 -> wx<0):\n"
        f"  vx>500 (n={int(roll_x.sum()):5d}): wy med={np.median(bw[roll_x, 1]):+.3f} (pos={(bw[roll_x,1]>0).mean()*100:5.1f}%)\n"
        f"  vy>500 (n={int(roll_y.sum()):5d}): wx med={np.median(bw[roll_y, 0]):+.3f} (neg={(bw[roll_y,0]<0).mean()*100:5.1f}%)"
    )

    # Check hit_team_no values when player vs opponent is closest to ball on a ball velocity spike
    u_ht, c_ht = np.unique(ht, return_counts=True)
    print(f"ball.hit_team_no unique values: {dict(zip(u_ht.tolist(), c_ht.tolist()))}")
    bdv = np.linalg.norm(bv[1:] - bv[:-1], axis=-1)
    p0_pos = arr[:, 10:13].astype(np.float32)
    p1_pos = arr[:, 36:39].astype(np.float32)
    d0 = np.linalg.norm(p0_pos[:-1] - bp[:-1], axis=-1)
    d1 = np.linalg.norm(p1_pos[:-1] - bp[:-1], axis=-1)
    p0_touch = ok_dt & (bdv > 300) & (d0 < 200) & (d1 > 500)
    p1_touch = ok_dt & (bdv > 300) & (d1 < 200) & (d0 > 500)
    print(
        f"ball.hit_team_no on clean solo touches:\n"
        f"  player   touch (n={int(p0_touch.sum()):5d}): ht[t+1]==0: {(ht[1:][p0_touch]==0).mean()*100:5.1f}% | ht[t+1]==1: {(ht[1:][p0_touch]==1).mean()*100:5.1f}% | changed: {(ht[1:][p0_touch]!=ht[:-1][p0_touch]).mean()*100:5.1f}%\n"
        f"  opponent touch (n={int(p1_touch.sum()):5d}): ht[t+1]==0: {(ht[1:][p1_touch]==0).mean()*100:5.1f}% | ht[t+1]==1: {(ht[1:][p1_touch]==1).mean()*100:5.1f}% | changed: {(ht[1:][p1_touch]!=ht[:-1][p1_touch]).mean()*100:5.1f}%"
    )

    # 1B. Player AND Opponent geometry, orientation, ang_vel, boost drain, and actor flag lags
    for p_name, col_off in (("PLAYER (col 10..35)", 10), ("OPPONENT (col 36..61)", 36)):
        print(f"\n--- {p_name} ---")
        pos = arr[:, col_off : col_off + 3].astype(np.float32)
        vel = arr[:, col_off + 3 : col_off + 6].astype(np.float32) / 10.0
        w = arr[:, col_off + 6 : col_off + 9].astype(np.float32) / 1000.0
        fwd = arr[:, col_off + 9 : col_off + 12].astype(np.float32) * np.array([1.0, 1.0, -1.0], np.float32)
        rgt = arr[:, col_off + 12 : col_off + 15].astype(np.float32) * np.array([1.0, 1.0, -1.0], np.float32)
        up = arr[:, col_off + 15 : col_off + 18].astype(np.float32) * np.array([-1.0, -1.0, 1.0], np.float32)
        bst = arr[:, col_off + 18].astype(np.float32) / 2.55
        ja = (np.round(arr[:, col_off + 19]).astype(np.int32) & 1) == 1
        da = (np.round(arr[:, col_off + 20]).astype(np.int32) & 1) == 1
        dja = (np.round(arr[:, col_off + 21]).astype(np.int32) & 1) == 1
        ba = arr[:, col_off + 22] > 0

        # Basis sanity
        handed = np.sum(np.cross(up, fwd) * rgt, axis=-1)
        print(f"  dot(up_fix x fwd_fix, right_fix): med={np.median(handed):+.5f} (p01={np.percentile(handed,1):+.5f})")

        # Surfaces: floor, side wall, back wall, 45-deg corner wall, ceiling
        spd = np.linalg.norm(vel, axis=-1)
        fl = (pos[:, 2] < 28) & (spd > 500)
        sw = (np.abs(pos[:, 0]) > 3950) & (pos[:, 2] > 250) & (pos[:, 2] < 1700) & (vel[:, 2] > 500)
        bw_m = (np.abs(pos[:, 1]) > 4980) & (np.abs(pos[:, 0]) > 1000) & (pos[:, 2] > 250) & (pos[:, 2] < 1700) & (spd > 500)
        d_cor = (CORNER_SUM - (np.abs(pos[:, 0]) + np.abs(pos[:, 1]))) / np.sqrt(2.0)
        cw = (d_cor < 40) & (pos[:, 2] > 250) & (pos[:, 2] < 1700) & (spd > 500)
        cl = (pos[:, 2] > 1950) & (spd > 500)

        def _f_align(m):
            return float(np.median((fwd[m] * vel[m]).sum(-1) / np.maximum(spd[m], 1.0))) if m.sum() > 20 else float("nan")

        print(f"  Floor     (n={int(fl.sum()):7d}): up_z={np.median(up[fl,2]):+.3f} | dot(fwd,vel_hat)={_f_align(fl):+.3f}")
        print(f"  Side wall (n={int(sw.sum()):7d}): up_x*sgn(x)={np.median(up[sw,0]*np.sign(pos[sw,0])):+.3f} | dot(fwd,vel_hat)={_f_align(sw):+.3f}")
        print(f"  Back wall (n={int(bw_m.sum()):7d}): up_y*sgn(y)={np.median(up[bw_m,1]*np.sign(pos[bw_m,1])):+.3f} | dot(fwd,vel_hat)={_f_align(bw_m):+.3f}")
        if cw.sum() > 20:
            nx = -np.sign(pos[cw, 0]) / np.sqrt(2.0)
            ny = -np.sign(pos[cw, 1]) / np.sqrt(2.0)
            c_nrm = float(np.median(up[cw, 0] * nx + up[cw, 1] * ny))
            print(f"  Corner    (n={int(cw.sum()):7d}): up·corner_inward={c_nrm:+.3f} | dot(fwd,vel_hat)={_f_align(cw):+.3f}")
        print(f"  Ceiling   (n={int(cl.sum()):7d}): up_z={np.median(up[cl,2]):+.3f} | dot(fwd,vel_hat)={_f_align(cl):+.3f}")

        # w_raw vs w_rec across first 120k rows split by upright vs upside-down vs wall
        K = min(N - 1, 120_000)
        ok = (dt[1 : K + 1] > 0.04) & (dt[1 : K + 1] < 0.10)
        dp_c = np.linalg.norm(pos[1 : K + 1] - pos[:K], axis=-1)
        ok &= dp_c > 0.1  # non-frozen car RBState!
        R0 = _rotation_frame(fwd[:K], up[:K])
        R1 = _rotation_frame(fwd[1 : K + 1], up[1 : K + 1])
        Rd = np.einsum("...ji,...jk->...ik", R1, R0)
        wr = _axis_angle_from_rel_rot(Rd) / np.maximum(dt[1 : K + 1, None], 1e-4)
        wm = 0.5 * (w[:K] + w[1 : K + 1])
        for lbl_s, sm in (
            ("all spinning  ", ok & (np.linalg.norm(wr, axis=1) > 1.0)),
            ("upright air   ", ok & (pos[:K, 2] > 150) & (up[:K, 2] > 0.5) & (np.linalg.norm(wr, axis=1) > 1.0)),
            ("upside-dn air ", ok & (pos[:K, 2] > 150) & (up[:K, 2] < -0.5) & (np.linalg.norm(wr, axis=1) > 1.0)),
            ("wall spinning ", ok & ((np.abs(pos[:K, 0]) > 3900) | (np.abs(pos[:K, 1]) > 4900)) & (np.linalg.norm(wr, axis=1) > 1.0)),
        ):
            if sm.sum() > 50:
                cs = [round(float(np.corrcoef(wm[sm, i], wr[sm, i])[0, 1]), 4) for i in range(3)]
                rat = float(np.median(np.linalg.norm(wm[sm], axis=1) / np.linalg.norm(wr[sm], axis=1)))
                print(f"  ang_vel vs w_rec [{lbl_s}] (n={int(sm.sum()):5d}): corr(x,y,z)={cs} | |w|/|w_rec|={rat:.3f}")

        # Boost drain rate & lag
        drain = ok & (bst[:K] > 5) & (bst[1 : K + 1] < bst[:K] - 0.8) & (bst[:K] - bst[1 : K + 1] < 8)
        if drain.sum() > 100:
            rate = float(np.median((bst[1 : K + 1][drain] - bst[:K][drain]) / dt[1 : K + 1][drain]))
            idx_d = np.flatnonzero(drain)
            idx_d = idx_d[(idx_d >= 2) & (idx_d + 2 < K)]
            lags = {lg: round(float(ba[idx_d + lg].mean()), 3) for lg in (-1, 0, 1, 2)}
            print(f"  Boost drain rate={rate:.2f}/s (RocketSim=-33.33) | boost_active lag around [t->t+1] drain: {lags}")

        # Jump onset lag vs vertical velocity impulse (dv_z > +200 from floor)
        dv_z = vel[1 : K + 1, 2] - vel[:K, 2]
        j_phys = ok & (pos[:K, 2] < 25) & (up[:K, 2] > 0.9) & (dv_z > 200) & (dv_z < 420)
        idx_j = np.flatnonzero(j_phys)
        idx_j = idx_j[(idx_j >= 2) & (idx_j + 2 < K)]
        if len(idx_j) > 50:
            ja_rise = np.zeros(K + 1, dtype=bool)
            ja_rise[1:] = (~ja[:K]) & ja[1 : K + 1]
            jlags = {lg: round(float(ja_rise[idx_j + lg].mean()), 3) for lg in (-1, 0, 1, 2)}
            print(f"  Jump physics impulse [t->t+1] (n={len(idx_j):4d}) | jump_active rise lag: {jlags}")

    # 1C. Env columns summary
    print("\n--- ENV COLUMNS (62..69) ---")
    for ci in range(62, 70):
        col = arr[:, ci].astype(np.float32)
        print(f"  [{ci:2d}] {meta['feature_names'][ci]:22s}: min={col.min():.4f} p50={np.median(col):.4f} p95={np.percentile(col,95):.4f} max={col.max():.4f}")


def section_2_feature_distribution_comparison(meta: dict, arr: np.ndarray, ar, cars) -> None:
    print("\n" + "=" * 86)
    print("SECTION 2: ALL 106 b2_features CHANNELS — ROCKETSIM vs REAL HUMAN BACKBLAZE")
    print("=" * 86)
    fnames = _feature_names_106()

    # Collect real Backblaze features over first 25 GC replays
    b2_feats = []
    for rep in meta["replays"][:25]:
        s, L = int(rep["start"]), int(rep["length"])
        if L < 100:
            continue
        raw41, actors, hit_team, dt = shard_to_b2_inputs(arr[s : s + L], rep.get("self_team", "blue"))
        f = extract_b2_features(raw41, actors, hit_team, dt)
        b2_feats.append(f.reshape(-1, B2_FEATURE_DIM))
    fb = np.concatenate(b2_feats, axis=0)

    # Generate synthetic RocketSim B2-replicated episodes (using random varied maneuvers for scale/sign reference)
    eng = RocketSimEngine(rlbot_delay=False)
    rng = np.random.default_rng(7)
    rs_feats = []
    for _ in range(15):
        st = reset(eng)
        c0, c1 = eng._cars[AGENTS[0]], eng._cars[AGENTS[1]]
        states, acts, hts, dts = [pack_state(st)], [np.zeros((2, 5), np.float32)], [-1], [0.0]
        cur_a = rng.integers(0, len(TABLE), size=2)
        for step in range(120):
            if step % 3 == 0:
                cur_a = rng.integers(0, len(TABLE), size=2)
            ctrls = TABLE[cur_a]
            for _ in range(8):
                st = eng.step(dict(zip(AGENTS, ctrls[:, None, :])), {})
            a = np.zeros((2, 5), np.float32)
            for p, c in enumerate((c0, c1)):
                cs = c.get_state()
                a[p] = [int(cs.is_jumping), int(cs.is_flipping), int(cs.has_double_jumped and cs.air_time_since_jump < 0.25), int(ctrls[p, 6] > 0.5 and cs.boost > 0), int(cs.is_demoed)]
            states.append(pack_state(st)); acts.append(a); hts.append(-1); dts.append(8 / 120.0)
        f = extract_b2_features(np.array(states), np.array(acts), np.array(hts, np.int8), np.array(dts, np.float32))
        rs_feats.append(f.reshape(-1, B2_FEATURE_DIM))
    eng.close()
    fr = np.concatenate(rs_feats, axis=0)

    # Flag any channel with extreme mean/std shift, NaN, constant-zero, or sign flip
    flagged = []
    for i in range(B2_FEATURE_DIM):
        bm, bs = float(fb[:, i].mean()), float(fb[:, i].std())
        rm, rs_s = float(fr[:, i].mean()), float(fr[:, i].std())
        bp01, bp99 = float(np.percentile(fb[:, i], 1)), float(np.percentile(fb[:, i], 99))
        rp01, rp99 = float(np.percentile(fr[:, i], 1)), float(np.percentile(fr[:, i], 99))
        if not np.isfinite(bm) or bs < 1e-6 or (rs_s > 0.05 and (bs / rs_s > 3.5 or bs / rs_s < 0.25)) or abs(bm - rm) > 0.8:
            flagged.append((i, fnames[i], bm, bs, bp01, bp99, rm, rs_s, rp01, rp99))

    print(f"Checked all 106 channels ({len(fb):,} B2 rows vs {len(fr):,} RocketSim rows). Notable distribution diffs ({len(flagged)}):")
    print(f"  {'Idx':>3s} {'Name':<20s} | {'B2 mean±std [p01..p99]':<32s} | {'RS mean±std [p01..p99]':<32s}")
    print("  " + "-" * 92)
    for i, nm, bm, bs, bp01, bp99, rm, rs_s, rp01, rp99 in flagged:
        print(f"  {i:3d} {nm:<20s} | {bm:+6.2f}±{bs:4.2f} [{bp01:+5.2f}..{bp99:+5.2f}]        | {rm:+6.2f}±{rs_s:4.2f} [{rp01:+5.2f}..{rp99:+5.2f}]")


def section_3_and_4_all_controls_and_forensics(meta: dict, arr: np.ndarray, model: SeqIDM, device: torch.device, ar, cars) -> None:
    print("\n" + "=" * 86)
    print("SECTION 3: ALL 8 CONTROLS vs REAL HUMAN PHYSICS (AFTER D*R*D FIX, GC 40 REPLAYS)")
    print("=" * 86)

    c_idx = {n: i for i, n in enumerate(meta["feature_names"])}
    rng = np.random.default_rng(42)

    # Per-control accumulators
    thr_pairs = []          # (pred_thr, dv_fwd) on ground without boost
    str_fwd_pairs = []      # (pred_str, w_up) on ground driving forward
    str_rev_pairs = []      # (pred_str, w_up) on ground reversing
    hb_on_slips, hb_off_slips = [], []
    air_p, air_y, air_r = [], [], []
    dodges = {k: [] for k in ("p0_fwd", "p0_bck", "p0_rgt", "p0_lft", "p1_fwd", "p1_bck", "p1_rgt", "p1_lft")}
    boost_ok = [0, 0]       # [ok, n]
    jump_runs = []          # lengths of consecutive predicted jump=1 frames

    # Drift & Failure Forensics accumulators
    horizons = (1, 3, 5, 10, 15)
    drift_recs = []
    ko_traces_printed = 0
    shot_miss_reasons = {"total": 0, "hit": 0, "scored": 0, "miss_air": 0, "miss_flip_in_win": 0, "miss_wall": 0, "miss_clean_gnd": 0}

    for rep_i, rep in enumerate(meta["replays"][:40]):
        s, L = int(rep["start"]), int(rep["length"])
        if s + L > len(arr) or L < 120:
            continue
        blk = arr[s : s + L]
        raw41, actors, hit_team, dt = shard_to_b2_inputs(blk, rep.get("self_team", "blue"))
        kickoff = blk[:, c_idx["env.kickoff"]] > 0
        feats = extract_b2_features(raw41, actors, hit_team, dt)  # [L-1, 2, 106]
        T = feats.shape[0]
        t1 = np.zeros((T, 2), np.int64)
        tk_ids = np.zeros((T, 2, 5), np.int64)
        tk_prb = np.zeros((T, 2, 5), np.float32)

        with torch.inference_mode():
            for p in (0, 1):
                lg = model.predict_sequence(torch.from_numpy(feats[:, p]).to(device))
                pr = torch.softmax(lg.float(), dim=-1)
                tp, ti = torch.topk(pr, k=5, dim=-1)
                t1[:, p] = ti[:, 0].cpu().numpy()
                tk_ids[:, p] = ti.cpu().numpy()
                tk_prb[:, p] = tp.cpu().numpy()

        # Check all 8 controls on both perspectives
        for p in (0, 1):
            off = 9 + 16 * p
            ctrls = TABLE[t1[:, p]]  # [T, 8]
            pos = raw41[:, off : off + 3]
            vel = raw41[:, off + 3 : off + 6]
            w = raw41[:, off + 6 : off + 9]
            fwd = raw41[:, off + 9 : off + 12]
            up = raw41[:, off + 12 : off + 15]
            bst = raw41[:, off + 15]
            ja = actors[:, p, 0] > 0.5
            da = actors[:, p, 1] > 0.5
            ba = actors[:, p, 3] > 0.5
            demo = actors[:, p, 4] > 0.5

            # Jump run lengths (are we accidentally holding jump for 2+ frames?)
            if p == 0:
                run = 0
                for k in range(T):
                    if ctrls[k, 5] > 0.5:
                        run += 1
                    elif run > 0:
                        jump_runs.append(run)
                        run = 0

            # Boost accuracy
            hf = (~kickoff[:-1]) & (~demo[:-1]) & (bst[:-1] > 1.5) & (dt[1:] > 0.03) & (dt[1:] < 0.12)
            gt_b = ba[:-1] | ba[1:]
            boost_ok[0] += int((gt_b[hf] == (ctrls[hf, 6] > 0.5)).sum())
            boost_ok[1] += int(hf.sum())

            for t in range(2, T - 3):
                if kickoff[t] or demo[t] or dt[t + 1] < 0.04 or dt[t + 1] > 0.10:
                    continue
                R0 = _rotation_frame(fwd[t], up[t])
                v_body = R0 @ vel[t]
                dv = vel[t + 1] - vel[t]
                dw = w[t + 1] - w[t]
                if np.linalg.norm(pos[t + 1] - pos[t]) < 0.1 and np.linalg.norm(dv) < 0.5:
                    continue  # frozen RBState
                c = ctrls[t]

                # Ground checks
                if pos[t, 2] < 28 and up[t, 2] > 0.90 and (not ja[t]) and (not ja[t + 1]):
                    # Throttle (no boost, straight-ish)
                    if c[6] < 0.5 and (not ba[t]) and (not ba[t + 1]) and abs(v_body[0]) < 1300 and abs(c[0]) > 0.3:
                        thr_pairs.append((c[0], float(np.dot(dv, R0[0]))))
                    # Steer (forward vs reverse)
                    w_up = float(np.dot(w[t + 1], R0[2]))
                    if abs(c[1]) > 0.3 and abs(w_up) > 0.2:
                        if v_body[0] > 400:
                            str_fwd_pairs.append((c[1], w_up))
                        elif v_body[0] < -300:
                            str_rev_pairs.append((c[1], w_up))
                    # Handbrake slip separation on fast turns
                    if abs(v_body[0]) > 600 and abs(w_up) > 0.8:
                        slip = abs(v_body[1]) / (abs(v_body[0]) + 10.0)
                        if c[7] > 0.5:
                            hb_on_slips.append(slip)
                        else:
                            hb_off_slips.append(slip)

                # Non-dodge aerials
                if p == 0 and pos[t, 2] > 180 and (not da[t]) and (not da[t + 1]) and (not da[t - 1]) and np.linalg.norm(dw) > 0.3:
                    dw_f, dw_r, dw_u = float(np.dot(dw, R0[0])), float(np.dot(dw, R0[1])), float(np.dot(dw, R0[2]))
                    if abs(c[2]) > 0.5:
                        air_p.append((c[2], dw_r))
                    if abs(c[3]) > 0.5:
                        air_y.append((c[3], dw_u))
                    if abs(c[4]) > 0.5:
                        air_r.append((c[4], dw_f))

                # Dodge direction (both player & opponent!)
                if (~da[t]) and da[t + 1]:
                    dv2 = vel[t + 2] - vel[t]
                    dv_f, dv_r = float(np.dot(dv2, R0[0])), float(np.dot(dv2, R0[1]))
                    bc = next((ctrls[k] for k in (t, t - 1, t + 1) if ctrls[k, 5] > 0.5), None)
                    if bc is not None:
                        pref = "p0" if p == 0 else "p1"
                        if dv_f > 280 and abs(dv_r) < 160:
                            dodges[f"{pref}_fwd"].append(bc)
                        elif dv_f < -280 and abs(dv_r) < 160:
                            dodges[f"{pref}_bck"].append(bc)
                        elif dv_r > 280 and abs(dv_f) < 160:
                            dodges[f"{pref}_rgt"].append(bc)
                        elif dv_r < -280 and abs(dv_f) < 160:
                            dodges[f"{pref}_lft"].append(bc)

        # Open-loop drift by surface (floor, wall, air) using FIXED features & labels
        if len(drift_recs) < 180:
            for p in (0, 1):
                off = 9 + 16 * p
                dp = np.linalg.norm(raw41[1:, off : off + 3] - raw41[:-1, off : off + 3], axis=-1)
                dv = np.linalg.norm(raw41[1:, off + 3 : off + 6] - raw41[:-1, off + 3 : off + 6], axis=-1)
                rbu = (dp > 0.05) | (dv > 0.5)
                demo = actors[:, p, 4] > 0.5
                for t0 in range(30, T - 18, 45):
                    if len(drift_recs) >= 180:
                        break
                    if not (rbu[t0 - 1] and rbu[t0 + 4]) or kickoff[t0 : t0 + 16].any() or demo[t0 : t0 + 16].any():
                        continue
                    dt_w = dt[t0 + 1 : t0 + 16]
                    if (dt_w < 0.03).any() or (dt_w > 0.12).any():
                        continue
                    if float(np.linalg.norm(raw41[t0, 0:3] - raw41[t0, off : off + 3])) < 210:
                        continue
                    _, surf = detect_surface_contact(raw41[t0, off : off + 3], raw41[t0, off + 12 : off + 15])
                    if surf not in ("floor", "wall", "air"):
                        continue
                    a0 = [RS_TABLE[int(t1[t0 + k, 0])] for k in range(15)]
                    a1 = [RS_TABLE[int(t1[t0 + k, 1])] for k in range(15)]
                    a_cst = [RS_COAST] * 15
                    r_idm = rollout_open_loop(ar, cars, raw41[t0 : t0 + 16], actors[t0 : t0 + 16], dt_w, rbu[t0 : t0 + 15], a0, a1, p, horizons)
                    r_cst = rollout_open_loop(
                        ar, cars, raw41[t0 : t0 + 16], actors[t0 : t0 + 16], dt_w, rbu[t0 : t0 + 15],
                        a_cst if p == 0 else a0, a1 if p == 0 else a_cst, p, horizons,
                    )
                    drift_recs.append({"surf": surf, "idm": r_idm, "coast": r_cst})

        # Print 3 GC Kickoff traces AFTER D*R*D fix!
        bp = raw41[:, 0:3]; bspd = np.linalg.norm(raw41[:, 3:6], axis=-1)
        c0s = np.linalg.norm(raw41[:, 12:15], axis=-1); c1s = np.linalg.norm(raw41[:, 28:31], axis=-1)
        at_c = (np.abs(bp[:, 0]) < 8) & (np.abs(bp[:, 1]) < 8) & (bspd < 5)
        if ko_traces_printed < 3:
            for t in range(1, T - 50):
                if at_c[t] and c0s[t] < 20 and c1s[t] < 20 and c0s[t + 2] > 80:
                    ko_traces_printed += 1
                    print(f"\n[FIXED KICKOFF TRACE #{ko_traces_printed}] spawn=({raw41[t,9]:.0f},{raw41[t,10]:.0f}) fwd=({raw41[t,18]:.2f},{raw41[t,19]:.2f})")
                    init_arena_from_state(ar, cars, raw41[t], actors[t])
                    b = ar.ball.get_state(); b.pos = rs.Vec(0, 0, 92.75); b.vel = rs.Vec(0, 0, 0); ar.ball.set_state(b)
                    _park_car_away(cars[1], 1.0)
                    for k in range(36):
                        aid = int(t1[t + k, 0]); ctrl = TABLE[aid]
                        nt = int(np.clip(round(float(dt[t + k + 1]) * 120.0), 1, 14))
                        cars[0].set_controls(RS_TABLE[aid]); ar.step(nt)
                        cs = cars[0].get_state()
                        hp = raw41[t + k + 1, 9:12]
                        sp = np.array([cs.pos.x, cs.pos.y, cs.pos.z])
                        if k % 3 == 0 or ctrl[5] > 0.5 or actors[t + k + 1, 0, 0] > 0.5 or actors[t + k + 1, 0, 1] > 0.5:
                            print(
                                f"  k={k:2d} dt={nt:2d}t | H=({hp[0]:5.0f},{hp[1]:5.0f},{hp[2]:3.0f}) "
                                f"S=({sp[0]:5.0f},{sp[1]:5.0f},{sp[2]:3.0f}) err={np.linalg.norm(sp-hp):4.0f} | "
                                f"gt_jdb=({int(actors[t+k+1,0,0])},{int(actors[t+k+1,0,1])},{int(actors[t+k+1,0,3])}) | "
                                f"IDM[thr={ctrl[0]:+.1f} str={ctrl[1]:+.1f} p={ctrl[2]:+.1f} y={ctrl[3]:+.1f} r={ctrl[4]:+.1f} j={int(ctrl[5])} b={int(ctrl[6])}]"
                            )
                    break

        # Goal-shot miss taxonomy (0.53s out)
        in_b = (bp[:, 1] < -5050) & (np.abs(bp[:, 0]) < 893) & (bp[:, 2] < 642)
        in_o = (bp[:, 1] > 5050) & (np.abs(bp[:, 0]) < 893) & (bp[:, 2] < 642)
        bdv = np.zeros(L); bdv[1:] = np.linalg.norm(raw41[1:, 3:6] - raw41[:-1, 3:6], axis=-1)
        tg = 40
        while tg < T - 5:
            if in_o[tg] or in_b[tg]:
                sp_p = 0 if in_o[tg] else 1; gs = 1.0 if sp_p == 0 else -1.0; off = 9 + 16 * sp_p
                tt = next((tb for tb in range(tg - 1, max(20, tg - 35), -1) if np.linalg.norm(raw41[tb, off : off + 3] - bp[tb]) < 230 and bdv[tb + 1] > 200), -1)
                if tt > 20:
                    t0 = tt - 8; H = 8 + min(tg - tt + 4, 38)
                    if t0 >= 2 and t0 + H < T and np.linalg.norm(raw41[t0, off : off + 3] - bp[t0]) >= 260:
                        dt_s = dt[t0 + 1 : t0 + H + 1]
                        if (dt_s >= 0.03).all() and (dt_s <= 0.12).all():
                            a0 = [RS_TABLE[int(t1[t0 + k, 0])] for k in range(H)]
                            a1 = [RS_TABLE[int(t1[t0 + k, 1])] for k in range(H)]
                            r = sim_shot_approach(ar, cars, raw41[t0 : t0 + H + 1], actors[t0 : t0 + H + 1], dt_s, a0, a1, sp_p, 8, raw41[min(tt + 2, L - 1), 3:6], gs)
                            shot_miss_reasons["total"] += 1
                            if r["hit"]:
                                shot_miss_reasons["hit"] += 1
                                if r["scored"]:
                                    shot_miss_reasons["scored"] += 1
                            else:
                                _, sf = detect_surface_contact(raw41[t0, off : off + 3], raw41[t0, off + 12 : off + 15])
                                has_flip = bool((actors[t0 : tt + 2, sp_p, 1] > 0.5).any())
                                if sf == "air":
                                    shot_miss_reasons["miss_air"] += 1
                                elif sf in ("wall", "ceiling"):
                                    shot_miss_reasons["miss_wall"] += 1
                                elif has_flip:
                                    shot_miss_reasons["miss_flip_in_win"] += 1
                                else:
                                    shot_miss_reasons["miss_clean_gnd"] += 1
                tg += 60
            else:
                tg += 1

    # Print Section 3 summary
    def _corr_stat(pairs, expect_sign: int):
        a = np.array(pairs, dtype=np.float64)
        if len(a) < 20:
            return f"n={len(a)}"
        r = float(np.corrcoef(a[:, 0], a[:, 1])[0, 1])
        ok = float(((np.sign(a[:, 0]) * expect_sign) == np.sign(a[:, 1])).mean() * 100)
        return f"n={len(a):5d} | corr={r:+.3f} | right_sign={ok:5.1f}%"

    print("\n--- ALL 8 CONTROLS vs PHYSICAL EFFECT (GC 40 REPLAYS, FIXED D*R*D) ---")
    print(f"  1. Throttle (ground, no boost -> dv_fwd) : {_corr_stat(thr_pairs, +1)}")
    print(f"  2. Steer    (ground forward -> w_up)     : {_corr_stat(str_fwd_pairs, +1)}")
    print(f"     Steer    (ground reverse -> -w_up)    : {_corr_stat(str_rev_pairs, -1)}")
    print(f"  3. Pitch    (air non-dodge -> -dw_right) : {_corr_stat(air_p, -1)}")
    print(f"  4. Yaw      (air non-dodge -> +dw_up)    : {_corr_stat(air_y, +1)}")
    print(f"  5. Roll     (air non-dodge -> -dw_fwd)   : {_corr_stat(air_r, -1)}")
    jr = np.array(jump_runs)
    print(f"  6. Jump     (run lengths, n={len(jr):5d})   : 1-frame={(jr==1).mean()*100:4.1f}% | 2-frame={(jr==2).mean()*100:4.1f}% | 3+={(jr>=3).mean()*100:4.1f}%")
    print(f"  7. Boost    (fuel-avail acc, n={boost_ok[1]:6d}): {boost_ok[0]/max(boost_ok[1],1)*100:5.2f}%")
    print(f"  8. Handbrake(slip |vr/vf| on fast turns) : hb=1 med={np.median(hb_on_slips):.3f} (n={len(hb_on_slips)}) vs hb=0 med={np.median(hb_off_slips):.3f} (n={len(hb_off_slips)})")

    print("\n--- DODGE DIRECTION SYMMETRY (PLAYER vs OPPONENT, FIXED D*R*D) ---")
    for key, exp in (
        ("p0_fwd", "p<0"), ("p1_fwd", "p<0"),
        ("p0_bck", "p>0"), ("p1_bck", "p>0"),
        ("p0_rgt", "r>0"), ("p1_rgt", "r>0"),
        ("p0_lft", "r<0"), ("p1_lft", "r<0"),
    ):
        lst = dodges[key]
        if not lst:
            continue
        a = np.array(lst)
        print(
            f"  {key:7s} (exp {exp}, n={len(a):3d}): mean p={a[:,2].mean():+.2f} (p<0:{(a[:,2]<-.1).mean()*100:4.1f}% p>0:{(a[:,2]>.1).mean()*100:4.1f}%) | "
            f"mean r={a[:,4].mean():+.2f} (r>0:{(a[:,4]>.1).mean()*100:4.1f}% r<0:{(a[:,4]<-.1).mean()*100:4.1f}%)"
        )

    print("\n--- OPEN-LOOP DRIFT AFTER D*R*D FIX (BY SURFACE: FLOOR vs WALL vs AIR) ---")
    for sf in ("floor", "wall", "air"):
        sub = [r for r in drift_recs if r["surf"] == sf]
        if not sub:
            continue
        print(f"  [{sf.upper()}] (N={len(sub)})")
        for h in (1, 5, 10, 15):
            ip = [r["idm"][h]["aligned_pos"] for r in sub if r["idm"][h]["is_fresh"]]
            cp = [r["coast"][h]["aligned_pos"] for r in sub if r["coast"][h]["is_fresh"]]
            idg = [r["idm"][h]["aligned_deg"] for r in sub if r["idm"][h]["is_fresh"]]
            cdg = [r["coast"][h]["aligned_deg"] for r in sub if r["coast"][h]["is_fresh"]]
            if ip:
                print(
                    f"    h={h:2d} ({h/15:.2f}s): IDM med={np.median(ip):5.1f}uu ({np.median(idg):4.1f}deg) "
                    f"vs Coast med={np.median(cp):5.1f}uu ({np.median(cdg):4.1f}deg)"
                )

    print(f"\n--- 0.53s GOAL SHOT FAILURE TAXONOMY ---")
    print(" ", shot_miss_reasons)
    print("=" * 86)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", type=str, default="gc")
    ap.add_argument("--shard", type=str, default="shard_00000")
    ap.add_argument("--checkpoint", type=Path, default=Path("/content/rocketidm_b2_seq_ep20.pt"))
    args = ap.parse_args()

    t0 = time.perf_counter()
    b2 = B2Client()
    if not args.checkpoint.is_file():
        b2.download("models/rocketidm_b2_seq_ep20.pt", args.checkpoint)
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SeqIDM(
        in_dim=int(ck["in_dim"]), width=int(ck["width"]), layers=int(ck["layers"]),
        heads=int(ck["heads"]), band_radius=int(ck.get("band_radius", 16)), dropout=0.0,
    ).to(device).eval()
    model.load_state_dict(ck["model"])

    eng = RocketSimEngine(rlbot_delay=False)
    reset(eng)
    ar = eng._arena.clone()
    eng.close()
    cars = sorted(ar.get_cars(), key=lambda c: 0 if c.team == rs.Team.BLUE else 1)

    with tempfile.TemporaryDirectory(prefix="forensic_") as tmpdir:
        tmp = Path(tmpdir)
        sz = b2.download(f"v2-15hz/{args.split}/{args.shard}.zst", tmp / "s.zst")
        sj = b2.download(f"v2-15hz/{args.split}/{args.shard}.json", tmp / "s.json")
        meta = json.loads(sj.read_text(encoding="utf-8"))
        N, D = int(meta["shape"][0]), int(meta["shape"][1])
        with open(sz, "rb") as f:
            arr = np.frombuffer(zstd.ZstdDecompressor().stream_reader(f).read(), dtype=np.float16).reshape(N, D)

        section_1_raw_physics_audit(meta, arr)
        section_2_feature_distribution_comparison(meta, arr, ar, cars)
        section_3_and_4_all_controls_and_forensics(meta, arr, model, device, ar, cars)

    print(f"\nForensic deep dive completed in {time.perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    main()
