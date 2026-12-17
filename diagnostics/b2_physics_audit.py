"""Empirical physics, coordinate-sign, unit, env.dt, and actor-flag audit of
real Backblaze B2 shards (.local/b2_samples/v2-15hz/champ3/shard_00000.*)
against RocketSim, PLUS live zero-label + actor-flag test of Arm 5 on real human games!
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import zstandard as zstd

from actions import read_table
from diagnostics.gpu_eval import ModelWrapper
from diagnostics.gpu_features import _axis_angle_from_rel_rot, _rotation_frame
from simulation import RocketSimEngine, pack_state, reset, step

ROOT = Path(__file__).resolve().parent.parent
SHARD_DIR = ROOT / ".local" / "b2_samples" / "v2-15hz" / "champ3"
DATA_ROOT = ROOT / "runs" / "gpu_3060"
_, TABLE = read_table(ROOT / "actions_279.csv")


def load_first_rows(stem: str = "shard_00000", max_rows: int = 80_000):
    meta = json.loads((SHARD_DIR / f"{stem}.json").read_text())
    cols = meta["feature_names"]
    n_cols = len(cols)
    need_bytes = max_rows * n_cols * 2  # float16 = 2 bytes

    dctx = zstd.ZstdDecompressor()
    chunks = []
    got = 0
    with (SHARD_DIR / f"{stem}.zst").open("rb") as fh:
        with dctx.stream_reader(fh) as reader:
            while got < need_bytes:
                buf = reader.read(min(1 << 20, need_bytes - got))
                if not buf:
                    break
                chunks.append(buf)
                got += len(buf)
    raw_bytes = b"".join(chunks)
    n_rows = len(raw_bytes) // (n_cols * 2)
    arr = np.frombuffer(raw_bytes[: n_rows * n_cols * 2], dtype=np.float16).reshape(n_rows, n_cols).astype(np.float32)

    ev_path = SHARD_DIR / f"{stem}.events.bin"
    ev_bytes = ev_path.read_bytes()
    if ev_bytes[:4] == b"\x28\xb5\x2f\xfd":
        ev_bytes = zstd.ZstdDecompressor().decompress(ev_bytes)
    events = np.frombuffer(ev_bytes, dtype=np.float32).reshape(-1, 3)
    return meta, arr, events


def audit_coordinates_and_units(meta: dict, arr: np.ndarray, events: np.ndarray):
    cols = meta["feature_names"]
    cidx = {c: i for i, c in enumerate(cols)}
    print(f"Loaded {len(arr):,} rows x {arr.shape[1]} cols | total replays in shard: {len(meta['replays'])}")

    # 1. Inspect RocketSim coordinate convention for direct comparison
    eng = RocketSimEngine(rlbot_delay=False)
    st = reset(eng)
    rs_s0 = pack_state(st)
    blue_f = rs_s0[18:21]
    blue_u = rs_s0[21:24]
    print(f"\n[RocketSim Kickoff Reference] blue pos={rs_s0[9:12].round(1)}, orange pos={rs_s0[25:28].round(1)}")
    print(f"  RocketSim blue fwd={blue_f.round(3)}, up={blue_u.round(3)}, u x f={np.cross(blue_u, blue_f).round(3)}")
    # Test pitch/yaw/roll torque signs in RocketSim
    st_rs = eng._arena.get_cars()[0].get_state()
    st_rs.pos = type(st_rs.pos)(0, 0, 500)
    st_rs.vel = type(st_rs.vel)(0, 0, 0)
    st_rs.ang_vel = type(st_rs.ang_vel)(0, 0, 0)
    eng._arena.get_cars()[0].set_state(st_rs)
    eng.close()

    # 2. Check kickoff positions & team orientation in Backblaze shard
    rep0 = meta["replays"][0]
    r0 = arr[rep0["start"] : rep0["start"] + rep0["length"]]
    print(f"\n[B2 Replay 0] id={rep0['id']} len={rep0['length']} self_team={rep0['self_team']} boost_ok={rep0['boost_ok']}")
    print(f"  Row 0: player pos={r0[0, 10:13].round(1)} opp pos={r0[0, 36:39].round(1)} ball pos={r0[0, 0:3].round(1)} kickoff={r0[0, cidx['env.kickoff']]} dt={r0[0, cidx['env.dt']]:.4f}")

    # Collect valid consecutive steps inside first 12 replays (no replay boundary crossing, no kickoff, normal dt)
    dts = []
    pos_err_vs_vel = []
    vel_scale_ratios = []
    grav_est = []
    cross_uf_dot_r = []
    cross_fu_dot_r = []
    w_corr_world_pos = []
    w_corr_world_neg = []
    w_corr_body_pos = []
    w_corr_body_neg = []
    w_mag_ratio = []
    w_xyz_corr = []

    p_all_list = []
    for rep in meta["replays"]:
        s, L = rep["start"], rep["length"]
        if s + L > len(arr):
            break
        blk = arr[s : s + L]
        dt = blk[1:, cidx["env.dt"]]
        dts.append(dt)

        # Valid live steps: 0.03 < dt < 0.12, not kickoff, not demolished
        valid = (
            (dt > 0.03)
            & (dt < 0.12)
            & (blk[:-1, cidx["env.kickoff"]] == 0)
            & (blk[1:, cidx["env.kickoff"]] == 0)
            & (blk[:-1, cidx["player.demolished"]] == 0)
            & (blk[1:, cidx["player.demolished"]] == 0)
        )
        if not valid.any():
            continue
        p0, p1 = blk[:-1, 10:13][valid], blk[1:, 10:13][valid]
        v0, v1 = blk[:-1, 13:16][valid] / 10.0, blk[1:, 13:16][valid] / 10.0
        w0, w1 = blk[:-1, 16:19][valid] / 1000.0, blk[1:, 16:19][valid] / 1000.0
        f0, r_vec0, u0 = blk[:-1, 19:22][valid], blk[:-1, 22:25][valid], blk[:-1, 25:28][valid]
        f1, u1 = blk[1:, 19:22][valid], blk[1:, 25:28][valid]
        dtv = dt[valid][:, None]

        # Kinematics: (p1 - p0) / dt vs 0.5*(v0 + v1)
        dp_dt = (p1 - p0) / dtv
        v_mid = 0.5 * (v0 + v1)
        moving = np.linalg.norm(v_mid, axis=1) > 300.0
        if moving.any():
            pos_err_vs_vel.append(np.linalg.norm(dp_dt[moving] - v_mid[moving], axis=1))
            # Check per-axis correlation between (p1-p0)/dt and v_mid
            for ax in range(3):
                vel_scale_ratios.append(
                    (ax, float(np.corrcoef(dp_dt[moving, ax], v_mid[moving, ax])[0, 1]),
                     float(np.median(dp_dt[moving, ax] / np.where(np.abs(v_mid[moving, ax]) > 200, v_mid[moving, ax], np.nan))))
                )

        # Free-flight gravity check (ball high in air, no bounce)
        bp0, bp1 = blk[:-1, 0:3][valid], blk[1:, 0:3][valid]
        bv0, bv1 = blk[:-1, 3:6][valid] / 10.0, blk[1:, 3:6][valid] / 10.0
        ball_air = (bp0[:, 2] > 250.0) & (bp1[:, 2] > 250.0) & (np.linalg.norm(bv1[:, :2] - bv0[:, :2], axis=1) < 20.0)
        if ball_air.any():
            grav_est.append(((bv1[ball_air, 2] - bv0[ball_air, 2]) / dtv[ball_air, 0]))

        # Handedness: dot(cross(u, f), right) vs dot(cross(f, u), right)
        cross_uf_dot_r.append(np.sum(np.cross(u0, f0) * r_vec0, axis=1))
        cross_fu_dot_r.append(np.sum(np.cross(f0, u0) * r_vec0, axis=1))

        # Angular velocity frame & sign check!
        # RocketSim convention: R_t has rows (f, r_rs=u x f, u).
        # Under right-handed world rotation by w_world * dt:
        #   df/dt = w_world x f  =>  (f1 - f0)/dt ~= w_world x f0
        # Let's check exact cross(w_world, f0) vs (f1 - f0)/dt AND cross(w_world, u0) vs (u1 - u0)/dt!
        spinning = np.linalg.norm(w0, axis=1) > 1.0
        if spinning.any():
            wm = 0.5 * (w0[spinning] + w1[spinning])
            df_dt = (f1[spinning] - f0[spinning]) / dtv[spinning]
            du_dt = (u1[spinning] - u0[spinning]) / dtv[spinning]
            fm = 0.5 * (f0[spinning] + f1[spinning])
            um = 0.5 * (u0[spinning] + u1[spinning])

            # Test world-frame: +w x f vs df/dt, -w x f vs df/dt
            pred_pos = np.cross(wm, fm)
            pred_neg = np.cross(-wm, fm)
            # Also test if w is in body frame: R^T @ w_body
            R_rs = _rotation_frame(fm, um)  # rows = f, u x f, u
            w_from_body = np.einsum("...ji,...j->...i", R_rs, wm)
            pred_bpos = np.cross(w_from_body, fm)
            pred_bneg = np.cross(-w_from_body, fm)

            def _cos(a, b):
                na = np.linalg.norm(a, axis=1)
                nb = np.linalg.norm(b, axis=1)
                ok = (na > 0.2) & (nb > 0.2)
                return np.sum(a[ok] * b[ok], axis=1) / (na[ok] * nb[ok])

            w_corr_world_pos.append(_cos(pred_pos, df_dt))
            w_corr_world_neg.append(_cos(pred_neg, df_dt))
            w_corr_body_pos.append(_cos(pred_bpos, df_dt))
            w_corr_body_neg.append(_cos(pred_bneg, df_dt))

            # Check magnitude & exact per-axis signs of world omega recovered from (R0, R1)
            # R_world_rel = R1^T @ R0? Let's use exact axis-angle in world frame:
            # v1 = R_delta @ v0 => (R1^T) = R_delta @ (R0^T) => R_delta = R1^T @ R0 (wait: rows are basis vectors so col vectors of R^T are f,r,u)
            R0 = _rotation_frame(f0[spinning], u0[spinning])
            R1 = _rotation_frame(f1[spinning], u1[spinning])
            # R_delta maps world vec at t0 to world vec at t1: R_delta @ R0^T = R1^T => R_delta = R1^T @ R0
            R_delta = np.einsum("...ji,...jk->...ik", R1, R0)
            w_rec_world = _axis_angle_from_rel_rot(R_delta) / dtv[spinning]
            w_mag_ratio.append(np.linalg.norm(wm, axis=1) / np.maximum(np.linalg.norm(w_rec_world, axis=1), 0.1))
            w_xyz_corr.append((wm, w_rec_world))

        p_all_list.append(blk)

    dts_all = np.concatenate(dts)
    print("\n=== [1] EXACT env.dt DISTRIBUTION (across first ~15 human games) ===")
    qs = np.percentile(dts_all, [0, 1, 5, 10, 25, 50, 75, 90, 95, 99, 100])
    print("  quantiles [0,1,5,10,25,50,75,90,95,99,100]:", [round(float(x), 4) for x in qs])
    print(f"  dt == 0 (duplicate rows): {(dts_all == 0).mean():.3%} | dt < 0.01: {(dts_all < 0.01).mean():.3%}")
    print(f"  dt > 0.10: {(dts_all > 0.10).mean():.3%} | dt > 0.25 (goal/pause gaps): {(dts_all > 0.25).mean():.3%}")
    ticks_est = np.round(dts_all[(dts_all > 0) & (dts_all < 0.20)] * 120).astype(int)
    vals, cnts = np.unique(ticks_est, return_counts=True)
    print("  120 Hz tick-step histogram (0 < dt < 0.20s):")
    for v, c in zip(vals, cnts):
        if c / len(ticks_est) >= 0.002:
            print(f"    {v:2d} ticks ({v/120*1000:5.1f} ms): {c:6d} ({c/len(ticks_est):6.2%})")

    print("\n=== [2] KINEMATICS, HANDEDNESS & ANGULAR VELOCITY SIGN AUDIT ===")
    pe = np.concatenate(pos_err_vs_vel)
    print(f"  |(p1-p0)/dt - v_mid| (uu/s): median={np.median(pe):.1f}, p90={np.percentile(pe,90):.1f}")
    for ax, name in enumerate(("x", "y", "z")):
        corrs = [c for a, c, _ in vel_scale_ratios if a == ax]
        print(f"  vel_{name} vs dp_{name}/dt corr: {np.mean(corrs):.5f}")
    ge = np.concatenate(grav_est)
    print(f"  Ball free-flight gravity (dv_z/dt): median={np.median(ge):.1f} uu/s^2 (RocketSim = -650.0)")
    print(f"  dot(cross(up, fwd), right): median={np.median(np.concatenate(cross_uf_dot_r)):+.4f}  (RocketSim u x f = left/right)")
    print(f"  dot(cross(fwd, up), right): median={np.median(np.concatenate(cross_fu_dot_r)):+.4f}")
    print(f"  cos(+w_world x f, df/dt):   median={np.median(np.concatenate(w_corr_world_pos)):+.4f}")
    print(f"  cos(-w_world x f, df/dt):   median={np.median(np.concatenate(w_corr_world_neg)):+.4f}")
    print(f"  cos(+w_body  x f, df/dt):   median={np.median(np.concatenate(w_corr_body_pos)):+.4f}")
    print(f"  cos(-w_body  x f, df/dt):   median={np.median(np.concatenate(w_corr_body_neg)):+.4f}")
    wm_all = np.concatenate([a for a, _ in w_xyz_corr], axis=0)
    wr_all = np.concatenate([b for _, b in w_xyz_corr], axis=0)
    print(f"  |w_shard| / |w_recovered|:  median={np.median(np.concatenate(w_mag_ratio)):.4f}")
    for ax, name in enumerate(("x", "y", "z")):
        c = np.corrcoef(wm_all[:, ax], wr_all[:, ax])[0, 1]
        print(f"  ang_vel_{name} vs recovered world omega_{name} corr: {c:+.5f}")

    # 3. Actor flags & events.bin audit
    blk_all = np.concatenate(p_all_list, axis=0)
    print("\n=== [3] ACTOR FLAGS & BOOST AUDIT (first ~15 replays) ===")
    for fname in (
        "player.boost",
        "player.jump_active",
        "player.dodge_active",
        "player.double_jump_active",
        "player.boost_active",
        "player.ball_cam",
        "player.demolished",
        "player.respawn_timer",
        "ball.hit_team_no",
        "env.kickoff",
    ):
        v = blk_all[:, cidx[fname]]
        u = np.unique(v)
        print(f"  {fname:26s}: min={v.min():6.2f} max={v.max():6.2f} mean={v.mean():6.4f} | n_unique={len(u)} sample={u[:6].tolist()}")

    print("\n=== [4] EVENTS.BIN AUDIT (replay 0) ===")
    ev0 = events[rep0["ev_start"] : rep0["ev_start"] + rep0["ev_length"]]
    ev_types = meta["events"]["types"]
    for tid_str, tname in ev_types.items():
        tid = int(tid_str)
        m = ev0[:, 1] == tid
        args_u = np.unique(ev0[m, 2])[:6].tolist() if m.any() else []
        print(f"  type {tid:2d} ({tname:13s}): count={int(m.sum()):4d} | sample args={args_u}")

    # 4. LIVE ZERO-LABEL TEST OF ARM 5 ON REAL HUMAN CHAMP-3 REPLAYS!
    print("\n=== [5] LIVE ZERO-LABEL TEST OF ARM 5 ON REAL HUMAN CHAMP-3 GAMES ===")
    # Convert B2 70-dim rows to RocketSim 41-dim raw_states (using verified signs!)
    # Check if ang_vel needs sign flip based on w_xyz_corr above!
    ang_sign = np.array([1.0 if np.corrcoef(wm_all[:, ax], wr_all[:, ax])[0, 1] > 0 else -1.0 for ax in range(3)], dtype=np.float32)
    print(f"  Detected ang_vel sign correction vs RocketSim: {ang_sign.tolist()}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    wrapper = ModelWrapper(DATA_ROOT / "arms" / "arm5_b2_robust_ce" / "best_compat.pt", device, "arm5")

    boost_tp = boost_fp = boost_fn = boost_tn = 0
    jump_tp = jump_fp = jump_fn = 0
    dodge_jump_hits = dodge_total = 0
    hb_on_match = hb_on_tot = hb_off_match = hb_off_tot = 0
    n_live_frames = 0

    for rep in meta["replays"][:10]:
        s, L = rep["start"], rep["length"]
        if s + L > len(arr) or not rep.get("boost_ok", False):
            continue
        blk = arr[s : s + L]
        # Build 41-dim RocketSim raw_states [L, 41]:
        # ball(9: pos, vel/10, ang/1000*sign), blue/player(16: pos, vel/10, ang/1000*sign, fwd, up, boost/2.55), orange/opp(16)
        raw41 = np.zeros((L, 41), dtype=np.float32)
        raw41[:, 0:3] = blk[:, 0:3]
        raw41[:, 3:6] = blk[:, 3:6] / 10.0
        raw41[:, 6:9] = (blk[:, 6:9] / 1000.0) * ang_sign
        # Player (always blue when self_team == 'blue')
        raw41[:, 9:12] = blk[:, 10:13]
        raw41[:, 12:15] = blk[:, 13:16] / 10.0
        raw41[:, 15:18] = (blk[:, 16:19] / 1000.0) * ang_sign
        raw41[:, 18:21] = blk[:, 19:22]
        raw41[:, 21:24] = blk[:, 25:28]
        raw41[:, 24] = blk[:, 28] / 2.55
        # Opponent
        raw41[:, 25:28] = blk[:, 36:39]
        raw41[:, 28:31] = blk[:, 39:42] / 10.0
        raw41[:, 31:34] = (blk[:, 42:45] / 1000.0) * ang_sign
        raw41[:, 34:37] = blk[:, 45:48]
        raw41[:, 37:40] = blk[:, 51:54]
        raw41[:, 40] = blk[:, 54] / 2.55

        # If self_team == 'orange', swap blue/orange slots? Check self_team!
        p_idx = 0 if rep["self_team"] == "blue" else 1
        if p_idx == 1:
            # Swap car blocks so blue is [9:25] and orange is [25:41]
            c0 = raw41[:, 9:25].copy()
            raw41[:, 9:25] = raw41[:, 25:41]
            raw41[:, 25:41] = c0

        logits = wrapper.predict_episodes([raw41])[0]  # [L-1, 2, 279]
        pred_p = logits[:, p_idx].argmax(axis=-1)
        pred_ctrl = TABLE[pred_p]

        dt = blk[1:, cidx["env.dt"]]
        live = (
            (dt > 0.04)
            & (dt < 0.10)
            & (blk[:-1, cidx["env.kickoff"]] == 0)
            & (blk[1:, cidx["env.kickoff"]] == 0)
            & (blk[:-1, cidx["player.demolished"]] == 0)
            & (blk[1:, cidx["player.demolished"]] == 0)
        )
        n_live_frames += int(live.sum())

        # Compare predicted boost vs ground-truth player.boost_active (when player has fuel!)
        has_fuel = live & ((blk[:-1, cidx["player.boost"]] > 1) | (blk[1:, cidx["player.boost"]] > 1))
        gt_boost = (blk[:-1, cidx["player.boost_active"]] > 0) | (blk[1:, cidx["player.boost_active"]] > 0)
        pr_boost = pred_ctrl[:, 6] > 0
        boost_tp += int((has_fuel & gt_boost & pr_boost).sum())
        boost_fp += int((has_fuel & ~gt_boost & pr_boost).sum())
        boost_fn += int((has_fuel & gt_boost & ~pr_boost).sum())
        boost_tn += int((has_fuel & ~gt_boost & ~pr_boost).sum())

        # Compare predicted jump vs jump_active onset / dodge_active onset!
        ja = blk[:, cidx["player.jump_active"]] > 0
        da = blk[:, cidx["player.dodge_active"]] > 0
        dja = blk[:, cidx["player.double_jump_active"]] > 0
        any_j_onset = live & (((~ja[:-1]) & ja[1:]) | ((~da[:-1]) & da[1:]) | ((~dja[:-1]) & dja[1:]))
        pr_j = pred_ctrl[:, 5] > 0
        # Allow ±1 frame alignment slack for nearest-frame resampling
        pr_j_slack = pr_j.copy()
        pr_j_slack[1:] |= pr_j[:-1]
        pr_j_slack[:-1] |= pr_j[1:]
        jump_tp += int((any_j_onset & pr_j_slack).sum())
        jump_fn += int((any_j_onset & ~pr_j_slack).sum())
        # Strict same-frame jump recall
        dodge_total += int(any_j_onset.sum())
        dodge_jump_hits += int((any_j_onset & pr_j).sum())

    b_tot = boost_tp + boost_fp + boost_fn + boost_tn
    b_acc = (boost_tp + boost_tn) / max(1, b_tot)
    b_f1 = 2 * boost_tp / max(1, 2 * boost_tp + boost_fp + boost_fn)
    print(f"  Evaluated {n_live_frames:,} live Champ-3 human frames across 10 real games:")
    print(f"  Human Boost (fuel>0, vs B2 boost_active): Acc={b_acc:.2%} | F1={b_f1:.2%} (TP={boost_tp}, FP={boost_fp}, FN={boost_fn}, TN={boost_tn})")
    print(f"  Human Jump/Dodge/DoubleJump onset recall: exact-frame={dodge_jump_hits/max(1,dodge_total):.2%} | ±1-frame={jump_tp/max(1,dodge_total):.2%} (n={dodge_total} human jump/dodge onsets)")


if __name__ == "__main__":
    meta, arr, events = load_first_rows()
    audit_coordinates_and_units(meta, arr, events)
