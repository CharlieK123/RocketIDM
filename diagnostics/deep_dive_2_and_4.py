"""Deep dive into Bottom Line Point 2 (multi-step rollout drift forensics)
and Point 4 (float16 / whole-unit quantization crash forensics) on Arm 1."""

from __future__ import annotations

from pathlib import Path
import pickle

import numpy as np
import torch

from actions import CONTROL_FIELDS, N_CLASSES, read_table
from diagnostics.counterfactual_diagnostics import replay
from diagnostics.gpu_counterfactual import restore_arena_into
from diagnostics.gpu_eval import ModelWrapper, evaluate_holdout_tier2_tier3
from diagnostics.gpu_features import BLOCK_DIMS, PRESETS, extract_features
from idm import action_equivalence_masks, collection
from simulation import RocketSimEngine, reset

ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = ROOT / "runs" / "gpu_3060"
_, TABLE = read_table(ROOT / "actions_279.csv")
MASKS = action_equivalence_masks(TABLE)


def deep_dive_point2_rollouts(wrapper: ModelWrapper, ep_logits: list[np.ndarray], rollout_anchors: list[dict]):
    print("\n" + "=" * 78)
    print("DEEP DIVE POINT 2: MULTI-STEP CLOSED-LOOP ROLLOUT DRIFT FORENSICS")
    print("=" * 78)

    eng = RocketSimEngine(rlbot_delay=False)
    reset(eng)
    arena = eng._arena.clone()
    eng.close()

    H = 10
    pos_all = np.zeros((len(rollout_anchors), H), dtype=np.float32)
    vel_all = np.zeros((len(rollout_anchors), H), dtype=np.float32)
    ang_deg_all = np.zeros((len(rollout_anchors), H), dtype=np.float32)
    ball_pos_all = np.zeros((len(rollout_anchors), H), dtype=np.float32)
    is_air = np.array([bool(a["is_airborne"]) for a in rollout_anchors])
    details = []

    for i, a in enumerate(rollout_anchors):
        e_id, t0, p = a["episode_idx"], a["t"], a["player"]
        pred_bins = a["true_bins"].copy()
        for k in range(H):
            pred_bins[k, p] = int(ep_logits[e_id][t0 + k, p].argmax())
        restore_arena_into(arena, a["arena_blob"])
        pred_traj = replay(arena, pred_bins, TABLE)
        true_traj = a["true_traj"]

        off = 9 + 16 * p
        pos_d = np.linalg.norm(pred_traj[:, off : off + 3] - true_traj[:, off : off + 3], axis=1)
        vel_d = np.linalg.norm(pred_traj[:, off + 3 : off + 6] - true_traj[:, off + 3 : off + 6], axis=1)
        # Forward vector angular error in degrees
        f_pred = pred_traj[:, off + 9 : off + 12]
        f_true = true_traj[:, off + 9 : off + 12]
        dots = np.clip(np.sum(f_pred * f_true, axis=1), -1.0, 1.0)
        ang_deg = np.degrees(np.arccos(dots))
        b_pos_d = np.linalg.norm(pred_traj[:, 0:3] - true_traj[:, 0:3], axis=1)

        pos_all[i] = pos_d
        vel_all[i] = vel_d
        ang_deg_all[i] = ang_deg
        ball_pos_all[i] = b_pos_d

        # First step where pos diverges > 0.05 uu or angle > 0.5 deg
        first_div = None
        first_diff_ctrls = []
        for k in range(H):
            if pos_d[k] > 0.05 or ang_deg[k] > 0.5:
                first_div = k
                yt = TABLE[a["true_bins"][k, p]]
                yp = TABLE[pred_bins[k, p]]
                first_diff_ctrls = [f"{CONTROL_FIELDS[c]}:{yt[c]:g}->{yp[c]:g}" for c in range(8) if yt[c] != yp[c]]
                break

        details.append(
            dict(
                idx=i,
                ep=e_id,
                t=t0,
                p=p,
                cohort="swap45" if a["cohort"] == 1 else "native",
                air=bool(a["is_airborne"]),
                pos10=float(pos_d[-1]),
                vel10=float(vel_d[-1]),
                ang10=float(ang_deg[-1]),
                ball10=float(b_pos_d[-1]),
                first_div_step=first_div,
                first_diff_ctrls=first_diff_ctrls,
                exact_steps=int((pred_bins[:, p] == a["true_bins"][:, p]).sum()),
            )
        )

    print("\n[2A] Step-by-step drift curve across all 180 anchors (0.07s to 0.67s):")
    print("  Step |  Time | Pos med / p75 / p90 / p95 / max (uu)      | Vel p90 | Heading p90 | <=1uu | <=5uu | <=20uu")
    for k in range(H):
        pk = pos_all[:, k]
        vk = vel_all[:, k]
        ak = ang_deg_all[:, k]
        print(
            f"  {k + 1:4d} | {(k + 1)/15:4.2f}s | "
            f"{np.median(pk):5.2f} / {np.percentile(pk,75):5.2f} / {np.percentile(pk,90):5.2f} / {np.percentile(pk,95):6.2f} / {pk.max():7.1f} | "
            f"{np.percentile(vk,90):7.1f} | {np.percentile(ak,90):8.2f} deg | "
            f"{(pk<=1).mean():5.1%} | {(pk<=5).mean():5.1%} | {(pk<=20).mean():6.1%}"
        )

    print("\n[2B] Ground (n=90) vs Airborne/Transition (n=90) at Step 10 (0.67s):")
    for label, mask in (("Ground", ~is_air), ("Airborne/Trans", is_air)):
        p10, v10, a10, b10 = pos_all[mask, -1], vel_all[mask, -1], ang_deg_all[mask, -1], ball_pos_all[mask, -1]
        print(
            f"  {label:14s}: pos med={np.median(p10):.2f} p75={np.percentile(p10,75):.2f} p90={np.percentile(p10,90):.2f} "
            f"p95={np.percentile(p10,95):.2f} max={p10.max():.1f} uu | "
            f"heading med={np.median(a10):.2f} p90={np.percentile(a10,90):.2f} deg | "
            f"<=1uu:{(p10<=1).mean():.1%} <=5uu:{(p10<=5).mean():.1%} <=20uu:{(p10<=20).mean():.1%} | "
            f"ball_pos p90={np.percentile(b10,90):.2f}uu"
        )

    print("\n[2C] Autopsy of the 10 WORST 10-step rollout drifts (out of 180 anchors):")
    worst = sorted(details, key=lambda r: -r["pos10"])[:10]
    for rank, r in enumerate(worst, 1):
        reg = "AIR" if r["air"] else "GND"
        print(
            f"  #{rank:2d} [{r['cohort']:6s} {reg}] ep={r['ep']:2d} t={r['t']:3d} | "
            f"pos10={r['pos10']:6.1f}uu vel10={r['vel10']:5.1f} ang10={r['ang10']:5.1f}deg ball10={r['ball10']:5.1f}uu | "
            f"first_div@step={r['first_div_step']} | ctrls={', '.join(r['first_diff_ctrls'])}"
        )


def deep_dive_point4_quantization(wrapper: ModelWrapper, suite_dir: Path, cf_eps: list[np.ndarray], truth: dict, rollout_anchors: list[dict]):
    print("\n" + "=" * 78)
    print("DEEP DIVE POINT 4: FLOAT16 & POSITION QUANTIZATION CRASH FORENSICS")
    print("=" * 78)

    meta, paths = collection(DATA_ROOT / "val_swap45")
    nexto_ids = meta["nexto_to_bin"]
    raws, labels, gs, es = [], [], [], []
    for p in paths:
        with np.load(p) as ep:
            raws.append(ep["states"].astype(np.float32))
            labels.append(ep["labels"].astype(np.int64))
            gs.append(ep["grounded_throughout"].astype(bool))
            es.append(ep["empty_boost_throughout"].astype(bool))

    # 4A. Measure exact quantization error magnitude on raw_states[T+1, 41] under float16
    all_raw = np.concatenate(raws, axis=0)
    all_f16 = all_raw.astype(np.float16).astype(np.float32)
    qerr = np.abs(all_f16 - all_raw)
    print("\n[4A] Actual float16 rounding error in raw_states (uu / uu/s / rad/s):")
    for name, sl in (
        ("car_pos (x,y,z)", slice(9, 12)),
        ("car_vel (vx,vy,vz)", slice(12, 15)),
        ("car_ang_vel", slice(15, 18)),
        ("car_forward/up", slice(18, 24)),
        ("car_boost", slice(24, 25)),
        ("ball_pos", slice(0, 3)),
        ("ball_vel", slice(3, 6)),
    ):
        e = qerr[:, sl]
        print(f"  {name:18s}: median={np.median(e):.5f} | p90={np.percentile(e,90):.5f} | max={e.max():.5f}")

    # 4B. Isolate WHICH field's quantization breaks Arm 1!
    def _quantize_field(raw: np.ndarray, which: str) -> np.ndarray:
        out = raw.copy()
        if which == "clean":
            return out
        if which == "pos_only_1uu":
            for s in (0, 9, 25):
                out[:, s : s + 3] = np.round(out[:, s : s + 3])
        elif which == "pos_only_f16":
            for s in (0, 9, 25):
                out[:, s : s + 3] = out[:, s : s + 3].astype(np.float16).astype(np.float32)
        elif which == "vel_only_f16":
            for s in (3, 12, 28):
                out[:, s : s + 3] = out[:, s : s + 3].astype(np.float16).astype(np.float32)
        elif which == "ang_only_f16":
            for s in (6, 15, 31):
                out[:, s : s + 3] = out[:, s : s + 3].astype(np.float16).astype(np.float32)
        elif which == "rot_only_f16":
            for s in (18, 34):
                out[:, s : s + 6] = out[:, s : s + 6].astype(np.float16).astype(np.float32)
        elif which == "boost_only_f16":
            for s in (24, 40):
                out[:, s : s + 1] = out[:, s : s + 1].astype(np.float16).astype(np.float32)
        elif which == "all_f16":
            out = out.astype(np.float16).astype(np.float32)
        elif which == "pos_0.1uu":
            for s in (0, 9, 25):
                out[:, s : s + 3] = np.round(out[:, s : s + 3] * 10.0) / 10.0
        elif which == "pos_0.5uu":
            for s in (0, 9, 25):
                out[:, s : s + 3] = np.round(out[:, s : s + 3] * 2.0) / 2.0
        return out

    print("\n[4B] Field-by-field quantization ablation on val_swap45 (23,102 labels):")
    print("  Condition       | Exact1 | Compat1 | Ground | Air/Oth | BoostFuel | JumpOnF1 | ThrG   | StrG   | HB_F1")
    for cond_name in (
        "clean",
        "vel_only_f16",
        "ang_only_f16",
        "rot_only_f16",
        "boost_only_f16",
        "pos_0.1uu",
        "pos_0.5uu",
        "pos_only_1uu",
        "pos_only_f16",
        "all_f16",
    ):
        q_raws = [_quantize_field(r, cond_name) for r in raws]
        zl = wrapper.predict_episodes(q_raws)
        res = evaluate_holdout_tier2_tier3(zl, labels, gs, es, nexto_ids)
        t2, t3 = res["tier2"], res["tier3"]
        pc = t3["per_control"]
        print(
            f"  {cond_name:15s} | {t2['all']['exact_top1']:6.2%} | {t2['all']['compat_top1']:7.2%} | "
            f"{t3['regimes']['steady_ground']['compat_top1']:6.2%} | {t3['regimes']['airborne_jumps_transitions']['compat_top1']:7.2%} | "
            f"{pc['boost_fuel_available_acc']:9.2%} | {pc['jump_onset_f1']['f1']:8.2%} | "
            f"{pc['throttle_ground_acc']:6.2%} | {pc['steer_ground_acc']:6.2%} | {pc['handbrake_ground_f1']['f1']:6.2%}"
        )

    # 4C. Measure WHICH of the 92 feature channels explode under float16!
    f_clean = np.concatenate([extract_features(r, "native_v2").reshape(-1, 92) for r in raws[:8]], axis=0)
    f_f16 = np.concatenate([extract_features(r.astype(np.float16).astype(np.float32), "native_v2").reshape(-1, 92) for r in raws[:8]], axis=0)
    f_diff = np.abs(f_f16 - f_clean)
    mean_diff = f_diff.mean(axis=0)
    p90_diff = np.percentile(f_diff, 90, axis=0)

    # Human-readable labels for the 92 native_v2 dims
    names = (
        [f"base.v_body[{c}]" for c in "fru"]
        + [f"base.w_body[{c}]" for c in "fru"]
        + [f"base.dv/70[{c}]" for c in "fru"]
        + [f"base.dw[{c}]" for c in "fru"]
        + [f"base.dp_resid/3[{c}]" for c in "fru"]
        + [f"base.(dv-g)/12[{c}]" for c in "fru"]
        + [f"base.df*8[{c}]" for c in "fru"]
        + [f"base.du*8[{c}]" for c in "fru"]
        + [f"base.w_end[{c}]" for c in "fru"]
        + ["base.z/100", "base.f_z", "base.u_z", "base.boost", "base.dboost*45", "base.empty_a", "base.empty_b", "base.speed/1800"]
        + [f"base.(dp*15-0.56dv)/5[{c}]" for c in "fru"]
        + [f"base.dv/8[{c}]" for c in "fru"]
        + [f"slip.v_end_b[{c}]" for c in "fru"]
        + ["slip.slip_a", "slip.slip_b", "slip.d_slip", "slip.lat_a", "slip.lat_b", "slip.spd_xy", "slip.spd_b", "slip.d_spd", "slip.supersonic", "slip.low_spd", "slip.rev"]
        + ["arena.d_floor", "arena.e_floor", "arena.d_ceil", "arena.e_ceil", "arena.d_side", "arena.e_side", "arena.d_back", "arena.e_back", "arena.d_min", "arena.e_min", "arena.u_z", "arena.align_x", "arena.align_y", "arena.dz/30"]
        + [f"air.(dv-g)/400[{c}]" for c in "fru"]
        + [f"air.dw/6[{c}]" for c in "fru"]
        + [f"air.rot_vec[{c}]" for c in "fru"]
        + [f"air.rot_resid[{c}]" for c in "fru"]
        + [f"air.w_end_b[{c}]" for c in "fru"]
        + ["contact.near_b", "contact.bdv_f", "contact.bdv_r", "contact.bdv_u", "contact.bdv_mag", "contact.near_o", "contact.odv_mag", "contact.self_bump"]
    )
    assert len(names) == 92
    top_exploding = np.argsort(-mean_diff)[:12]
    print("\n[4C] Top 12 feature channels corrupted by float16 (out of 92):")
    for idx in top_exploding:
        print(f"  dim {idx:2d} ({names[idx]:26s}): mean |diff| = {mean_diff[idx]:.3f} | p90 |diff| = {p90_diff[idx]:.3f} | clean std = {f_clean[:, idx].std():.3f}")

    # 4D. True Tier-1 Physics Match & 10-step Rollout Drift of Arm 1 under float16!
    cf_f16 = [r.astype(np.float16).astype(np.float32) for r in cf_eps]
    zl_f16 = wrapper.predict_episodes(cf_f16)
    N = len(truth["y_true"])
    pred_f16 = np.array([zl_f16[truth["episode_idx"][i]][truth["t"][i], truth["player"][i]].argmax() for i in range(N)])
    fit = truth["fit"].astype(bool)
    cond = truth["condition"].astype(np.int64)
    y = truth["y_true"].astype(np.int64)
    is_g = (cond & 1) != 0
    phys_f16 = fit[np.arange(N), pred_f16]
    sf = fit.sum(axis=1) == 1
    print("\n[4D] Arm 1 TRUE Tier-1 RocketSim Physics Match under float16 (N=1,378):")
    print(f"  All (1378):       {phys_f16.mean():.2%}  (was 95.21% clean)")
    print(f"  Ground (983):     {phys_f16[is_g].mean():.2%}  (was 98.27% clean)")
    print(f"  Airborne (395):   {phys_f16[~is_g].mean():.2%}  (was 87.59% clean)")
    print(f"  Single-fit (310): {(pred_f16[sf] == y[sf]).mean():.2%}  (was 93.55% clean)")

    # Quick 10-step rollout under float16
    eng = RocketSimEngine(rlbot_delay=False)
    reset(eng)
    arena = eng._arena.clone()
    eng.close()
    p5s, p10s = [], []
    for a in rollout_anchors:
        e_id, t0, p = a["episode_idx"], a["t"], a["player"]
        pb = a["true_bins"].copy()
        for k in range(10):
            pb[k, p] = int(zl_f16[e_id][t0 + k, p].argmax())
        restore_arena_into(arena, a["arena_blob"])
        pt = replay(arena, pb, TABLE)
        off = 9 + 16 * p
        pd = np.linalg.norm(pt[:, off : off + 3] - a["true_traj"][:, off : off + 3], axis=1)
        p5s.append(pd[4])
        p10s.append(pd[9])
    p5s, p10s = np.array(p5s), np.array(p10s)
    print(
        f"  10-step rollout under float16: 5-step med/p90={np.median(p5s):.1f}/{np.percentile(p5s,90):.1f}uu "
        f"(<=5uu: {(p5s<=5).mean():.1%}) | 10-step med/p90={np.median(p10s):.1f}/{np.percentile(p10s,90):.1f}uu "
        f"(<=20uu: {(p10s<=20).mean():.1%})"
    )


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    arm1_ckpt = DATA_ROOT / "arms" / "arm1_transformer_ce" / "best_compat.pt"
    wrapper = ModelWrapper(arm1_ckpt, device, "arm1_transformer_ce")

    suite_dir = DATA_ROOT / "counterfactual_suite"
    cf_eps = [np.load(p)["states"].astype(np.float32) for p in sorted((suite_dir / "episodes").glob("ep-*.npz"))]
    with np.load(suite_dir / "truth.npz") as tr:
        truth = {k: tr[k] for k in tr.files}
    with (suite_dir / "rollout_anchors.pkl").open("rb") as f:
        rollout_anchors = pickle.load(f)

    ep_logits = wrapper.predict_episodes(cf_eps)
    deep_dive_point2_rollouts(wrapper, ep_logits, rollout_anchors)
    deep_dive_point4_quantization(wrapper, suite_dir, cf_eps, truth, rollout_anchors)


if __name__ == "__main__":
    main()
