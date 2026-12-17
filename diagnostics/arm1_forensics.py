"""Deep performance & error forensics for Arm 1 vs Legacy Desktop Epoch-100."""

from __future__ import annotations

import json
from pathlib import Path
import pickle

import numpy as np
import torch

from actions import CONTROL_FIELDS, N_CLASSES, read_table
from diagnostics.counterfactual_diagnostics import replay
from diagnostics.gpu_counterfactual import restore_arena_into
from diagnostics.gpu_eval import LEGACY_CKPT, ModelWrapper
from idm import action_equivalence_masks, collection
from simulation import RocketSimEngine, reset

ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = ROOT / "runs" / "gpu_3060"
EVAL_JSON = ROOT / "diagnostics" / "results" / "arm1_deep_eval.json"
_, TABLE = read_table(ROOT / "actions_279.csv")
MASKS = action_equivalence_masks(TABLE)


def print_4tier_tables():
    d = json.loads(EVAL_JSON.read_text())
    for arm in ("arm1_transformer_ce", "arm1_transformer_ce_best_loss", "arm4_legacy_raw_world"):
        a = d["arms"][arm]
        print(f"\n================ {arm} (ep={a['epoch']}, params={a['parameters']:,}) ================")
        t1 = a["tier1"]
        print("--- Tier 1 Counterfactual 1-step (N=1,378) ---")
        for k in ("all", "native", "swap45", "single_fit", "multi_fit", "ground", "airborne_other", "nexto", "added"):
            r = t1["counterfactual_1step"][k]
            ms = r["miss_severity"]
            bm = f"{r['bayes_mode_exact']:6.2%}" if r["bayes_mode_exact"] is not None else "   n/a"
            print(
                f"  {k:14s} n={r['n']:4d} | phys1/3/5={r['physics_match_top1']:6.2%}/{r['physics_match_top3']:6.2%}/{r['physics_match_top5']:6.2%} "
                f"| ex1={r['exact_top1']:6.2%} cp1={r['compat_top1']:6.2%} "
                f"| [ex={r['share_exact']:5.1%} 2rule={r['share_inactive_only_diff']:5.1%} alias={r['share_other_same_physics']:5.1%} miss={r['share_physics_miss']:5.1%}] "
                f"| bayes={bm} | miss_pos={ms['car_pos_median_uu']:.2f}/{ms['car_pos_p90_uu']:.2f}uu "
                f"vel={ms['car_vel_median_uus']:.1f}/{ms['car_vel_p90_uus']:.1f} ang={ms['car_ang_median_rads']:.2f}/{ms['car_ang_p90_rads']:.2f}"
            )
        print("--- Tier 1 Multi-Step Rollout Drift (180 verified anchors) ---")
        for k in ("all", "ground", "airborne", "native", "swap45"):
            r = t1["multistep_rollout_drift"][k]
            print(
                f"  {k:10s} n={r['anchors']:3d} | 5-step pos med/p90={r['step5_pos_median_uu']:5.2f}/{r['step5_pos_p90_uu']:6.2f}uu "
                f"vel={r['step5_vel_median_uus']:5.1f}/{r['step5_vel_p90_uus']:6.1f} (<=5uu: {r['step5_under_5uu_rate']:5.1%}) "
                f"| 10-step pos med/p90={r['step10_pos_median_uu']:5.2f}/{r['step10_pos_p90_uu']:6.2f}uu "
                f"vel={r['step10_vel_median_uus']:5.1f}/{r['step10_vel_p90_uus']:6.1f} (<=20uu: {r['step10_under_20uu_rate']:5.1%})"
            )
        print("--- Tier 1 Confidence-Coverage (True Physics Match) ---")
        for reg, curve in t1["confidence_coverage_physics"].items():
            parts = []
            for c, v in curve.items():
                if v["samples"]:
                    parts.append(f"p>={c}: cov={v['coverage']:5.1%} (n={v['samples']:4d}) phys={v['physics_match_top1']:6.2%} ex1={v['exact_top1']:6.2%}")
            print(f"  {reg:14s}: " + " | ".join(parts))
        print("--- Tier 2 & 3 Holdouts ---")
        for h in ("val_native", "val_swap20", "val_swap45"):
            h2 = a["holdouts"][h]["tier2"]
            h3 = a["holdouts"][h]["tier3"]
            pc = h3["per_control"]
            nx = f"{h2['nexto']['exact_top1']:.2%}/{h2['nexto']['compat_top1']:.2%}" if h2["nexto"]["samples"] else "n/a"
            ad = f"{h2['added']['exact_top1']:.2%}/{h2['added']['compat_top1']:.2%}" if h2["added"]["samples"] else "n/a"
            print(
                f"  {h:10s} CE={h2['ce_loss']:.3f} EQ={h2['eq_loss']:.3f} | "
                f"ex1/3/5={h2['all']['exact_top1']:.2%}/{h2['all']['exact_top3']:.2%}/{h2['all']['exact_top5']:.2%} | "
                f"cp1/3/5={h2['all']['compat_top1']:.2%}/{h2['all']['compat_top3']:.2%}/{h2['all']['compat_top5']:.2%} | "
                f"nexto={nx} added={ad}"
            )
            print(
                f"     regimes: ground_cp1={h3['regimes']['steady_ground']['compat_top1']:.2%} (n={h3['regimes']['steady_ground']['samples']}) "
                f"air/other_cp1={h3['regimes']['airborne_jumps_transitions']['compat_top1']:.2%} (n={h3['regimes']['airborne_jumps_transitions']['samples']})"
            )
            print(
                f"     ctrls: jump_on_F1={pc['jump_onset_f1']['f1']:.2%} (P={pc['jump_onset_f1']['precision']:.2%}/R={pc['jump_onset_f1']['recall']:.2%}) "
                f"jump_any_F1={pc['jump_any_f1']['f1']:.2%} | "
                f"boost_fuel={pc['boost_fuel_available_acc']:.2%} empty_on={pc['empty_tank_boost_on_rate']:.2%} | "
                f"thr_g={pc['throttle_ground_acc']:.2%} str_g={pc['steer_ground_acc']:.2%} hb_g_acc={pc['handbrake_ground_acc']:.2%} hb_g_F1={pc['handbrake_ground_f1']['f1']:.2%} | "
                f"air_p/y/r={pc['airborne_pitch_acc']:.2%}/{pc['airborne_yaw_acc']:.2%}/{pc['airborne_roll_acc']:.2%} (all3={pc['airborne_all_3_axes_acc']:.2%})"
            )

    print("\n================ TIER 4: BC-SHARD PRECISION STRESS TEST ================")
    for arm, st in d["tier4_bc_precision_stress"].items():
        print(f"  {arm}:")
        for h, modes in st.items():
            s = " | ".join(
                f"{m}: ex1={v['exact_top1']:.2%} cp1={v['compat_top1']:.2%} (g={v['ground_compat_top1']:.2%} air={v['other_compat_top1']:.2%})"
                for m, v in modes.items()
            )
            print(f"    {h}: {s}")


def run_error_forensics():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    arm1_ckpt = DATA_ROOT / "arms" / "arm1_transformer_ce" / "best_compat.pt"
    wrapper = ModelWrapper(arm1_ckpt, device, "arm1_transformer_ce")

    # 1. Counterfactual suite deep forensics
    suite_dir = DATA_ROOT / "counterfactual_suite"
    cf_eps = [np.load(p)["states"].astype(np.float32) for p in sorted((suite_dir / "episodes").glob("ep-*.npz"))]
    with np.load(suite_dir / "truth.npz") as tr:
        truth = {k: tr[k] for k in tr.files}

    ep_logits = wrapper.predict_episodes(cf_eps)
    N = len(truth["y_true"])
    sel_logits = np.stack([ep_logits[truth["episode_idx"][i]][truth["t"][i], truth["player"][i]] for i in range(N)])
    pred = sel_logits.argmax(axis=1)
    y = truth["y_true"].astype(np.int64)
    cond = truth["condition"].astype(np.int64)
    fit = truth["fit"].astype(bool)
    ends = truth["ends"]
    ref = truth["reference"]
    player = truth["player"]

    phys1 = fit[np.arange(N), pred]
    compat1 = MASKS[cond, y, pred]
    is_ground = (cond & 1) != 0
    is_empty = (cond & 2) != 0

    print("\n================ DEEP ERROR FORENSICS: ARM 1 (best_compat, ep=21) ================")
    # A. Explain the "airborne_other" gap between compat1 and phys1!
    air_alias = (~is_ground) & (~compat1) & phys1
    air_miss = (~is_ground) & (~phys1)
    print(f"\n[A] Counterfactual 'airborne_other' (n={(~is_ground).sum()}):")
    print(f"    Exact match:              {int(((~is_ground) & (pred == y)).sum()):4d} ({((~is_ground) & (pred == y)).sum() / (~is_ground).sum():.1%})")
    print(f"    Two-rule inactive only:   {int(((~is_ground) & (pred != y) & compat1).sum()):4d} ({((~is_ground) & (pred != y) & compat1).sum() / (~is_ground).sum():.1%})")
    print(f"    Other same-physics alias: {int(air_alias.sum()):4d} ({air_alias.sum() / (~is_ground).sum():.1%})  <-- counts as WRONG in 2-rule proxy, yet 100% IDENTICAL RocketSim physics!")
    print(f"    TRUE physics miss:        {int(air_miss.sum()):4d} ({air_miss.sum() / (~is_ground).sum():.1%})")

    if air_alias.any():
        diff_alias = TABLE[y[air_alias]] != TABLE[pred[air_alias]]
        print("    Which controls differed in those airborne same-physics aliases?")
        for j, name in enumerate(CONTROL_FIELDS):
            cnt = int(diff_alias[:, j].sum())
            only = int((diff_alias[:, j] & (diff_alias.sum(axis=1) == 1)).sum())
            print(f"      {name:10s}: {cnt:3d} ({cnt / air_alias.sum():5.1%}) | sole diff: {only:3d}")

    # B. Dissect ALL true 1-step physics misses (66/1,378)
    misses = np.flatnonzero(~phys1)
    print(f"\n[B] All {len(misses)} / {N} ({len(misses)/N:.2%}) TRUE 1-step physics misses:")
    print(f"    Ground misses: {int(is_ground[misses].sum())} / {int(is_ground.sum())} ({is_ground[misses].sum()/is_ground.sum():.2%})")
    print(f"    Airborne/other misses: {int((~is_ground[misses]).sum())} / {int((~is_ground).sum())} ({(~is_ground[misses]).sum()/(~is_ground).sum():.2%})")
    print(f"    Single-fit misses: {int((fit.sum(axis=1)[misses] == 1).sum())} / {int((fit.sum(axis=1) == 1).sum())}")

    pos_err, vel_err, ang_err = [], [], []
    for i in misses:
        off = 9 + 16 * int(player[i])
        d = ends[i, pred[i]] - ref[i]
        pos_err.append(float(np.linalg.norm(d[off : off + 3])))
        vel_err.append(float(np.linalg.norm(d[off + 3 : off + 6])))
        ang_err.append(float(np.linalg.norm(d[off + 6 : off + 9])))
    pos_err, vel_err, ang_err = np.array(pos_err), np.array(vel_err), np.array(ang_err)
    print(f"    Severity distribution across {len(misses)} misses:")
    print(f"      pos <= 0.1 uu (micro):  {int((pos_err <= 0.1).sum()):3d} | 0.1-1 uu: {int(((pos_err > 0.1) & (pos_err <= 1.0)).sum()):3d} | 1-5 uu: {int(((pos_err > 1.0) & (pos_err <= 5.0)).sum()):3d} | >5 uu: {int((pos_err > 5.0).sum()):3d}")
    print(f"      vel <= 1 uu/s:          {int((vel_err <= 1.0).sum()):3d} | 1-10 uu/s: {int(((vel_err > 1.0) & (vel_err <= 10.0)).sum()):3d} | 10-50 uu/s: {int(((vel_err > 10.0) & (vel_err <= 50.0)).sum()):3d} | >50 uu/s: {int((vel_err > 50.0).sum()):3d}")
    print(f"      ang <= 0.05 rad/s:      {int((ang_err <= 0.05).sum()):3d} | 0.05-0.3: {int(((ang_err > 0.05) & (ang_err <= 0.3)).sum()):3d} | >0.3 rad/s: {int((ang_err > 0.3).sum()):3d}")

    for reg_name, reg_idx in (("Ground misses", misses[is_ground[misses]]), ("Airborne/other misses", misses[~is_ground[misses]])):
        if len(reg_idx) == 0:
            continue
        diff_m = TABLE[y[reg_idx]] != TABLE[pred[reg_idx]]
        if "Ground" in reg_name:
            diff_m[:, 2:5] = False
        diff_m[is_empty[reg_idx], 6] = False
        print(f"    Control mismatches in {reg_name} (n={len(reg_idx)}):")
        for j, name in enumerate(CONTROL_FIELDS):
            cnt = int(diff_m[:, j].sum())
            only = int((diff_m[:, j] & (diff_m.sum(axis=1) == 1)).sum())
            if cnt:
                print(f"      {name:10s}: {cnt:3d} ({cnt/len(reg_idx):5.1%}) | sole diff: {only:3d}")

    # C. Sub-regime breakdown on val_swap45 (23,102 labels)
    meta, paths = collection(DATA_ROOT / "val_swap45")
    raws, labels_l, gs_l, es_l = [], [], [], []
    for p in paths:
        with np.load(p) as ep:
            raws.append(ep["states"].astype(np.float32))
            labels_l.append(ep["labels"].astype(np.int64))
            gs_l.append(ep["grounded_throughout"].astype(bool))
            es_l.append(ep["empty_boost_throughout"].astype(bool))
    logits_l = wrapper.predict_episodes(raws)

    # Categorize every transition into detailed physics sub-regimes
    sub_cats = []
    sub_exact = []
    sub_compat = []
    sub_diff_ctrl = []
    for raw, yl, gl, el, zl in zip(raws, labels_l, gs_l, es_l, logits_l, strict=True):
        pl = zl.argmax(axis=-1)
        T = len(yl)
        # Ball touch spike
        bv = raw[:, 3:6]
        bdv = np.linalg.norm((bv[1:] - bv[:-1]) - np.array([0, 0, -650.0 / 15.0], dtype=np.float32), axis=1)
        bp = raw[:, 0:3]
        for p in range(2):
            off = 9 + 16 * p
            cp = raw[:, off : off + 3]
            cu = raw[:, off + 12 : off + 15]
            d_ball = np.minimum(np.linalg.norm(bp[:-1] - cp[:-1], axis=1), np.linalg.norm(bp[1:] - cp[1:], axis=1))
            ball_touch = (d_ball < 220.0) & (bdv > 80.0)
            y_p = yl[:, p]
            p_p = pl[:, p]
            g_th = gl[:, p]
            e_th = el[:, p]
            j_true = TABLE[y_p, 5] > 0
            g_only = g_th & (~j_true)
            fl = g_only.astype(np.int64) + 2 * e_th.astype(np.int64)
            ex = p_p == y_p
            cp_ok = MASKS[fl, y_p, p_p]
            on_wall_ceil = (cp[:-1, 2] > 100.0) & (np.abs(cu[:-1, 2]) < 0.7)
            high_air = (cp[:-1, 2] > 120.0) & (~g_th)

            for t in range(T):
                if ball_touch[t]:
                    cat = "ball_touch_interval"
                elif g_only[t] and on_wall_ceil[t]:
                    cat = "steady_wall_or_ceiling"
                elif g_only[t]:
                    cat = "steady_floor_ground"
                elif j_true[t] and g_th[t]:
                    cat = "jump_on_ground"
                elif j_true[t]:
                    cat = "jump_or_flip_in_air"
                elif high_air[t]:
                    cat = "free_flight_no_jump"
                else:
                    cat = "low_air_or_landing_transition"
                sub_cats.append(cat)
                sub_exact.append(bool(ex[t]))
                sub_compat.append(bool(cp_ok[t]))
                dm = TABLE[y_p[t]] != TABLE[p_p[t]]
                if g_only[t]:
                    dm[2:5] = False
                if e_th[t]:
                    dm[6] = False
                sub_diff_ctrl.append(dm)

    sub_cats = np.array(sub_cats)
    sub_exact = np.array(sub_exact)
    sub_compat = np.array(sub_compat)
    sub_diff_ctrl = np.stack(sub_diff_ctrl)
    print("\n[C] Detailed Physics Sub-Regime Breakdown on val_swap45 (23,102 labels):")
    for cat in (
        "steady_floor_ground",
        "steady_wall_or_ceiling",
        "jump_on_ground",
        "jump_or_flip_in_air",
        "free_flight_no_jump",
        "low_air_or_landing_transition",
        "ball_touch_interval",
    ):
        ix = sub_cats == cat
        if not ix.any():
            continue
        miss_ix = ix & (~sub_compat)
        top_ctrl = ""
        if miss_ix.any():
            counts = sub_diff_ctrl[miss_ix].sum(axis=0)
            order = np.argsort(-counts)[:3]
            top_ctrl = ", ".join(f"{CONTROL_FIELDS[j]}:{int(counts[j])}" for j in order if counts[j] > 0)
        print(
            f"  {cat:30s} n={int(ix.sum()):5d} ({ix.mean():5.1%}) | "
            f"ex1={sub_exact[ix].mean():6.2%} cp1={sub_compat[ix].mean():6.2%} | "
            f"2-rule misses={int(miss_ix.sum()):4d} | top miss ctrls: [{top_ctrl}]"
        )


if __name__ == "__main__":
    print_4tier_tables()
    run_error_forensics()
