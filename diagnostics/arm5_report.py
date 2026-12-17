"""Print complete Arm 5 accuracy and multi-step drift numbers (clean & Backblaze b2_carball_f16)."""

from __future__ import annotations

import json
from pathlib import Path
import pickle

import numpy as np
import torch

from actions import CONTROL_FIELDS, read_table
from diagnostics.counterfactual_diagnostics import replay
from diagnostics.gpu_counterfactual import restore_arena_into
from diagnostics.gpu_eval import ModelWrapper, evaluate_holdout_tier2_tier3
from diagnostics.gpu_features import round_states_for_bc_test
from idm import collection
from simulation import RocketSimEngine, reset

ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = ROOT / "runs" / "gpu_3060"
EXP_JSON = ROOT / "diagnostics" / "results" / "gpu_3060_experiment.json"
_, TABLE = read_table(ROOT / "actions_279.csv")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d = json.loads(EXP_JSON.read_text())
    a5 = d["arms"]["arm5_b2_robust_ce"]
    s5 = d["tier4_bc_precision_stress"]["arm5_b2_robust_ce"]

    print("=== ARM 5 SAVED TIER 1-3 METRICS (CLEAN) ===")
    cf = a5["tier1"]["counterfactual_1step"]
    for k in ("all", "native", "swap45", "single_fit", "multi_fit", "ground", "airborne_other", "nexto", "added"):
        r = cf[k]
        ms = r["miss_severity"]
        print(
            f"  {k:14s} n={r['n']:4d} | phys1/3/5={r['physics_match_top1']:.2%}/{r['physics_match_top3']:.2%}/{r['physics_match_top5']:.2%} "
            f"| ex1={r['exact_top1']:.2%} cp1={r['compat_top1']:.2%} "
            f"| [ex={r['share_exact']:.1%} 2rule={r['share_inactive_only_diff']:.1%} alias={r['share_other_same_physics']:.1%} miss={r['share_physics_miss']:.1%}] "
            f"| miss_pos={ms['car_pos_median_uu']:.2f}/{ms['car_pos_p90_uu']:.2f}uu vel={ms['car_vel_median_uus']:.1f}/{ms['car_vel_p90_uus']:.1f}"
        )

    wrapper = ModelWrapper(DATA_ROOT / "arms" / "arm5_b2_robust_ce" / "best_compat.pt", device, "arm5")

    # Per-control accuracy under exact Backblaze b2_carball_f16 on val_swap45 and val_native
    print("\n=== ARM 5 PER-CONTROL ACCURACY UNDER EXACT BACKBLAZE b2_carball_f16 ===")
    for hname in ("val_swap45", "val_native"):
        meta, paths = collection(DATA_ROOT / hname)
        raws, labels, gs, es = [], [], [], []
        for p in paths:
            with np.load(p) as ep:
                raws.append(ep["states"].astype(np.float32))
                labels.append(ep["labels"].astype(np.int64))
                gs.append(ep["grounded_throughout"].astype(bool))
                es.append(ep["empty_boost_throughout"].astype(bool))
        zl = wrapper.predict_episodes(raws, rounding_mode="b2_carball_f16")
        res = evaluate_holdout_tier2_tier3(zl, labels, gs, es, meta["nexto_to_bin"])
        t2, t3 = res["tier2"], res["tier3"]
        pc = t3["per_control"]
        print(
            f"  {hname:10s} | ex1/3/5={t2['all']['exact_top1']:.2%}/{t2['all']['exact_top3']:.2%}/{t2['all']['exact_top5']:.2%} "
            f"| cp1/3/5={t2['all']['compat_top1']:.2%}/{t2['all']['compat_top3']:.2%}/{t2['all']['compat_top5']:.2%} "
            f"| g={t3['regimes']['steady_ground']['compat_top1']:.2%} air={t3['regimes']['airborne_jumps_transitions']['compat_top1']:.2%}"
        )
        print(
            f"     ctrls: jmpOnF1={pc['jump_onset_f1']['f1']:.2%} (P={pc['jump_onset_f1']['precision']:.2%}/R={pc['jump_onset_f1']['recall']:.2%}) "
            f"| boostFuel={pc['boost_fuel_available_acc']:.2%} emptyOn={pc['empty_tank_boost_on_rate']:.2%} "
            f"| thrG={pc['throttle_ground_acc']:.2%} strG={pc['steer_ground_acc']:.2%} hbG_acc={pc['handbrake_ground_acc']:.2%} hbG_F1={pc['handbrake_ground_f1']['f1']:.2%} "
            f"| airP/Y/R={pc['airborne_pitch_acc']:.2%}/{pc['airborne_yaw_acc']:.2%}/{pc['airborne_roll_acc']:.2%} (all3={pc['airborne_all_3_axes_acc']:.2%})"
        )

    # Step-by-step rollout drift (1..10) under BOTH Clean float32 and Backblaze b2_carball_f16
    suite_dir = DATA_ROOT / "counterfactual_suite"
    cf_eps = [np.load(p)["states"].astype(np.float32) for p in sorted((suite_dir / "episodes").glob("ep-*.npz"))]
    with (suite_dir / "rollout_anchors.pkl").open("rb") as f:
        anchors = pickle.load(f)

    eng = RocketSimEngine(rlbot_delay=False)
    reset(eng)
    arena = eng._arena.clone()
    eng.close()

    for mode_label, rmode in (("CLEAN float32", None), ("BACKBLAZE b2_carball_f16", "b2_carball_f16")):
        ep_logits = wrapper.predict_episodes(cf_eps, rounding_mode=rmode)
        H = 10
        pos_all = np.zeros((len(anchors), H), dtype=np.float32)
        vel_all = np.zeros((len(anchors), H), dtype=np.float32)
        ang_all = np.zeros((len(anchors), H), dtype=np.float32)
        ball_all = np.zeros((len(anchors), H), dtype=np.float32)
        is_air = np.array([bool(a["is_airborne"]) for a in anchors])
        is_s45 = np.array([a["cohort"] == 1 for a in anchors])

        for i, a in enumerate(anchors):
            e_id, t0, p = a["episode_idx"], a["t"], a["player"]
            pb = a["true_bins"].copy()
            for k in range(H):
                pb[k, p] = int(ep_logits[e_id][t0 + k, p].argmax())
            restore_arena_into(arena, a["arena_blob"])
            pt = replay(arena, pb, TABLE)
            tt = a["true_traj"]
            off = 9 + 16 * p
            pos_all[i] = np.linalg.norm(pt[:, off : off + 3] - tt[:, off : off + 3], axis=1)
            vel_all[i] = np.linalg.norm(pt[:, off + 3 : off + 6] - tt[:, off + 3 : off + 6], axis=1)
            dots = np.clip(np.sum(pt[:, off + 9 : off + 12] * tt[:, off + 9 : off + 12], axis=1), -1.0, 1.0)
            ang_all[i] = np.degrees(np.arccos(dots))
            ball_all[i] = np.linalg.norm(pt[:, 0:3] - tt[:, 0:3], axis=1)

        print(f"\n=== ARM 5 MULTI-STEP ROLLOUT DRIFT ({mode_label}, N=180 anchors) ===")
        for k in (0, 2, 4, 7, 9):
            pk, vk, ak = pos_all[:, k], vel_all[:, k], ang_all[:, k]
            print(
                f"  Step {k+1:2d} ({(k+1)/15:4.2f}s): pos med={np.median(pk):4.2f} p75={np.percentile(pk,75):4.2f} "
                f"p90={np.percentile(pk,90):5.2f} p95={np.percentile(pk,95):5.2f} max={pk.max():6.1f}uu | "
                f"vel p90={np.percentile(vk,90):5.1f} | head p90={np.percentile(ak,90):5.2f}deg | "
                f"<=1uu:{(pk<=1).mean():5.1%} <=5uu:{(pk<=5).mean():5.1%} <=20uu:{(pk<=20).mean():5.1%}"
            )
        for name, m in (("Ground (90)", ~is_air), ("Airborne (90)", is_air), ("Native (90)", ~is_s45), ("Swap45 (90)", is_s45)):
            p5, p10 = pos_all[m, 4], pos_all[m, 9]
            v10, a10, b10 = vel_all[m, 9], ang_all[m, 9], ball_all[m, 9]
            print(
                f"  {name:14s}: 5-step p90={np.percentile(p5,90):5.2f}uu (<=5:{(p5<=5).mean():5.1%}) | "
                f"10-step med={np.median(p10):4.2f} p90={np.percentile(p10,90):5.2f} p95={np.percentile(p10,95):5.2f} max={p10.max():5.1f}uu "
                f"(<=1:{(p10<=1).mean():5.1%} <=5:{(p10<=5).mean():5.1%} <=20:{(p10<=20).mean():5.1%}) | "
                f"head p90={np.percentile(a10,90):5.2f}deg | ball p90={np.percentile(b10,90):5.2f}uu"
            )


if __name__ == "__main__":
    main()
