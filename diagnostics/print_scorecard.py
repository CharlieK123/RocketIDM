"""Print concise comparison tables from diagnostics/results/gpu_3060_experiment.json."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PATH = ROOT / "diagnostics" / "results" / "gpu_3060_experiment.json"


def main():
    d = json.loads(PATH.read_text())
    arms = (
        "arm1_transformer_ce",
        "arm2_transformer_equiv",
        "arm5_b2_robust_ce",
        "arm4_legacy_raw_world",
    )

    print("=== TIER 1 CLEAN (N=1,378 screened counterfactuals, 180 rollout anchors) ===")
    for k in arms:
        a = d["arms"][k]
        t1 = a["tier1"]
        cf = t1["counterfactual_1step"]
        rd = t1["multistep_rollout_drift"]
        print(
            f"{k:24s} ep={a['epoch']:3d} | "
            f"phys1={cf['all']['physics_match_top1']:.2%} "
            f"(nat={cf['native']['physics_match_top1']:.2%} s45={cf['swap45']['physics_match_top1']:.2%} "
            f"g={cf['ground']['physics_match_top1']:.2%} air={cf['airborne_other']['physics_match_top1']:.2%}) | "
            f"sf={cf['single_fit']['exact_top1']:.2%} | mf={cf['multi_fit']['exact_top1']:.2%} (bayes={cf['multi_fit']['bayes_mode_exact']:.2%}) | "
            f"r5 p90={rd['all']['step5_pos_p90_uu']:.2f}uu (<=5:{rd['all']['step5_under_5uu_rate']:.1%}) | "
            f"r10 p90={rd['all']['step10_pos_p90_uu']:.2f}uu (<=20:{rd['all']['step10_under_20uu_rate']:.1%}) "
            f"[g={rd['ground']['step10_pos_p90_uu']:.2f} air={rd['airborne']['step10_pos_p90_uu']:.2f}]"
        )

    print("\n=== TIER 1 CONFIDENCE-COVERAGE (PHYSICS MATCH, CLEAN) ===")
    for k in arms:
        cc = d["arms"][k]["tier1"]["confidence_coverage_physics"]
        print(f"  {k}:")
        for reg in ("all", "ground", "airborne_other"):
            parts = []
            for cut, v in cc[reg].items():
                if v["samples"]:
                    parts.append(f"p>={cut}: cov={v['coverage']:.1%} phys={v['physics_match_top1']:.2%} ex1={v['exact_top1']:.2%}")
            print(f"    {reg:14s}: " + " | ".join(parts))

    print("\n=== TIER 2 & 3 CLEAN HOLDOUTS ===")
    for k in arms:
        a = d["arms"][k]
        for h in ("val_native", "val_swap20", "val_swap45"):
            h2 = a["holdouts"][h]["tier2"]
            h3 = a["holdouts"][h]["tier3"]
            pc = h3["per_control"]
            nx = f"{h2['nexto']['exact_top1']:.2%}/{h2['nexto']['compat_top1']:.2%}" if h2["nexto"]["samples"] else "n/a"
            ad = f"{h2['added']['exact_top1']:.2%}/{h2['added']['compat_top1']:.2%}" if h2["added"]["samples"] else "n/a"
            print(
                f"{k:24s} {h:10s} | ex1/3/5={h2['all']['exact_top1']:.2%}/{h2['all']['exact_top3']:.2%}/{h2['all']['exact_top5']:.2%} "
                f"| cp1/3/5={h2['all']['compat_top1']:.2%}/{h2['all']['compat_top3']:.2%}/{h2['all']['compat_top5']:.2%} "
                f"| g={h3['regimes']['steady_ground']['compat_top1']:.2%} air={h3['regimes']['airborne_jumps_transitions']['compat_top1']:.2%} "
                f"| nx={nx} ad={ad}"
            )
            print(
                f"   ctrls: jmpF1={pc['jump_onset_f1']['f1']:.2%} boostF={pc['boost_fuel_available_acc']:.2%} "
                f"empOn={pc['empty_tank_boost_on_rate']:.2%} thrG={pc['throttle_ground_acc']:.2%} "
                f"strG={pc['steer_ground_acc']:.2%} hbF1={pc['handbrake_ground_f1']['f1']:.2%} "
                f"airP/Y/R={pc['airborne_pitch_acc']:.2%}/{pc['airborne_yaw_acc']:.2%}/{pc['airborne_roll_acc']:.2%}"
            )

    print("\n=== TIER 4: EXACT BACKBLAZE (b2_carball_f16) & PRECISION STRESS ===")
    for k in arms:
        st = d["tier4_bc_precision_stress"][k]
        print(f"\n[{k}]")
        for h in ("val_swap45", "val_native"):
            parts = [
                f"{m}: ex1={v['exact_top1']:.2%} cp1={v['compat_top1']:.2%} (g={v['ground_compat_top1']:.2%} air={v['other_compat_top1']:.2%})"
                for m, v in st[h].items()
            ]
            print(f"  {h:10s}: " + " | ".join(parts))
        if "counterfactual_b2_carball_f16" in st:
            b = st["counterfactual_b2_carball_f16"]
            ra, rg, rair = b["rollout_all"], b["rollout_ground"], b["rollout_airborne"]
            print(
                f"  CF B2_CARBALL_F16: phys1={b['all_physics_match']:.2%} "
                f"(g={b['ground_physics_match']:.2%} air={b['airborne_physics_match']:.2%}) | "
                f"single_fit={b['single_fit_exact']:.2%} | "
                f"r5 med/p90={ra['step5_pos_median_uu']:.2f}/{ra['step5_pos_p90_uu']:.2f}uu (<=5:{ra['step5_under_5uu_rate']:.1%}) | "
                f"r10 med/p90={ra['step10_pos_median_uu']:.2f}/{ra['step10_pos_p90_uu']:.2f}uu (<=20:{ra['step10_under_20uu_rate']:.1%}) "
                f"[g p90={rg['step10_pos_p90_uu']:.2f}uu air p90={rair['step10_pos_p90_uu']:.2f}uu]"
            )


if __name__ == "__main__":
    main()
