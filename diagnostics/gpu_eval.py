"""Mandatory 4-Tier Evaluation Scorecard for the RTX 3060 GPU IDM Experiment.

Evaluates every arm (Arms 1-3 GPU models + Arm 4 Legacy Raw-World desktop
checkpoint) on identical holdouts, the fixed Counterfactual Physics Truth Suite
(>=1,000 screened decisions), 5-10-step RocketSim rollout anchors, and the
BC-shard float16/position-rounding precision stress test.

Saves complete JSON results to diagnostics/results/gpu_3060_experiment.json.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import pickle
from time import perf_counter

import numpy as np
import torch
from torch import nn

from actions import CONTROL_FIELDS, N_CLASSES, read_table, table_fingerprint
from diagnostics.counterfactual_diagnostics import replay
from diagnostics.gpu_counterfactual import restore_arena_into
from diagnostics.gpu_features import extract_features, round_states_for_bc_test
from diagnostics.gpu_models import build_model
from idm import InverseDynamics, action_equivalence_masks, collection, viewpoints
from simulation import RocketSimEngine, reset

ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = ROOT / "runs" / "gpu_3060"
OUT_JSON = ROOT / "diagnostics" / "results" / "gpu_3060_experiment.json"
LEGACY_CKPT = ROOT / "runs" / "desktop-context15-width64-layers2-100ep-compiled" / "idm.pt"

_, TABLE = read_table(ROOT / "actions_279.csv")
FINGERPRINT = table_fingerprint(TABLE)
MASKS = action_equivalence_masks(TABLE)


class ModelWrapper:
    """Unified inference interface for both new GPU arms and legacy idm.InverseDynamics."""

    def __init__(self, ckpt_path: Path, device: torch.device, label: str):
        self.ckpt_path = ckpt_path
        self.device = device
        self.label = label
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        assert ck["table_sha256"] == FINGERPRINT, f"Fingerprint mismatch in {ckpt_path}"
        assert ck["ticks_per_decision"] == 8

        if "arch" in ck:
            self.is_legacy = False
            self.arch = ck["arch"]
            self.preset = ck["preset"]
            self.before = int(ck["before"])
            self.after = int(ck["after"])
            self.loss_kind = ck["loss_kind"]
            self.epoch = int(ck["epoch"])
            kwargs = dict(width=int(ck["width"]), dropout=float(ck.get("dropout", 0.1)))
            if self.arch == "transformer":
                kwargs.update(layers=int(ck["layers"]), heads=int(ck["heads"]))
            self.model = build_model(self.arch, int(ck["in_dim"]), self.before, self.after, **kwargs)
            self.model.load_state_dict(ck["model"])
        else:
            self.is_legacy = True
            self.arch = "legacy_raw_world_transformer"
            self.preset = "raw_world_41"
            self.before = int(ck["before"])
            self.after = int(ck["after"])
            self.loss_kind = "ce_weighted_0.5"
            self.epoch = int(ck["epoch"])
            self.model = InverseDynamics(self.before, self.after, int(ck.get("width", 64)), int(ck.get("layers", 2)))
            self.model.load_state_dict(ck["model"])

        self.model.to(device).eval()
        self.parameters = sum(p.numel() for p in self.model.parameters())

    @torch.inference_mode()
    def predict_episodes(
        self,
        raw_episodes: list[np.ndarray],
        batch_size: int = 2048,
        rounding_mode: str | None = None,
    ) -> list[np.ndarray]:
        """Return list of logits arrays [T, 2, 279] (float32 numpy) for each episode."""
        results = []
        if self.is_legacy:
            offsets = np.arange(-self.before, self.after + 2, dtype=np.int32)
            for raw in raw_episodes:
                st = round_states_for_bc_test(raw, rounding_mode) if rounding_mode else raw
                vp = viewpoints(st).astype(np.float32)  # [T+1, 2, 41]
                T = len(raw) - 1
                steps = np.arange(T, dtype=np.int32)[:, None] + offsets[None, :]  # [T, W]
                oob = (steps < 0) | (steps >= len(vp))
                clipped = np.clip(steps, 0, len(vp) - 1)
                # Build [T, 2, W, 41]
                win = np.zeros((T, 2, len(offsets), 41), dtype=np.float32)
                for p in (0, 1):
                    w_p = vp[clipped, p]
                    w_p[oob] = 0.0
                    win[:, p] = w_p
                pad = np.repeat(oob[:, None, :], 2, axis=1)
                flat_x = torch.from_numpy(win.reshape(2 * T, len(offsets), 41))
                flat_p = torch.from_numpy(pad.reshape(2 * T, len(offsets)))
                outs = []
                for s in range(0, 2 * T, batch_size):
                    xb = flat_x[s : s + batch_size].to(self.device)
                    pb = flat_p[s : s + batch_size].to(self.device)
                    outs.append(self.model(xb, pb).float().cpu().numpy())
                results.append(np.concatenate(outs, axis=0).reshape(T, 2, N_CLASSES))
        else:
            offsets = np.arange(-self.before, self.after + 1, dtype=np.int32)

            def _featurize(raw: np.ndarray) -> np.ndarray:
                st = round_states_for_bc_test(raw, rounding_mode) if rounding_mode else raw
                return extract_features(st, self.preset)

            with ThreadPoolExecutor(max_workers=8) as pool:
                ep_feats = list(pool.map(_featurize, raw_episodes))

            # Pack all episodes into one flat GPU call batch for speed
            total_rows = sum(f.shape[0] * 2 for f in ep_feats)
            D = ep_feats[0].shape[-1]
            W = len(offsets)
            feats_flat = np.zeros((total_rows + 1, D), dtype=np.float32)
            win_idx = np.zeros((total_rows, W), dtype=np.int32)
            pad_mask = np.zeros((total_rows, W), dtype=bool)
            sizes = []
            cursor = 0
            for f in ep_feats:
                T = f.shape[0]
                n = 2 * T
                base = cursor + 1
                feats_flat[base : base + n] = f.reshape(n, D)
                steps = np.arange(T, dtype=np.int32)[:, None] + offsets[None, :]
                oob = (steps < 0) | (steps >= T)
                clipped = np.clip(steps, 0, T - 1)
                for p in (0, 1):
                    rids = np.where(oob, 0, base + 2 * clipped + p)
                    win_idx[cursor + p : cursor + n : 2] = rids
                    pad_mask[cursor + p : cursor + n : 2] = oob
                sizes.append(T)
                cursor += n

            feats_t = torch.from_numpy(feats_flat).to(self.device)
            win_t = torch.from_numpy(win_idx).to(self.device)
            pad_t = torch.from_numpy(pad_mask).to(self.device)
            outs = []
            for s in range(0, total_rows, batch_size):
                xb = feats_t[win_t[s : s + batch_size]]
                pb = pad_t[s : s + batch_size]
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                    z = self.model(xb, pb)
                outs.append(z.float().cpu().numpy())
            all_logits = np.concatenate(outs, axis=0)
            pos = 0
            for T in sizes:
                results.append(all_logits[pos : pos + 2 * T].reshape(T, 2, N_CLASSES))
                pos += 2 * T
        return results


def _softmax_max_prob(logits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (argmax_id, max_prob) over last axis."""
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    probs = exp / exp.sum(axis=-1, keepdims=True)
    pred = logits.argmax(axis=-1)
    conf = probs[np.arange(len(logits)), pred]
    return pred, conf


def _topk_indices(logits: np.ndarray, k: int = 5) -> np.ndarray:
    part = np.argpartition(-logits, k - 1, axis=-1)[:, :k]
    rows = np.arange(len(logits))[:, None]
    order = np.argsort(-logits[rows, part], axis=-1)
    return part[rows, order]


def _f1(tp: int, fp: int, fn: int) -> dict:
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return dict(tp=int(tp), fp=int(fp), fn=int(fn), precision=float(prec), recall=float(rec), f1=float(f1))


def evaluate_holdout_tier2_tier3(
    ep_logits: list[np.ndarray],
    ep_labels: list[np.ndarray],
    ep_ground_th: list[np.ndarray],
    ep_empty_th: list[np.ndarray],
    nexto_ids: list[int],
) -> dict:
    logits = np.concatenate([z.reshape(-1, N_CLASSES) for z in ep_logits], axis=0)
    y = np.concatenate([l.reshape(-1) for l in ep_labels], axis=0).astype(np.int64)
    g_th = np.concatenate([g.reshape(-1) for g in ep_ground_th], axis=0)
    empty = np.concatenate([e.reshape(-1) for e in ep_empty_th], axis=0)
    ground_only = g_th & (TABLE[y, 5] == 0)
    flags = ground_only.astype(np.int64) + 2 * empty.astype(np.int64)

    # Compute jump onset across episode boundaries properly
    jump_onsets_true = []
    jump_onsets_pred = []
    for zl, yl in zip(ep_logits, ep_labels, strict=True):
        pl = zl.argmax(axis=-1)
        jt = TABLE[yl, 5] > 0
        jp = TABLE[pl, 5] > 0
        jt_on = jt.copy()
        jp_on = jp.copy()
        if len(yl) > 1:
            jt_on[1:] &= ~jt[:-1]
            jp_on[1:] &= ~jp[:-1]
        jump_onsets_true.append(jt_on.reshape(-1))
        jump_onsets_pred.append(jp_on.reshape(-1))
    jt_onset = np.concatenate(jump_onsets_true)
    jp_onset = np.concatenate(jump_onsets_pred)

    # Losses
    lse = np.log(np.exp(logits - logits.max(axis=1, keepdims=True)).sum(axis=1)) + logits.max(axis=1)
    ce_loss = float((lse - logits[np.arange(len(y)), y]).mean())
    compat_all_mask = MASKS[flags, y]
    masked = np.where(compat_all_mask, logits, -1e30)
    m_max = masked.max(axis=1, keepdims=True)
    eq_lse = np.log(np.exp(masked - m_max).sum(axis=1)) + m_max[:, 0]
    eq_loss = float((lse - eq_lse).mean())

    top5 = _topk_indices(logits, 5)
    pred, conf = _softmax_max_prob(logits)
    exact = top5 == y[:, None]
    compat = MASKS[flags[:, None], y[:, None], top5]
    is_nexto = np.isin(y, nexto_ids)
    is_added = ~is_nexto

    def _subset_metrics(ix: np.ndarray) -> dict:
        n = int(ix.sum())
        if n == 0:
            return {"samples": 0}
        return {
            "samples": n,
            "exact_top1": float(exact[ix, 0].mean()),
            "exact_top3": float(exact[ix, :3].any(axis=1).mean()),
            "exact_top5": float(exact[ix].any(axis=1).mean()),
            "compat_top1": float(compat[ix, 0].mean()),
            "compat_top3": float(compat[ix, :3].any(axis=1).mean()),
            "compat_top5": float(compat[ix].any(axis=1).mean()),
        }

    tier2 = {
        "ce_loss": ce_loss,
        "eq_loss": eq_loss,
        "all": _subset_metrics(np.ones(len(y), dtype=bool)),
        "nexto": _subset_metrics(is_nexto),
        "added": _subset_metrics(is_added),
    }

    # Tier 3: Regime & Per-Control Breakdown
    true_ctrl = TABLE[y]
    pred_ctrl = TABLE[pred]
    is_g = ground_only
    is_o = ~ground_only
    has_fuel = ~empty

    def _ctrl_acc(col: int, mask: np.ndarray) -> float | None:
        return float((true_ctrl[mask, col] == pred_ctrl[mask, col]).mean()) if mask.any() else None

    tp_jo = int((jt_onset & jp_onset).sum())
    fp_jo = int((~jt_onset & jp_onset).sum())
    fn_jo = int((jt_onset & ~jp_onset).sum())

    jt_all = true_ctrl[:, 5] > 0
    jp_all = pred_ctrl[:, 5] > 0
    ht_g = true_ctrl[is_g, 7] > 0
    hp_g = pred_ctrl[is_g, 7] > 0

    tier3 = {
        "regimes": {
            "steady_ground": _subset_metrics(is_g),
            "airborne_jumps_transitions": _subset_metrics(is_o),
        },
        "per_control": {
            "jump_onset_f1": _f1(tp_jo, fp_jo, fn_jo),
            "jump_any_f1": _f1(
                int((jt_all & jp_all).sum()),
                int((~jt_all & jp_all).sum()),
                int((jt_all & ~jp_all).sum()),
            ),
            "boost_fuel_available_acc": _ctrl_acc(6, has_fuel),
            "boost_fuel_available_n": int(has_fuel.sum()),
            "empty_tank_boost_on_rate": float((pred_ctrl[empty, 6] > 0).mean()) if empty.any() else None,
            "empty_tank_n": int(empty.sum()),
            "throttle_all_acc": _ctrl_acc(0, np.ones(len(y), dtype=bool)),
            "throttle_ground_acc": _ctrl_acc(0, is_g),
            "steer_all_acc": _ctrl_acc(1, np.ones(len(y), dtype=bool)),
            "steer_ground_acc": _ctrl_acc(1, is_g),
            "handbrake_all_acc": _ctrl_acc(7, np.ones(len(y), dtype=bool)),
            "handbrake_ground_acc": _ctrl_acc(7, is_g),
            "handbrake_ground_f1": _f1(
                int((ht_g & hp_g).sum()),
                int((~ht_g & hp_g).sum()),
                int((ht_g & ~hp_g).sum()),
            ),
            "airborne_pitch_acc": _ctrl_acc(2, is_o),
            "airborne_yaw_acc": _ctrl_acc(3, is_o),
            "airborne_roll_acc": _ctrl_acc(4, is_o),
            "airborne_all_3_axes_acc": float(np.all(true_ctrl[is_o, 2:5] == pred_ctrl[is_o, 2:5], axis=1).mean())
            if is_o.any()
            else None,
        },
        "confidence_coverage": {},
    }

    for rname, rmask in (("all", np.ones(len(y), dtype=bool)), ("ground", is_g), ("airborne_other", is_o)):
        curve = {}
        rn = int(rmask.sum())
        for cut in (0.50, 0.70, 0.90):
            sel = rmask & (conf >= cut)
            sn = int(sel.sum())
            curve[f"{cut:.2f}"] = {
                "coverage": float(sn / rn) if rn else 0.0,
                "samples": sn,
                "exact_top1": float(exact[sel, 0].mean()) if sn else None,
                "compat_top1": float(compat[sel, 0].mean()) if sn else None,
            }
        tier3["confidence_coverage"][rname] = curve

    return {"tier2": tier2, "tier3": tier3}


def evaluate_counterfactual_tier1(
    wrapper: ModelWrapper,
    suite_dir: Path,
    cf_episodes: list[np.ndarray],
    truth: dict[str, np.ndarray],
    rollout_anchors: list[dict],
) -> dict:
    # Predict logits for all 60 counterfactual suite episodes
    ep_logits = wrapper.predict_episodes(cf_episodes)

    ep_idx = truth["episode_idx"]
    cohort = truth["cohort"]
    t_arr = truth["t"]
    player = truth["player"]
    y_true = truth["y_true"].astype(np.int64)
    cond = truth["condition"].astype(np.int64)
    is_added = truth["is_added"].astype(bool)
    fit = truth["fit"].astype(bool)
    ends = truth["ends"]
    ref = truth["reference"]
    prior = truth["prior"]

    N = len(y_true)
    sel_logits = np.stack([ep_logits[ep_idx[i]][t_arr[i], player[i]] for i in range(N)], axis=0)
    pred, conf = _softmax_max_prob(sel_logits)
    top5 = _topk_indices(sel_logits, 5)

    exact1 = pred == y_true
    compat1 = MASKS[cond, y_true, pred]
    phys1 = fit[np.arange(N), pred]
    phys3 = np.any(fit[np.arange(N)[:, None], top5[:, :3]], axis=1)
    phys5 = np.any(fit[np.arange(N)[:, None], top5], axis=1)
    fit_counts = fit.sum(axis=1)
    single_fit = fit_counts == 1
    multi_fit = fit_counts > 1
    is_ground = (cond & 1) != 0

    # One-step Bayes posterior over fit[279]
    post = fit * prior
    post_sum = post.sum(axis=1, keepdims=True)
    valid_bayes = post_sum[:, 0] > 0
    post_norm = np.divide(post, np.where(post_sum > 0, post_sum, 1.0))
    bayes_mode = post_norm.argmax(axis=1)
    bayes_mode_correct = bayes_mode == y_true
    bayes_expected = post_norm.max(axis=1)

    # Physics-miss severity from saved ends[N, 279, 41] vs ref[N, 41]
    pred_end = ends[np.arange(N), pred]
    diff = pred_end - ref
    car_pos_err = np.empty(N, dtype=np.float32)
    car_vel_err = np.empty(N, dtype=np.float32)
    car_ang_err = np.empty(N, dtype=np.float32)
    ball_pos_err = np.linalg.norm(diff[:, 0:3], axis=1)
    for i in range(N):
        off = 9 + 16 * int(player[i])
        car_pos_err[i] = np.linalg.norm(diff[i, off : off + 3])
        car_vel_err[i] = np.linalg.norm(diff[i, off + 3 : off + 6])
        car_ang_err[i] = np.linalg.norm(diff[i, off + 6 : off + 9])

    def _summarize(ix: np.ndarray) -> dict:
        n = int(ix.sum())
        if n == 0:
            return {"n": 0}
        misses = ix & (~phys1)
        n_miss = int(misses.sum())
        vb = ix & valid_bayes
        return {
            "n": n,
            "physics_match_top1": float(phys1[ix].mean()),
            "physics_match_top3": float(phys3[ix].mean()),
            "physics_match_top5": float(phys5[ix].mean()),
            "exact_top1": float(exact1[ix].mean()),
            "compat_top1": float(compat1[ix].mean()),
            "share_exact": float(exact1[ix].mean()),
            "share_inactive_only_diff": float((~exact1[ix] & compat1[ix]).mean()),
            "share_other_same_physics": float((~compat1[ix] & phys1[ix]).mean()),
            "share_physics_miss": float((~phys1[ix]).mean()),
            "bayes_expected_exact": float(bayes_expected[vb].mean()) if vb.any() else None,
            "bayes_mode_exact": float(bayes_mode_correct[vb].mean()) if vb.any() else None,
            "headroom_vs_bayes_mode": float(bayes_mode_correct[vb].mean() - exact1[vb].mean()) if vb.any() else None,
            "median_fit_count": float(np.median(fit_counts[ix])),
            "miss_count": n_miss,
            "miss_severity": {
                "car_pos_median_uu": float(np.median(car_pos_err[misses])) if n_miss else 0.0,
                "car_pos_p90_uu": float(np.percentile(car_pos_err[misses], 90)) if n_miss else 0.0,
                "car_vel_median_uus": float(np.median(car_vel_err[misses])) if n_miss else 0.0,
                "car_vel_p90_uus": float(np.percentile(car_vel_err[misses], 90)) if n_miss else 0.0,
                "car_ang_median_rads": float(np.median(car_ang_err[misses])) if n_miss else 0.0,
                "car_ang_p90_rads": float(np.percentile(car_ang_err[misses], 90)) if n_miss else 0.0,
                "ball_pos_median_uu": float(np.median(ball_pos_err[misses])) if n_miss else 0.0,
                "ball_pos_p90_uu": float(np.percentile(ball_pos_err[misses], 90)) if n_miss else 0.0,
            },
        }

    subsets = {
        "all": np.ones(N, dtype=bool),
        "native": cohort == 0,
        "swap45": cohort == 1,
        "single_fit": single_fit,
        "multi_fit": multi_fit,
        "ground": is_ground,
        "airborne_other": ~is_ground,
        "nexto": ~is_added,
        "added": is_added,
    }
    cf_scores = {k: _summarize(m) for k, m in subsets.items()}

    # Confidence-Coverage Curve with TRUE physics match rate
    conf_curve = {}
    for rname, rmask in (("all", np.ones(N, dtype=bool)), ("ground", is_ground), ("airborne_other", ~is_ground)):
        curve = {}
        rn = int(rmask.sum())
        for cut in (0.50, 0.70, 0.90):
            sel = rmask & (conf >= cut)
            sn = int(sel.sum())
            curve[f"{cut:.2f}"] = {
                "coverage": float(sn / rn) if rn else 0.0,
                "samples": sn,
                "physics_match_top1": float(phys1[sel].mean()) if sn else None,
                "exact_top1": float(exact1[sel].mean()) if sn else None,
                "compat_top1": float(compat1[sel].mean()) if sn else None,
            }
        conf_curve[rname] = curve

    # Multi-step 5-step & 10-step closed-loop RocketSim rollout drift
    eng = RocketSimEngine(rlbot_delay=False)
    reset(eng)
    arena = eng._arena.clone()
    eng.close()

    drift_rows = []
    for a in rollout_anchors:
        e_id = a["episode_idx"]
        t0 = a["t"]
        p = a["player"]
        H = a["horizon"]
        pred_bins = a["true_bins"].copy()
        for k in range(H):
            pred_bins[k, p] = int(ep_logits[e_id][t0 + k, p].argmax())
        restore_arena_into(arena, a["arena_blob"])
        pred_traj = replay(arena, pred_bins, TABLE)  # [H, 41]
        true_traj = a["true_traj"]
        off = 9 + 16 * p
        pos_d = np.linalg.norm(pred_traj[:, off : off + 3] - true_traj[:, off : off + 3], axis=1)
        vel_d = np.linalg.norm(pred_traj[:, off + 3 : off + 6] - true_traj[:, off + 3 : off + 6], axis=1)
        drift_rows.append(
            dict(
                is_airborne=bool(a["is_airborne"]),
                cohort=int(a["cohort"]),
                pos5=float(pos_d[4]),
                vel5=float(vel_d[4]),
                pos10=float(pos_d[9]),
                vel10=float(vel_d[9]),
                exact_steps=int((pred_bins[:, p] == a["true_bins"][:, p]).sum()),
            )
        )

    def _rollout_summary(rows: list[dict]) -> dict:
        if not rows:
            return {"anchors": 0}
        p5 = np.array([r["pos5"] for r in rows])
        v5 = np.array([r["vel5"] for r in rows])
        p10 = np.array([r["pos10"] for r in rows])
        v10 = np.array([r["vel10"] for r in rows])
        return {
            "anchors": len(rows),
            "step5_pos_median_uu": float(np.median(p5)),
            "step5_pos_p90_uu": float(np.percentile(p5, 90)),
            "step5_vel_median_uus": float(np.median(v5)),
            "step5_vel_p90_uus": float(np.percentile(v5, 90)),
            "step10_pos_median_uu": float(np.median(p10)),
            "step10_pos_p90_uu": float(np.percentile(p10, 90)),
            "step10_vel_median_uus": float(np.median(v10)),
            "step10_vel_p90_uus": float(np.percentile(v10, 90)),
            "step5_under_5uu_rate": float((p5 <= 5.0).mean()),
            "step10_under_20uu_rate": float((p10 <= 20.0).mean()),
        }

    rollout_drift = {
        "all": _rollout_summary(drift_rows),
        "ground": _rollout_summary([r for r in drift_rows if not r["is_airborne"]]),
        "airborne": _rollout_summary([r for r in drift_rows if r["is_airborne"]]),
        "native": _rollout_summary([r for r in drift_rows if r["cohort"] == 0]),
        "swap45": _rollout_summary([r for r in drift_rows if r["cohort"] == 1]),
    }

    return {
        "counterfactual_1step": cf_scores,
        "confidence_coverage_physics": conf_curve,
        "multistep_rollout_drift": rollout_drift,
    }


def _load_holdout_raw(directory: Path):
    meta, paths = collection(directory)
    raws, labels, gs, es = [], [], [], []
    for p in paths:
        with np.load(p) as ep:
            raws.append(ep["states"].astype(np.float32))
            labels.append(ep["labels"].astype(np.int64))
            gs.append(ep["grounded_throughout"].astype(bool))
            es.append(ep["empty_boost_throughout"].astype(bool))
    return meta, raws, labels, gs, es


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--output", type=Path, default=OUT_JSON)
    parser.add_argument("--ckpt-choice", choices=("best_compat", "best_loss", "last"), default="best_compat")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = perf_counter()

    # Load holdouts once
    holdouts = {}
    nexto_ids = None
    for hname in ("val_native", "val_swap20", "val_swap45"):
        meta, raws, labels, gs, es = _load_holdout_raw(args.data_root / hname)
        nexto_ids = meta["nexto_to_bin"]
        holdouts[hname] = (raws, labels, gs, es)

    # Load counterfactual suite once
    suite_dir = args.data_root / "counterfactual_suite"
    suite_meta = json.loads((suite_dir / "suite_meta.json").read_text())
    cf_ep_paths = sorted((suite_dir / "episodes").glob("ep-*.npz"))
    cf_episodes = [np.load(p)["states"].astype(np.float32) for p in cf_ep_paths]
    with np.load(suite_dir / "truth.npz") as tr:
        truth = {k: tr[k] for k in tr.files}
    with (suite_dir / "rollout_anchors.pkl").open("rb") as f:
        rollout_anchors = pickle.load(f)

    # Discover arms
    arm_specs = [
        ("arm1_transformer_ce", args.data_root / "arms" / "arm1_transformer_ce" / f"{args.ckpt_choice}.pt"),
        ("arm2_transformer_equiv", args.data_root / "arms" / "arm2_transformer_equiv" / f"{args.ckpt_choice}.pt"),
        ("arm3_convnet_ce", args.data_root / "arms" / "arm3_convnet_ce" / f"{args.ckpt_choice}.pt"),
        ("arm4_legacy_raw_world", LEGACY_CKPT),
        ("arm5_b2_robust_ce", args.data_root / "arms" / "arm5_b2_robust_ce" / f"{args.ckpt_choice}.pt"),
    ]
    # Also include best_loss checkpoints for GPU arms
    extra_specs = [
        ("arm1_transformer_ce_best_loss", args.data_root / "arms" / "arm1_transformer_ce" / "best_loss.pt"),
        ("arm2_transformer_equiv_best_loss", args.data_root / "arms" / "arm2_transformer_equiv" / "best_loss.pt"),
        ("arm3_convnet_ce_best_loss", args.data_root / "arms" / "arm3_convnet_ce" / "best_loss.pt"),
        ("arm5_b2_robust_ce_best_loss", args.data_root / "arms" / "arm5_b2_robust_ce" / "best_loss.pt"),
    ]

    report = {
        "dataset_manifest": json.loads((args.data_root / "dataset_manifest.json").read_text()),
        "counterfactual_suite_meta": suite_meta,
        "ablation_summary": json.loads((args.data_root / "ablation" / "ablation_summary.json").read_text())
        if (args.data_root / "ablation" / "ablation_summary.json").is_file()
        else None,
        "ckpt_choice": args.ckpt_choice,
        "arms": {},
        "tier4_bc_precision_stress": {},
    }

    for arm_name, ckpt_path in arm_specs + extra_specs:
        if not ckpt_path.is_file():
            print(f"Skipping missing checkpoint: {arm_name} ({ckpt_path})", flush=True)
            continue
        at0 = perf_counter()
        wrapper = ModelWrapper(ckpt_path, device, arm_name)
        print(
            f"\n--- Evaluating {arm_name} ({wrapper.arch}, preset={wrapper.preset}, "
            f"ctx=±{wrapper.before}, params={wrapper.parameters:,}, ep={wrapper.epoch}) ---",
            flush=True,
        )

        # Tier 1: Counterfactual suite + multi-step rollout drift
        tier1 = evaluate_counterfactual_tier1(wrapper, suite_dir, cf_episodes, truth, rollout_anchors)

        # Tier 2 & Tier 3: All three fixed holdouts
        holdout_res = {}
        for hname, (raws, labels, gs, es) in holdouts.items():
            ep_logits = wrapper.predict_episodes(raws)
            holdout_res[hname] = evaluate_holdout_tier2_tier3(ep_logits, labels, gs, es, nexto_ids)

        report["arms"][arm_name] = {
            "checkpoint": str(ckpt_path.relative_to(ROOT)).replace("\\", "/"),
            "arch": wrapper.arch,
            "preset": wrapper.preset,
            "context_before": wrapper.before,
            "context_after": wrapper.after,
            "loss_kind": wrapper.loss_kind,
            "epoch": wrapper.epoch,
            "parameters": wrapper.parameters,
            "eval_seconds": round(perf_counter() - at0, 2),
            "tier1": tier1,
            "holdouts": holdout_res,
        }

        cf_all = tier1["counterfactual_1step"]["all"]
        cf_sf = tier1["counterfactual_1step"]["single_fit"]
        cf_mf = tier1["counterfactual_1step"]["multi_fit"]
        rd = tier1["multistep_rollout_drift"]["all"]
        s45 = holdout_res["val_swap45"]
        print(
            f"[{arm_name}] Tier1 CF(N={cf_all['n']}): phys={cf_all['physics_match_top1']:.2%} | "
            f"single_fit={cf_sf['exact_top1']:.2%} (n={cf_sf['n']}) | "
            f"multi_fit={cf_mf['exact_top1']:.2%} vs bayes={cf_mf['bayes_mode_exact']:.2%} | "
            f"rollout5 med={rd['step5_pos_median_uu']:.1f}uu p90={rd['step5_pos_p90_uu']:.1f}uu | "
            f"rollout10 med={rd['step10_pos_median_uu']:.1f}uu",
            flush=True,
        )
        print(
            f"[{arm_name}] Tier2/3 val_swap45: ex1={s45['tier2']['all']['exact_top1']:.2%} "
            f"cp1={s45['tier2']['all']['compat_top1']:.2%} | "
            f"ground={s45['tier3']['regimes']['steady_ground']['compat_top1']:.2%} "
            f"air/other={s45['tier3']['regimes']['airborne_jumps_transitions']['compat_top1']:.2%} | "
            f"jump_onset_F1={s45['tier3']['per_control']['jump_onset_f1']['f1']:.2%} | "
            f"boost_fuel={s45['tier3']['per_control']['boost_fuel_available_acc']:.2%} "
            f"empty_boost_on={s45['tier3']['per_control']['empty_tank_boost_on_rate']:.2%}",
            flush=True,
        )

        # Tier 4: BC-Shard / Backblaze Precision Stress Test on primary arms
        if arm_name in (
            "arm1_transformer_ce",
            "arm2_transformer_equiv",
            "arm3_convnet_ce",
            "arm4_legacy_raw_world",
            "arm5_b2_robust_ce",
        ):
            stress = {}
            for hname in ("val_swap45", "val_native"):
                raws, labels, gs, es = holdouts[hname]
                stress[hname] = {
                    "clean": {
                        "exact_top1": holdout_res[hname]["tier2"]["all"]["exact_top1"],
                        "compat_top1": holdout_res[hname]["tier2"]["all"]["compat_top1"],
                        "ground_compat_top1": holdout_res[hname]["tier3"]["regimes"]["steady_ground"]["compat_top1"],
                        "other_compat_top1": holdout_res[hname]["tier3"]["regimes"]["airborne_jumps_transitions"]["compat_top1"],
                    }
                }
                for mode in ("b2_carball_f16", "unit_pos", "float16", "unit_pos_f16"):
                    ep_logits_r = wrapper.predict_episodes(raws, rounding_mode=mode)
                    res_r = evaluate_holdout_tier2_tier3(ep_logits_r, labels, gs, es, nexto_ids)
                    stress[hname][mode] = {
                        "exact_top1": res_r["tier2"]["all"]["exact_top1"],
                        "compat_top1": res_r["tier2"]["all"]["compat_top1"],
                        "ground_compat_top1": res_r["tier3"]["regimes"]["steady_ground"]["compat_top1"],
                        "other_compat_top1": res_r["tier3"]["regimes"]["airborne_jumps_transitions"]["compat_top1"],
                    }
            # Also evaluate Tier-1 True Physics Match + 10-step rollout under exact Backblaze b2_carball_f16
            if arm_name in ("arm1_transformer_ce", "arm2_transformer_equiv", "arm5_b2_robust_ce"):
                cf_b2 = [round_states_for_bc_test(r, "b2_carball_f16") for r in cf_episodes]
                t1_b2 = evaluate_counterfactual_tier1(wrapper, suite_dir, cf_b2, truth, rollout_anchors)
                stress["counterfactual_b2_carball_f16"] = {
                    "all_physics_match": t1_b2["counterfactual_1step"]["all"]["physics_match_top1"],
                    "ground_physics_match": t1_b2["counterfactual_1step"]["ground"]["physics_match_top1"],
                    "airborne_physics_match": t1_b2["counterfactual_1step"]["airborne_other"]["physics_match_top1"],
                    "single_fit_exact": t1_b2["counterfactual_1step"]["single_fit"]["exact_top1"],
                    "rollout_all": t1_b2["multistep_rollout_drift"]["all"],
                    "rollout_ground": t1_b2["multistep_rollout_drift"]["ground"],
                    "rollout_airborne": t1_b2["multistep_rollout_drift"]["airborne"],
                }
            report["tier4_bc_precision_stress"][arm_name] = stress

    report["total_eval_seconds"] = round(perf_counter() - t0, 2)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nSaved full 4-tier scorecard to {args.output} in {report['total_eval_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
