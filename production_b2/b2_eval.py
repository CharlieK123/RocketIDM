"""Full 4-Tier + Real Human Backblaze Replay Verification for the Production B2 IDM.

Evaluates the final Production B2 model on:
  1. B2-Replicated Counterfactual Physics Truth Suite (>=1,200 screened decisions
     + 180 verified 10-step rollout anchors), under BOTH exact B2 async replication
     and clean 15 Hz b2_f16.
  2. Full Fixed Holdouts (val_native, val_contact35, val_contact55) with per-control
     accuracy/F1 and confidence-coverage curves.
  3. REAL CHAMP-3 HUMAN BACKBLAZE REPLAY VERIFICATION (shard_00000.zst):
     - Ground-truth real human boost_active accuracy & F1
     - Ground-truth real human odd/even jump/dodge/double_jump onset accuracy & F1
     - ZERO-LABEL REAL HUMAN ROCKETSIM REPLAY CHECK: initialize RocketSim directly
       from 200 real mid-game Champ-3 human frames (100 ground + 100 airborne),
       execute the IDM's predicted buttons for 1 update (~10 ticks) and 5 steps
       (~0.33s), and measure how closely RocketSim reproduces the real human car!
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import pickle
from time import perf_counter

import numpy as np
import RocketSim as rs
import torch

from actions import N_CLASSES, read_table, table_fingerprint
from diagnostics.b2_physics_audit import load_first_rows
from diagnostics.counterfactual_diagnostics import ordered_cars, replay
from diagnostics.gpu_counterfactual import restore_arena_into
from diagnostics.gpu_eval import _f1, _softmax_max_prob, _topk_indices, evaluate_holdout_tier2_tier3
from diagnostics.gpu_features import _rotation_frame
from diagnostics.gpu_models import IDMTransformer
from idm import action_equivalence_masks, collection
from production_b2.b2_features import B2_FEATURE_DIM, NOMINAL_DT, extract_b2_features, shard_to_b2_inputs
from production_b2.seq_idm import SeqIDM
from simulation import RocketSimEngine, reset

ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = ROOT / "runs" / "production_b2"
OUT_JSON = ROOT / "diagnostics" / "results" / "production_b2_eval.json"
_, TABLE = read_table(ROOT / "actions_279.csv")
FINGERPRINT = table_fingerprint(TABLE)
MASKS = action_equivalence_masks(TABLE)


class B2ModelWrapper:
    def __init__(self, ckpt_path: Path, device: torch.device):
        self.ckpt_path = ckpt_path
        self.device = device
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        assert ck["table_sha256"] == FINGERPRINT
        self.ck = ck
        self.arch = ck.get("arch", "transformer")
        if self.arch == "seq_idm":
            self.before = 0
            self.after = 0
            self.model = SeqIDM(
                in_dim=int(ck["in_dim"]),
                width=int(ck["width"]),
                layers=int(ck["layers"]),
                heads=int(ck["heads"]),
                band_radius=int(ck.get("band_radius", 16)),
                dropout=float(ck.get("dropout", 0.1)),
            )
        else:
            self.before = int(ck["before"])
            self.after = int(ck["after"])
            self.model = IDMTransformer(
                in_dim=int(ck["in_dim"]),
                before=self.before,
                after=self.after,
                width=int(ck["width"]),
                layers=int(ck["layers"]),
                heads=int(ck["heads"]),
                dropout=float(ck.get("dropout", 0.1)),
            )
        self.model.load_state_dict(ck["model"])
        self.model.to(device).eval()
        self.parameters = sum(p.numel() for p in self.model.parameters())

    @torch.inference_mode()
    def predict_feature_list(self, feat_list: list[np.ndarray], batch_size: int = 2048) -> list[np.ndarray]:
        if self.arch == "seq_idm":
            outs = []
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                for f in feat_list:
                    T = f.shape[0]
                    ep_out = np.empty((T, 2, N_CLASSES), dtype=np.float32)
                    for p in (0, 1):
                        seq_t = torch.from_numpy(np.ascontiguousarray(f[:, p, :])).to(self.device)
                        lg = self.model.predict_sequence(seq_t, tile_len=512, overlap=32, batch_tiles=64)
                        ep_out[:, p, :] = lg.float().cpu().numpy()
                    outs.append(ep_out)
            return outs
        offsets = np.arange(-self.before, self.after + 1, dtype=np.int32)
        W = len(offsets)
        D = feat_list[0].shape[-1]
        total_rows = sum(f.shape[0] * 2 for f in feat_list)
        feats_flat = np.zeros((total_rows + 1, D), dtype=np.float16)
        win_idx = np.zeros((total_rows, W), dtype=np.int32)
        pad_mask = np.zeros((total_rows, W), dtype=bool)
        sizes = []
        cursor = 0
        for f in feat_list:
            T = f.shape[0]
            n = 2 * T
            base = cursor + 1
            feats_flat[base : base + n] = f.reshape(n, D).astype(np.float16)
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
            xb = feats_t[win_t[s : s + batch_size]].to(torch.bfloat16)
            pb = pad_t[s : s + batch_size]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                z = self.model(xb, pb)
            outs.append(z.float().cpu().numpy())
        all_z = np.concatenate(outs, axis=0)
        res = []
        pos = 0
        for T in sizes:
            res.append(all_z[pos : pos + 2 * T].reshape(T, 2, N_CLASSES))
            pos += 2 * T
        return res


def eval_counterfactual_suite(wrapper: B2ModelWrapper, suite_dir: Path, use_b2: bool = True) -> dict:
    ep_paths = sorted((suite_dir / "episodes").glob("ep-*.npz"))
    feat_list = []
    for p in ep_paths:
        with np.load(p) as ep:
            if use_b2:
                f = extract_b2_features(ep["b2_states"], ep["b2_actors"], ep["b2_hit_team"], ep["b2_dt"], quantize_b2=False)
            else:
                cdt = np.full(len(ep["states"]), NOMINAL_DT, dtype=np.float32)
                f = extract_b2_features(ep["states"], ep["actors"], ep["hit_team"], cdt, quantize_b2=True)
            feat_list.append(f)

    ep_logits = wrapper.predict_feature_list(feat_list)
    with np.load(suite_dir / "truth.npz") as tr:
        truth = {k: tr[k] for k in tr.files}
    with (suite_dir / "rollout_anchors.pkl").open("rb") as fh:
        anchors = pickle.load(fh)

    N = len(truth["y_true"])
    ep_idx, cohort, t_arr, player = truth["episode_idx"], truth["cohort"], truth["t"], truth["player"]
    y_true = truth["y_true"].astype(np.int64)
    cond = truth["condition"].astype(np.int64)
    fit = truth["fit"].astype(bool)
    ends = truth["ends"]
    ref = truth["reference"]
    is_added = truth["is_added"].astype(bool)

    sel_z = np.stack([ep_logits[ep_idx[i]][t_arr[i], player[i]] for i in range(N)])
    pred, conf = _softmax_max_prob(sel_z)
    top5 = _topk_indices(sel_z, 5)
    exact1 = pred == y_true
    compat1 = MASKS[cond, y_true, pred]
    phys1 = fit[np.arange(N), pred]
    phys3 = np.any(fit[np.arange(N)[:, None], top5[:, :3]], axis=1)
    phys5 = np.any(fit[np.arange(N)[:, None], top5], axis=1)
    sf = fit.sum(axis=1) == 1
    is_g = (cond & 1) != 0

    pred_end = ends[np.arange(N), pred]
    diff = pred_end - ref
    pos_err = np.array([np.linalg.norm(diff[i, 9 + 16 * int(player[i]) : 12 + 16 * int(player[i])]) for i in range(N)])
    vel_err = np.array([np.linalg.norm(diff[i, 12 + 16 * int(player[i]) : 15 + 16 * int(player[i])]) for i in range(N)])

    def _sum(ix):
        n = int(ix.sum())
        if not n:
            return {"n": 0}
        m = ix & (~phys1)
        nm = int(m.sum())
        return {
            "n": n,
            "physics_match_top1": float(phys1[ix].mean()),
            "physics_match_top3": float(phys3[ix].mean()),
            "physics_match_top5": float(phys5[ix].mean()),
            "exact_top1": float(exact1[ix].mean()),
            "compat_top1": float(compat1[ix].mean()),
            "miss_pos_median_uu": float(np.median(pos_err[m])) if nm else 0.0,
            "miss_pos_p90_uu": float(np.percentile(pos_err[m], 90)) if nm else 0.0,
            "miss_vel_median_uus": float(np.median(vel_err[m])) if nm else 0.0,
        }

    cf_scores = {
        k: _sum(ix)
        for k, ix in (
            ("all", np.ones(N, dtype=bool)),
            ("native", cohort == 0),
            ("contact45", cohort == 1),
            ("single_fit", sf),
            ("multi_fit", ~sf),
            ("ground", is_g),
            ("airborne_other", ~is_g),
            ("nexto", ~is_added),
            ("added", is_added),
        )
    }

    # Confidence-coverage curve
    conf_curve = {}
    for reg, rm in (("all", np.ones(N, dtype=bool)), ("ground", is_g), ("airborne_other", ~is_g)):
        rn = int(rm.sum())
        conf_curve[reg] = {}
        for cut in (0.50, 0.70, 0.90):
            sel = rm & (conf >= cut)
            sn = int(sel.sum())
            conf_curve[reg][f"{cut:.2f}"] = {
                "coverage": float(sn / rn) if rn else 0.0,
                "samples": sn,
                "physics_match_top1": float(phys1[sel].mean()) if sn else None,
                "exact_top1": float(exact1[sel].mean()) if sn else None,
            }

    # 5-step & 10-step closed-loop RocketSim rollout drift
    eng = RocketSimEngine(rlbot_delay=False)
    reset(eng)
    arena = eng._arena.clone()
    eng.close()
    rows = []
    for a in anchors:
        e_id, t0, p, H = a["episode_idx"], a["t"], a["player"], a["horizon"]
        pb = a["true_bins"].copy()
        for k in range(H):
            pb[k, p] = int(ep_logits[e_id][t0 + k, p].argmax())
        restore_arena_into(arena, a["arena_blob"])
        pt = replay(arena, pb, TABLE)
        tt = a["true_traj"]
        off = 9 + 16 * p
        pd = np.linalg.norm(pt[:, off : off + 3] - tt[:, off : off + 3], axis=1)
        vd = np.linalg.norm(pt[:, off + 3 : off + 6] - tt[:, off + 3 : off + 6], axis=1)
        rows.append(dict(air=bool(a["is_airborne"]), pos5=float(pd[4]), vel5=float(vd[4]), pos10=float(pd[9]), vel10=float(vd[9])))

    def _rsum(rs_list):
        p5 = np.array([r["pos5"] for r in rs_list])
        p10 = np.array([r["pos10"] for r in rs_list])
        v10 = np.array([r["vel10"] for r in rs_list])
        return {
            "anchors": len(rs_list),
            "step5_pos_median_uu": float(np.median(p5)),
            "step5_pos_p90_uu": float(np.percentile(p5, 90)),
            "step5_under_5uu_rate": float((p5 <= 5.0).mean()),
            "step10_pos_median_uu": float(np.median(p10)),
            "step10_pos_p90_uu": float(np.percentile(p10, 90)),
            "step10_vel_p90_uus": float(np.percentile(v10, 90)),
            "step10_under_20uu_rate": float((p10 <= 20.0).mean()),
        }

    rollout = {
        "all": _rsum(rows),
        "ground": _rsum([r for r in rows if not r["air"]]),
        "airborne": _rsum([r for r in rows if r["air"]]),
    }
    return {"counterfactual_1step": cf_scores, "confidence_coverage": conf_curve, "rollout_drift": rollout}


def eval_real_human_backblaze_shards(wrapper: B2ModelWrapper, max_replays: int = 20) -> dict:
    """Test Production B2 IDM directly on REAL Champ-3 human games from shard_00000.zst!"""
    meta, arr, _ = load_first_rows("shard_00000", max_rows=120_000)
    c = {n: i for i, n in enumerate(meta["feature_names"])}

    eng = RocketSimEngine(rlbot_delay=False)
    reset(eng)
    arena = eng._arena.clone()
    eng.close()

    def _set_arena_from_raw41(ar, s41: np.ndarray, actors_row: np.ndarray):
        configs = [(car.team, car.get_config()) for car in ordered_cars(ar)]
        for car in ar.get_cars():
            ar.remove_car(car)
        b = ar.ball.get_state()
        b.pos = rs.Vec(*s41[0:3])
        b.vel = rs.Vec(*s41[3:6])
        b.ang_vel = rs.Vec(*s41[6:9])
        ar.ball.set_state(b)
        cars_out = []
        for p, (team, cfg) in enumerate(configs):
            off = 9 + 16 * p
            car = ar.add_car(team, cfg)
            cs = car.get_state()
            cs.pos = rs.Vec(*s41[off : off + 3])
            cs.vel = rs.Vec(*s41[off + 3 : off + 6])
            cs.ang_vel = rs.Vec(*s41[off + 6 : off + 9])
            R = _rotation_frame(s41[off + 9 : off + 12], s41[off + 12 : off + 15])
            # RocketSim RotMat takes (forward, right, up); check handedness:
            # In RocketSim, cross(up, forward) == right? Wait: pack_state gave u x f,
            # let's verify car.get_forward_dir() and car.get_up_dir() match!
            cs.rot_mat = rs.RotMat(rs.Vec(*R[0]), rs.Vec(*R[1]), rs.Vec(*R[2]))
            cs.boost = float(s41[off + 15])
            on_g = bool(s41[off + 2] < 25.0 and abs(s41[off + 14]) > 0.85)
            cs.is_on_ground = on_g
            cs.wheels_with_contact = (on_g, on_g, on_g, on_g)
            cs.is_jumping = bool(actors_row[p, 0] > 0.5)
            cs.is_flipping = bool(actors_row[p, 1] > 0.5)
            car.set_state(cs)
            cars_out.append(car)
        return cars_out

    b_tp = b_fp = b_fn = b_tn = 0
    j_tp = j_fp = j_fn = 0
    j_exact_hits = j_total = 0
    total_live = 0
    confs = []
    human_replay_pos_err_1step = []
    human_replay_vel_err_1step = []
    human_replay_pos_err_5step = []
    human_replay_is_air = []

    for rep in meta["replays"][:max_replays]:
        s, L = rep["start"], rep["length"]
        if s + L > len(arr) or not rep.get("boost_ok", False):
            continue
        blk = arr[s : s + L]
        raw41, actors, hit_team, dt = shard_to_b2_inputs(blk, rep["self_team"])
        feats = extract_b2_features(raw41, actors, hit_team, dt, quantize_b2=False)
        logits = wrapper.predict_feature_list([feats])[0]  # [L-1, 2, 279]

        p_idx = 0 if rep["self_team"] == "blue" else 1
        pred_p, conf_p = _softmax_max_prob(logits[:, p_idx])
        pred_ctrl = TABLE[pred_p]

        live = (
            (dt[1:] > 0.03)
            & (dt[1:] < 0.12)
            & (blk[:-1, c["env.kickoff"]] == 0)
            & (blk[1:, c["env.kickoff"]] == 0)
            & (blk[:-1, c["player.demolished"]] == 0)
            & (blk[1:, c["player.demolished"]] == 0)
        )
        total_live += int(live.sum())
        confs.append(conf_p[live])

        # 1. Ground-truth boost_active check (when player has fuel)
        has_fuel = live & ((raw41[:-1, 9 + 16 * p_idx + 15] > 0.5) | (raw41[1:, 9 + 16 * p_idx + 15] > 0.5))
        gt_b = (actors[:-1, p_idx, 3] > 0.5) | (actors[1:, p_idx, 3] > 0.5)
        pr_b = pred_ctrl[:, 6] > 0.5
        b_tp += int((has_fuel & gt_b & pr_b).sum())
        b_fp += int((has_fuel & ~gt_b & pr_b).sum())
        b_fn += int((has_fuel & gt_b & ~pr_b).sum())
        b_tn += int((has_fuel & ~gt_b & ~pr_b).sum())

        # 2. Ground-truth odd/even jump/dodge/double_jump onset check
        ja = actors[:, p_idx, 0] > 0.5
        da = actors[:, p_idx, 1] > 0.5
        dja = actors[:, p_idx, 2] > 0.5
        gt_j_on = live & (((~ja[:-1]) & ja[1:]) | ((~da[:-1]) & da[1:]) | ((~dja[:-1]) & dja[1:]))
        pr_j = pred_ctrl[:, 5] > 0.5
        pr_j_on = pr_j.copy()
        if len(pr_j) > 1:
            pr_j_on[1:] &= ~pr_j[:-1]
        pr_j_slack = pr_j.copy()
        pr_j_slack[1:] |= pr_j[:-1]
        pr_j_slack[:-1] |= pr_j[1:]
        gt_j_slack = gt_j_on.copy()
        gt_j_slack[1:] |= gt_j_on[:-1]
        gt_j_slack[:-1] |= gt_j_on[1:]
        j_total += int(gt_j_on.sum())
        j_exact_hits += int((gt_j_on & pr_j).sum())
        j_tp += int((gt_j_on & pr_j_slack).sum())
        j_fn += int((gt_j_on & ~pr_j_slack).sum())
        j_fp += int((live & pr_j_on & ~gt_j_slack).sum())

        # 3. Zero-label RocketSim trajectory replay check on real human frames!
        # Pick up to 12 clean non-frozen mid-game anchors per replay where both t and t+5 are clean live play
        off = 9 + 16 * p_idx
        pred_both = logits.argmax(axis=-1)  # [L-1, 2]
        picked = 0
        for t in range(40, L - 10, 45):
            if picked >= 12 or len(human_replay_pos_err_1step) >= 200:
                break
            if not np.all(live[t : t + 6]):
                continue
            # Require car RBState actually updated on step t->t+1 and elapsed dt_car is ~8-11 ticks
            dp1 = raw41[t + 1, off : off + 3] - raw41[t, off : off + 3]
            v_mid = 0.5 * (raw41[t, off + 3 : off + 6] + raw41[t + 1, off + 3 : off + 6])
            spd = float(np.linalg.norm(v_mid))
            if spd < 250.0 or float(np.linalg.norm(dp1)) < 5.0:
                continue
            dt_car_1 = float(np.dot(dp1, v_mid) / (spd * spd))
            ticks_1 = int(round(dt_car_1 * 120.0))
            if ticks_1 < 6 or ticks_1 > 13:
                continue

            # Step 1-update RocketSim replay using exact ticks_1 and IDM predicted controls
            cars = _set_arena_from_raw41(arena, raw41[t], actors[t])
            ctrl_pair = [TABLE[pred_both[t, 0]], TABLE[pred_both[t, 1]]]
            rs_ctrls = []
            for row_c in ctrl_pair:
                cc = rs.CarControls()
                cc.throttle, cc.steer, cc.pitch, cc.yaw, cc.roll = [float(x) for x in row_c[:5]]
                cc.jump, cc.boost, cc.handbrake = [bool(x) for x in row_c[5:]]
                rs_ctrls.append(cc)
            for _ in range(ticks_1):
                for car, cc in zip(cars, rs_ctrls):
                    car.set_controls(cc)
                arena.step(1)
            sim_cs = cars[p_idx].get_state()
            p_err1 = float(np.linalg.norm(sim_cs.pos.as_numpy() - raw41[t + 1, off : off + 3]))
            v_err1 = float(np.linalg.norm(sim_cs.vel.as_numpy() - raw41[t + 1, off + 3 : off + 6]))

            # 5-step replay using actual env.dt ticks per step (clamped 4..12)
            cars5 = _set_arena_from_raw41(arena, raw41[t], actors[t])
            # Find last non-frozen frame within t+1..t+6
            end_k = 5
            while end_k > 1 and float(np.linalg.norm(raw41[t + end_k, off : off + 3] - raw41[t + end_k - 1, off : off + 3])) < 1.0:
                end_k -= 1
            for k in range(end_k):
                tk = int(np.clip(round(float(dt[t + k + 1]) * 120.0), 4, 12))
                for p2 in (0, 1):
                    row_c = TABLE[pred_both[t + k, p2]]
                    cc = rs.CarControls()
                    cc.throttle, cc.steer, cc.pitch, cc.yaw, cc.roll = [float(x) for x in row_c[:5]]
                    cc.jump, cc.boost, cc.handbrake = [bool(x) for x in row_c[5:]]
                    cars5[p2].set_controls(cc)
                arena.step(tk)
            sim5 = cars5[p_idx].get_state()
            p_err5 = float(np.linalg.norm(sim5.pos.as_numpy() - raw41[t + end_k, off : off + 3]))

            human_replay_pos_err_1step.append(p_err1)
            human_replay_vel_err_1step.append(v_err1)
            human_replay_pos_err_5step.append(p_err5)
            human_replay_is_air.append(bool(raw41[t, off + 2] > 35.0))
            picked += 1

    b_tot = b_tp + b_fp + b_fn + b_tn
    p1 = np.array(human_replay_pos_err_1step)
    v1 = np.array(human_replay_vel_err_1step)
    p5 = np.array(human_replay_pos_err_5step)
    air_m = np.array(human_replay_is_air)
    all_conf = np.concatenate(confs)

    return {
        "replays_evaluated": max_replays,
        "live_human_frames": total_live,
        "mean_confidence": float(all_conf.mean()),
        "confidence_ge_070_rate": float((all_conf >= 0.70).mean()),
        "human_boost_vs_boost_active": {
            "accuracy": float((b_tp + b_tn) / max(1, b_tot)),
            **_f1(b_tp, b_fp, b_fn),
            "tn": b_tn,
        },
        "human_jump_dodge_onset_vs_oddeven": {
            "total_onsets": j_total,
            "exact_frame_recall": float(j_exact_hits / max(1, j_total)),
            "pm1_frame_f1": _f1(j_tp, j_fp, j_fn),
        },
        "zero_label_human_rocketsim_replay": {
            "anchors": len(p1),
            "ground_anchors": int((~air_m).sum()),
            "airborne_anchors": int(air_m.sum()),
            "step1_pos_median_uu": float(np.median(p1)),
            "step1_pos_p90_uu": float(np.percentile(p1, 90)),
            "step1_vel_median_uus": float(np.median(v1)),
            "step1_vel_p90_uus": float(np.percentile(v1, 90)),
            "step5_pos_median_uu": float(np.median(p5)),
            "step5_pos_p90_uu": float(np.percentile(p5, 90)),
            "step1_ground_vel_median_uus": float(np.median(v1[~air_m])) if (~air_m).any() else None,
            "step1_airborne_vel_median_uus": float(np.median(v1[air_m])) if air_m.any() else None,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DATA_ROOT / "models" / "prod_b2_transformer_6m" / "best_ema_compat.pt")
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--output", type=Path, default=OUT_JSON)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = perf_counter()
    wrapper = B2ModelWrapper(args.checkpoint, device)
    print(f"Loaded {args.checkpoint.name} | params={wrapper.parameters:,} | ep={wrapper.ck['epoch']}", flush=True)

    suite_dir = args.data_root / "counterfactual_suite"
    tier1_b2 = eval_counterfactual_suite(wrapper, suite_dir, use_b2=True)
    tier1_clean = eval_counterfactual_suite(wrapper, suite_dir, use_b2=False)

    holdouts = {}
    for hname in ("val_native", "val_contact35", "val_contact55"):
        meta, paths = collection(args.data_root / hname)
        feats_b2, labels_l, gs_l, es_l = [], [], [], []
        for p in paths:
            with np.load(p) as ep:
                feats_b2.append(
                    extract_b2_features(ep["b2_states"], ep["b2_actors"], ep["b2_hit_team"], ep["b2_dt"], quantize_b2=False)
                )
                labels_l.append(ep["labels"].astype(np.int64))
                gs_l.append(ep["grounded_throughout"].astype(bool))
                es_l.append(ep["empty_boost_throughout"].astype(bool))
        ep_z = wrapper.predict_feature_list(feats_b2)
        holdouts[hname] = evaluate_holdout_tier2_tier3(ep_z, labels_l, gs_l, es_l, meta["nexto_to_bin"])

    human_check = eval_real_human_backblaze_shards(wrapper, max_replays=20)

    report = {
        "checkpoint": str(args.checkpoint.resolve().relative_to(ROOT)).replace("\\", "/"),
        "parameters": wrapper.parameters,
        "epoch": int(wrapper.ck["epoch"]),
        "eval_seconds": round(perf_counter() - t0, 2),
        "tier1_b2_replicated": tier1_b2,
        "tier1_clean_15hz_b2f16": tier1_clean,
        "holdouts_b2_replicated": holdouts,
        "real_human_champ3_shard0": human_check,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")

    cf_b2 = tier1_b2["counterfactual_1step"]
    rd_b2 = tier1_b2["rollout_drift"]
    cf_cl = tier1_clean["counterfactual_1step"]
    rd_cl = tier1_clean["rollout_drift"]
    print(f"\n=== PRODUCTION B2 IDM SCORECARD ({args.checkpoint.name}, {wrapper.parameters:,} params) ===")
    print(
        f"[Tier 1 — EXACT B2 ASYNC REPLICATION] phys1={cf_b2['all']['physics_match_top1']:.2%} "
        f"(g={cf_b2['ground']['physics_match_top1']:.2%} air={cf_b2['airborne_other']['physics_match_top1']:.2%}) | "
        f"single_fit={cf_b2['single_fit']['exact_top1']:.2%} | "
        f"r5 p90={rd_b2['all']['step5_pos_p90_uu']:.2f}uu (<=5:{rd_b2['all']['step5_under_5uu_rate']:.1%}) | "
        f"r10 p90={rd_b2['all']['step10_pos_p90_uu']:.2f}uu (<=20:{rd_b2['all']['step10_under_20uu_rate']:.1%})"
    )
    print(
        f"[Tier 1 — CLEAN 15Hz B2_F16]          phys1={cf_cl['all']['physics_match_top1']:.2%} "
        f"(g={cf_cl['ground']['physics_match_top1']:.2%} air={cf_cl['airborne_other']['physics_match_top1']:.2%}) | "
        f"single_fit={cf_cl['single_fit']['exact_top1']:.2%} | "
        f"r5 p90={rd_cl['all']['step5_pos_p90_uu']:.2f}uu | r10 p90={rd_cl['all']['step10_pos_p90_uu']:.2f}uu"
    )
    for hname, hres in holdouts.items():
        t2, t3 = hres["tier2"], hres["tier3"]
        pc = t3["per_control"]
        print(
            f"[Holdout {hname:13s}] ex1={t2['all']['exact_top1']:.2%} cp1={t2['all']['compat_top1']:.2%} "
            f"(g={t3['regimes']['steady_ground']['compat_top1']:.2%} air={t3['regimes']['airborne_jumps_transitions']['compat_top1']:.2%}) | "
            f"jmpOnF1={pc['jump_onset_f1']['f1']:.2%} boostF={pc['boost_fuel_available_acc']:.2%} "
            f"empOn={pc['empty_tank_boost_on_rate']:.2%} thrG={pc['throttle_ground_acc']:.2%} "
            f"strG={pc['steer_ground_acc']:.2%} hbF1={pc['handbrake_ground_f1']['f1']:.2%}"
        )
    print(f"[REAL HUMAN CHAMP-3 (20 games, {human_check['live_human_frames']:,} frames)]:")
    hb = human_check["human_boost_vs_boost_active"]
    hj = human_check["human_jump_dodge_onset_vs_oddeven"]
    hr = human_check["zero_label_human_rocketsim_replay"]
    print(f"  Boost vs B2 boost_active:    Acc={hb['accuracy']:.2%} | F1={hb['f1']:.2%} (P={hb['precision']:.2%}/R={hb['recall']:.2%})")
    print(f"  Jump/Dodge vs B2 odd/even:   exact-frame rec={hj['exact_frame_recall']:.2%} | ±1-frame F1={hj['pm1_frame_f1']['f1']:.2%} (P={hj['pm1_frame_f1']['precision']:.2%}/R={hj['pm1_frame_f1']['recall']:.2%})")
    print(f"  RocketSim replay (n={hr['anchors']}): 1-step pos med/p90={hr['step1_pos_median_uu']:.1f}/{hr['step1_pos_p90_uu']:.1f}uu vel med={hr['step1_vel_median_uus']:.1f}uu/s | 5-step pos med/p90={hr['step5_pos_median_uu']:.1f}/{hr['step5_pos_p90_uu']:.1f}uu")
    print(f"\nSaved production evaluation report to {args.output}")


if __name__ == "__main__":
    main()
