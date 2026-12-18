"""Comprehensive Backblaze v2-15hz-idm corpus integrity & BC-target readiness audit.

Two-layer verification designed to guarantee that pseudo-labeled IDM actions across
v2-15hz-idm/{gc,champ3}/ are consistent, leak-free, properly aligned, and fit to serve
as targets for downstream Behavioral Cloning (BC):

  Layer A (100% corpus-wide, fast, ~10s):
    - 1:1 completeness check against source v2-15hz/{gc,champ3}/ shards
    - Exact file-size verification (sidecar output_bytes == B2 contentLength)
    - Uniform checkpoint, table_fingerprint, perspectives, top_k, and sentinel checks
      (immediately flags any shard labeled by an older/mismatched checkpoint!)
    - Corpus-wide telemetry distributions & outlier detection across every .idm.json

  Layer B (deep payload & behavioral check on stratified shards per split):
    - Exact shape/dtype/row-count alignment with source 70-dim .zst shards
    - NaN/Inf, range [0, 278], topk monotonicity/uniqueness, invalid sentinel=65535,
      and zero replay/gap boundary leakage checks
    - Perspective (player col 0 vs opponent col 1) AND team (blue vs orange) symmetry:
      boost agreement, jump/dodge onset exact & ±1-frame F1, left/right steer/yaw/roll
      balance, and marginal KL/cosine agreement
    - BC target health: 279-bin coverage & entropy, Top-5 soft probability mass capture,
      ground vs airborne control marginals, empty-tank boost bias, temporal persistence,
      SeqIDM 512-frame tile-seam continuity, and confidence calibration curve.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import io
import json
import math
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import zstandard as zstd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from actions import N_CLASSES, read_table, table_fingerprint
from diagnostics.b2_audit import b2_post
from diagnostics.gpu_features import _rotation_frame
from production_b2.b2_features import B2_FWD_SIGN, B2_UP_SIGN
from production_b2.label_shards import B2Client, GAP_DT_THRESHOLD, INVALID_ACTION
from production_b2.seq_idm import compute_tile_plan

_, TABLE = read_table(ROOT / "actions_279.csv")
TABLE = TABLE.astype(np.float32)  # [279, 8]
EXPECTED_FINGERPRINT = table_fingerprint(TABLE)

# Exact 90-Nexto vs 189-Added mask derived from substitutions.json (all values == the 189 added bins)
_subs = json.loads((ROOT / "substitutions.json").read_text(encoding="utf-8"))
_added_ids = {int(b) for ids in _subs.values() for b in ids}
NEXTO_MASK = np.array([i not in _added_ids for i in range(N_CLASSES)], dtype=bool)
assert int(NEXTO_MASK.sum()) == 90, f"Expected 90 Nexto bins, got {int(NEXTO_MASK.sum())}"


def list_prefix_with_sizes(b2: B2Client, prefix: str) -> dict[str, int]:
    """List all files under a B2 prefix and return {fileName: contentLength}."""
    b2._refresh()
    out: dict[str, int] = {}
    start_name = None
    while True:
        payload = {"bucketId": b2.bucket_id, "prefix": prefix, "maxFileCount": 10000}
        if start_name is not None:
            payload["startFileName"] = start_name
        res = b2_post(b2.api_url, b2.token, "b2_list_file_names", payload)
        for f in res.get("files", []):
            out[f["fileName"]] = int(f.get("contentLength", 0))
        start_name = res.get("nextFileName")
        if not start_name:
            break
    return out


def b2_download_bytes(b2: B2Client, remote_name: str, retries: int = 4) -> bytes:
    import urllib.parse
    import urllib.request

    b2._refresh()
    enc = urllib.parse.quote(remote_name, safe="/")
    for attempt in range(retries):
        try:
            url = f"{b2.dl_url}/file/{b2.bucket_name}/{enc}"
            req = urllib.request.Request(url, headers={"Authorization": b2.token})
            with urllib.request.urlopen(req, timeout=120) as resp:
                return resp.read()
        except Exception:
            if attempt == retries - 1:
                raise
            b2._refresh(force=True)
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed to download {remote_name}")


def _quantiles(vals: list[float]) -> dict[str, float] | None:
    if not vals:
        return None
    a = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(len(a)),
        "min": round(float(np.min(a)), 5),
        "p01": round(float(np.percentile(a, 1)), 5),
        "p05": round(float(np.percentile(a, 5)), 5),
        "p50": round(float(np.median(a)), 5),
        "mean": round(float(np.mean(a)), 5),
        "p95": round(float(np.percentile(a, 95)), 5),
        "max": round(float(np.max(a)), 5),
    }


def audit_split_layer_a(
    b2: B2Client,
    split: str,
    src_root: str = "v2-15hz",
    idm_root: str = "v2-15hz-idm",
    workers: int = 24,
) -> tuple[dict, list[tuple[str, dict]]]:
    """Layer A: 100% corpus completeness, checkpoint consistency, and sidecar telemetry."""
    src_pref = f"{src_root.rstrip('/')}/{split}/"
    idm_pref = f"{idm_root.rstrip('/')}/{split}/"

    print(f"\n[Layer A] Listing {src_pref} and {idm_pref} ...", flush=True)
    src_files = list_prefix_with_sizes(b2, src_pref)
    idm_files = list_prefix_with_sizes(b2, idm_pref)

    src_stems = sorted(
        f[len(src_pref) : -4]
        for f in src_files
        if f.endswith(".zst") and not f.endswith(".idm.npz.zst")
    )
    src_set = set(src_stems)

    idm_zst_sizes = {
        f[len(idm_pref) : -len(".idm.npz.zst")]: sz
        for f, sz in idm_files.items()
        if f.endswith(".idm.npz.zst")
    }
    idm_json_sizes = {
        f[len(idm_pref) : -len(".idm.json")]: sz
        for f, sz in idm_files.items()
        if f.endswith(".idm.json")
    }

    missing_zst = sorted(s for s in src_stems if s not in idm_zst_sizes)
    missing_json = sorted(s for s in src_stems if s not in idm_json_sizes)
    orphan_zst = sorted(s for s in idm_zst_sizes if s not in src_set)
    orphan_json = sorted(s for s in idm_json_sizes if s not in src_set)
    zero_byte_zst = sorted(s for s, sz in idm_zst_sizes.items() if sz <= 0)
    zero_byte_json = sorted(s for s, sz in idm_json_sizes.items() if sz <= 0)

    complete_stems = sorted(src_set & set(idm_zst_sizes) & set(idm_json_sizes))
    print(
        f"  {split}: source={len(src_stems)} | complete={len(complete_stems)} | "
        f"missing_zst={len(missing_zst)} | missing_json={len(missing_json)} | "
        f"orphans={len(orphan_zst)+len(orphan_json)}",
        flush=True,
    )

    # Download all .idm.json sidecars in parallel
    t0 = time.perf_counter()
    json_parse_errors: list[str] = []

    def _fetch_json(stem: str) -> tuple[str, dict | None]:
        try:
            raw = b2_download_bytes(b2, f"{idm_pref}{stem}.idm.json")
            return stem, json.loads(raw.decode("utf-8"))
        except Exception as exc:
            return stem, {"_error": str(exc)}

    sidecars: list[tuple[str, dict]] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for stem, sc in pool.map(_fetch_json, complete_stems):
            if sc is None or "_error" in sc:
                json_parse_errors.append(f"{stem}: {sc.get('_error') if sc else 'None'}")
            else:
                sidecars.append((stem, sc))
    print(f"  Fetched {len(sidecars)} sidecars in {time.perf_counter()-t0:.1f}s", flush=True)

    # Check uniform checkpoint, schema, byte sizes, and telemetry
    ckpt_signatures: dict[str, list[str]] = {}
    schema_mismatches: list[dict] = []
    size_mismatches: list[dict] = []
    outliers: list[dict] = []

    rows_list: list[int] = []
    valid_list: list[int] = []
    valid_rates: list[float] = []
    replays_total = 0
    bytes_total = 0
    boost_accs: list[float] = []
    mean_confs: list[float] = []
    conf70s: list[float] = []
    bins_useds: list[int] = []
    zst_mbs: list[float] = []

    for stem, sc in sidecars:
        ck = sc.get("checkpoint", {})
        ck_fp = ck.get("table_sha256") or ck.get("table_fingerprint") or ""
        ck_sha = str(ck.get("checkpoint_sha256") or "")[:12]
        f_rev = sc.get("feature_rev", "legacy")
        sig = (
            f"name={ck.get('name')} | arch={ck.get('arch')} | ep={ck.get('epoch')} | "
            f"params={ck.get('parameters')} | fp={str(ck_fp)[:12]} | rev={f_rev}"
            + (f" | sha={ck_sha}" if ck_sha else "")
        )
        ckpt_signatures.setdefault(sig, []).append(stem)

        issues = []
        if sc.get("perspectives") != ["player", "opponent"]:
            issues.append(f"perspectives={sc.get('perspectives')}")
        tk_val = int(sc.get("top_k", 0))
        if tk_val < 5 or tk_val > 279:
            issues.append(f"top_k={sc.get('top_k')}")
        if sc.get("invalid_action_sentinel") != int(INVALID_ACTION):
            issues.append(f"sentinel={sc.get('invalid_action_sentinel')}")
        if abs(float(sc.get("gap_dt_threshold", -1.0)) - GAP_DT_THRESHOLD) > 1e-6:
            issues.append(f"gap_dt={sc.get('gap_dt_threshold')}")
        if ck_fp != EXPECTED_FINGERPRINT:
            issues.append(f"table_sha256={ck_fp}")
        if issues:
            schema_mismatches.append({"shard": stem, "issues": issues})

        actual_sz = idm_zst_sizes.get(stem, -1)
        recorded_sz = int(sc.get("output_bytes", -1))
        if recorded_sz > 0 and actual_sz != recorded_sz:
            size_mismatches.append({"shard": stem, "b2_bytes": actual_sz, "sidecar_bytes": recorded_sz})

        rows = int(sc.get("rows", 0))
        valid = int(sc.get("valid_rows", 0))
        vr = valid / max(rows, 1)
        rows_list.append(rows)
        valid_list.append(valid)
        valid_rates.append(vr)
        replays_total += int(sc.get("replays", 0))
        bytes_total += actual_sz
        zst_mbs.append(actual_sz / 1e6)

        tl = sc.get("telemetry", {})
        ba = tl.get("boost_active_agreement")
        mc = tl.get("mean_confidence_player")
        c70 = tl.get("conf_ge_070_rate")
        bu = tl.get("unique_bins_used")
        if ba is not None:
            boost_accs.append(float(ba))
        if mc is not None:
            mean_confs.append(float(mc))
        if c70 is not None:
            conf70s.append(float(c70))
        if bu is not None:
            bins_useds.append(int(bu))

        flags = []
        if ba is None or float(ba) < 0.94:
            flags.append(f"low_boost={ba}")
        if vr < 0.95:
            flags.append(f"low_valid_rate={vr:.4f}")
        if bu is None or int(bu) < 180:
            flags.append(f"low_bins_used={bu}")
        if mc is None or not (0.35 <= float(mc) <= 0.65):
            flags.append(f"weird_conf={mc}")
        if flags:
            outliers.append({"shard": stem, "flags": flags, "rows": rows, "valid_rows": valid})

    # Identify majority checkpoint signature vs any non-matching shards
    sorted_sigs = sorted(ckpt_signatures.items(), key=lambda kv: -len(kv[1]))
    majority_sig = sorted_sigs[0][0] if sorted_sigs else None
    mismatched_ckpt_shards: list[dict] = []
    for sig, stems in sorted_sigs[1:]:
        for st in stems:
            mismatched_ckpt_shards.append({"shard": st, "checkpoint": sig})

    report = {
        "split": split,
        "source_shards": len(src_stems),
        "complete_shards": len(complete_stems),
        "missing_zst": missing_zst,
        "missing_json": missing_json,
        "orphan_zst": orphan_zst,
        "orphan_json": orphan_json,
        "zero_byte_zst": zero_byte_zst,
        "zero_byte_json": zero_byte_json,
        "json_parse_errors": json_parse_errors,
        "checkpoint_signatures": {sig: len(stems) for sig, stems in sorted_sigs},
        "majority_checkpoint": majority_sig,
        "mismatched_checkpoint_shards": mismatched_ckpt_shards,
        "schema_mismatches": schema_mismatches,
        "size_mismatches": size_mismatches,
        "totals": {
            "replays": replays_total,
            "rows": int(sum(rows_list)),
            "valid_rows": int(sum(valid_list)),
            "valid_player_decisions_2p": int(sum(valid_list)) * 2,
            "total_gb": round(bytes_total / 1e9, 3),
        },
        "distributions": {
            "valid_rate": _quantiles(valid_rates),
            "boost_active_agreement": _quantiles(boost_accs),
            "mean_confidence_player": _quantiles(mean_confs),
            "conf_ge_070_rate": _quantiles(conf70s),
            "unique_bins_used": _quantiles([float(x) for x in bins_useds]),
            "output_mb": _quantiles(zst_mbs),
        },
        "telemetry_outliers": outliers,
    }
    return report, sidecars


def _pick_deep_shards(sidecars: list[tuple[str, dict]], n_shards: int, seed: int) -> list[str]:
    """Stratified selection: first, middle, last, lowest boost_acc, highest boost_acc, + random."""
    if not sidecars or n_shards <= 0:
        return []
    stems = [s for s, _ in sidecars]
    chosen: list[str] = []

    def _add(st: str):
        if st not in chosen:
            chosen.append(st)

    _add(stems[0])
    if len(stems) > 2:
        _add(stems[len(stems) // 2])
    if len(stems) > 1:
        _add(stems[-1])

    with_ba = [(s, float(sc["telemetry"]["boost_active_agreement"]))
               for s, sc in sidecars
               if sc.get("telemetry", {}).get("boost_active_agreement") is not None]
    if with_ba:
        with_ba.sort(key=lambda kv: kv[1])
        _add(with_ba[0][0])   # worst boost agreement
        _add(with_ba[-1][0])  # best boost agreement

    rng = np.random.default_rng(seed)
    rem = [s for s in stems if s not in chosen]
    if rem and len(chosen) < n_shards:
        k = min(len(rem), n_shards - len(chosen))
        for idx in sorted(rng.choice(len(rem), size=k, replace=False)):
            _add(rem[int(idx)])

    return chosen[:n_shards]


def _eval_jump_onsets(
    gt_active: np.ndarray,      # [L] bool (odd/even decoded jump | dodge | double_jump)
    pred_top1_jump: np.ndarray, # [L] bool
    pred_top5_jump: np.ndarray, # [L] bool
    valid: np.ndarray,          # [L] bool
    live: np.ndarray,           # [L] bool
    replay_starts: np.ndarray,  # [L] bool (True at first frame of every replay)
) -> dict[str, int]:
    """Evaluate exact-frame and ±1-frame jump/dodge onset recall & precision."""
    L = len(gt_active)
    if L < 3:
        return {"gt_onsets": 0, "exact_hit1": 0, "pm1_hit1": 0, "pm1_hit5": 0, "pred_onsets": 0, "pred_pm1_tp": 0}

    # Rising edge of ground-truth ability counter across interval [t -> t+1]:
    # pressing jump at interval t causes gt_active[t]==False -> gt_active[t+1]==True
    # (matches b2_human_eval.py line 296). Exclude transitions into replay start frames.
    gt_rise = np.zeros(L, dtype=bool)
    gt_rise[:-1] = (~gt_active[:-1]) & gt_active[1:] & (~replay_starts[1:])
    gt_rise &= valid & live

    # Rising edge of predicted jump (exclude replay start frames)
    pr_rise = np.zeros(L, dtype=bool)
    pr_rise[1:] = pred_top1_jump[1:] & (~pred_top1_jump[:-1])
    pr_rise &= valid & live & (~replay_starts)

    # Dilated ±1 frame masks
    pr1_dil = pred_top1_jump.copy()
    pr1_dil[:-1] |= pred_top1_jump[1:]
    pr1_dil[1:] |= pred_top1_jump[:-1]

    pr5_dil = pred_top5_jump.copy()
    pr5_dil[:-1] |= pred_top5_jump[1:]
    pr5_dil[1:] |= pred_top5_jump[:-1]

    gt_rise_dil = gt_rise.copy()
    gt_rise_dil[:-1] |= gt_rise[1:]
    gt_rise_dil[1:] |= gt_rise[:-1]

    return {
        "gt_onsets": int(gt_rise.sum()),
        "exact_hit1": int((gt_rise & pred_top1_jump).sum()),
        "pm1_hit1": int((gt_rise & pr1_dil).sum()),
        "pm1_hit5": int((gt_rise & pr5_dil).sum()),
        "pred_onsets": int(pr_rise.sum()),
        "pred_pm1_tp": int((pr_rise & gt_rise_dil).sum()),
    }


def _js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    p = p.astype(np.float64)
    q = q.astype(np.float64)
    p = p / max(p.sum(), 1e-12)
    q = q / max(q.sum(), 1e-12)
    m = 0.5 * (p + q)
    def _kl(a, b):
        mask = a > 0
        return float(np.sum(a[mask] * np.log(a[mask] / np.maximum(b[mask], 1e-12))))
    return 0.5 * _kl(p, m) + 0.5 * _kl(q, m)


def _cosine_sim(p: np.ndarray, q: np.ndarray) -> float:
    p = p.astype(np.float64)
    q = q.astype(np.float64)
    denom = float(np.linalg.norm(p) * np.linalg.norm(q))
    return float(np.dot(p, q) / denom) if denom > 0 else 0.0


def audit_split_layer_b(
    b2: B2Client,
    split: str,
    stems: list[str],
    src_root: str = "v2-15hz",
    idm_root: str = "v2-15hz-idm",
) -> dict:
    """Layer B: deep payload integrity, perspective/team symmetry, and BC target fitness."""
    src_pref = f"{src_root.rstrip('/')}/{split}/"
    idm_pref = f"{idm_root.rstrip('/')}/{split}/"

    # Global accumulators across all deeply audited shards in this split
    hard_failures: list[str] = []
    bin_counts_top1 = np.zeros((2, N_CLASSES), dtype=np.int64)      # [persp, 279]
    bin_mass_top5 = np.zeros((2, N_CLASSES), dtype=np.float64)      # [persp, 279]

    # Per (persp_name, team_group) accumulators
    # groups: player_blue, player_orange, opponent_blue, opponent_orange
    group_keys = ("player_blue", "player_orange", "opponent_blue", "opponent_orange")
    grp: dict[str, dict[str, float]] = {
        k: {
            "n_valid": 0.0,
            "conf_sum": 0.0,
            "top5_mass_sum": 0.0,
            "boost_n": 0.0,
            "boost_tp": 0.0,
            "boost_fp": 0.0,
            "boost_fn": 0.0,
            "boost_tn": 0.0,
            "boost_top5_hit": 0.0,
            "empty_n": 0.0,
            "empty_boost_on": 0.0,
            "gt_onsets": 0.0,
            "exact_hit1": 0.0,
            "pm1_hit1": 0.0,
            "pm1_hit5": 0.0,
            "pred_onsets": 0.0,
            "pred_pm1_tp": 0.0,
            "steer_neg": 0.0,
            "steer_zero": 0.0,
            "steer_pos": 0.0,
            "yaw_neg": 0.0,
            "yaw_pos": 0.0,
            "roll_neg": 0.0,
            "roll_pos": 0.0,
        }
        for k in group_keys
    }

    # Ground vs Airborne control accumulators (both perspectives pooled)
    regimes = ("ground", "air")
    reg_ctrl: dict[str, dict[str, float]] = {
        r: {
            "n": 0.0,
            "thr_neg": 0.0, "thr_zero": 0.0, "thr_pos": 0.0,
            "str_neg": 0.0, "str_zero": 0.0, "str_pos": 0.0,
            "pit_nz": 0.0, "yaw_nz": 0.0, "rol_nz": 0.0,
            "jump_on": 0.0, "boost_on": 0.0, "hb_on": 0.0,
            "conf_sum": 0.0, "top5_mass_sum": 0.0,
        }
        for r in regimes
    }

    # Temporal coherence accumulators
    temp_acc = {
        "pairs": 0,
        "same_bin": 0,
        "same_thr": 0,
        "same_str": 0,
        "same_boost": 0,
        "same_hb": 0,
        "same_jump": 0,
    }

    # Tile-seam check (SeqIDM 512-frame tiles with overlap=48 -> stride=416, cut seams at 464 + k*416)
    seam_acc = {
        "seam_n": 0, "seam_conf": 0.0, "seam_flip": 0, "seam_boost_n": 0, "seam_boost_ok": 0,
        "intr_n": 0, "intr_conf": 0.0, "intr_flip": 0, "intr_boost_n": 0, "intr_boost_ok": 0,
    }

    # Confidence calibration buckets: <0.3, 0.3-0.5, 0.5-0.7, >=0.7
    conf_edges = [(0.0, 0.30, "<0.30"), (0.30, 0.50, "0.30-0.50"), (0.50, 0.70, "0.50-0.70"), (0.70, 1.01, ">=0.70")]
    cal_acc = {
        lbl: {"n": 0, "top5_mass_sum": 0.0, "boost_n": 0, "boost_ok": 0}
        for _, _, lbl in conf_edges
    }

    # Dodge direction physical sign gate (front/back/right/left flips vs actual body-frame dv)
    dodge_acc = {
        k: {"n": 0, "ok": 0, "mean_sum": 0.0}
        for k in ("p0_fwd", "p0_bck", "p0_rgt", "p0_lft", "p1_fwd", "p1_bck", "p1_rgt", "p1_lft")
    }

    per_shard_checks: list[dict] = []

    with tempfile.TemporaryDirectory(prefix=f"audit_{split}_") as tmpdir:
        tmp = Path(tmpdir)
        for idx_sh, stem in enumerate(stems, 1):
            t0 = time.perf_counter()
            print(f"  [Layer B {split} {idx_sh}/{len(stems)}] Auditing {stem} ...", flush=True)
            src_zst = b2.download(f"{src_pref}{stem}.zst", tmp / f"{stem}.zst")
            src_json = b2.download(f"{src_pref}{stem}.json", tmp / f"{stem}.json")
            idm_zst = b2.download(f"{idm_pref}{stem}.idm.npz.zst", tmp / f"{stem}.idm.npz.zst")
            idm_json = b2.download(f"{idm_pref}{stem}.idm.json", tmp / f"{stem}.idm.json")

            try:
                meta = json.loads(src_json.read_text(encoding="utf-8"))
                sc = json.loads(idm_json.read_text(encoding="utf-8"))
                k_exp = int(sc.get("top_k", 5))
                N, D = int(meta["shape"][0]), int(meta["shape"][1])
                c_idx = {name: i for i, name in enumerate(meta["feature_names"])}

                with open(src_zst, "rb") as f:
                    arr = np.frombuffer(zstd.ZstdDecompressor().stream_reader(f).read(), dtype=np.float16).reshape(N, D)
                with open(idm_zst, "rb") as f:
                    lbl = np.load(io.BytesIO(zstd.ZstdDecompressor().stream_reader(f).read()))
                    top1 = lbl["top1"]
                    conf = lbl["conf"]
                    topk_ids = lbl["topk_ids"]
                    topk_probs = lbl["topk_probs"]
                    valid = lbl["valid"]

                sh_issues: list[str] = []

                # 1. Exact shape & dtype contract
                if top1.shape != (N, 2) or top1.dtype != np.uint16:
                    sh_issues.append(f"top1 shape/dtype={top1.shape}/{top1.dtype}")
                if conf.shape != (N, 2) or conf.dtype != np.float16:
                    sh_issues.append(f"conf shape/dtype={conf.shape}/{conf.dtype}")
                if topk_ids.shape != (N, 2, k_exp) or topk_ids.dtype != np.uint16:
                    sh_issues.append(f"topk_ids shape/dtype={topk_ids.shape}/{topk_ids.dtype} (expected k={k_exp})")
                if topk_probs.shape != (N, 2, k_exp) or topk_probs.dtype != np.float16:
                    sh_issues.append(f"topk_probs shape/dtype={topk_probs.shape}/{topk_probs.dtype} (expected k={k_exp})")
                if valid.shape != (N,) or valid.dtype != np.bool_:
                    sh_issues.append(f"valid shape/dtype={valid.shape}/{valid.dtype}")

                # 2. Numerical integrity
                if not np.isfinite(conf).all():
                    sh_issues.append("non-finite conf")
                if not np.isfinite(topk_probs).all():
                    sh_issues.append("non-finite topk_probs")
                if valid.any() and (topk_probs[valid].astype(np.float32).sum(axis=-1) <= 0.0).any():
                    sh_issues.append("zero topk_probs mass on valid row")

                # Valid rows checks
                v_top1 = top1[valid]
                v_conf = conf[valid]
                v_ids = topk_ids[valid]
                v_prb = topk_probs[valid]

                if (v_top1 >= N_CLASSES).any():
                    sh_issues.append(f"valid top1 out of range: max={int(v_top1.max())}")
                if (v_ids >= N_CLASSES).any():
                    sh_issues.append(f"valid topk_ids out of range: max={int(v_ids.max())}")
                if not np.array_equal(v_ids[:, :, 0], v_top1):
                    sh_issues.append("topk_ids[:,:,0] != top1 on valid rows")
                max_conf_diff = float(np.max(np.abs(v_prb[:, :, 0].astype(np.float32) - v_conf.astype(np.float32))))
                if max_conf_diff > 1e-3:
                    sh_issues.append(f"topk_probs[:,:,0] vs conf diff={max_conf_diff:.5f}")
                if (v_prb < 0).any():
                    sh_issues.append("negative topk_probs")
                # Monotonicity check: p[k] >= p[k+1] - 1e-3 (fp16 ties allowed)
                if (np.diff(v_prb.astype(np.float32), axis=-1) > 1e-3).any():
                    sh_issues.append("topk_probs not descending")
                # Distinctness within top-5 (check all 10 pairs)
                dup_found = False
                for a in range(5):
                    for b in range(a + 1, 5):
                        if (v_ids[:, :, a] == v_ids[:, :, b]).any():
                            dup_found = True
                            break
                    if dup_found:
                        break
                if dup_found:
                    sh_issues.append("duplicate bin IDs within top-5")

                v_mass = v_prb.astype(np.float32).sum(axis=-1)
                if float(v_mass.max()) > 1.015:
                    sh_issues.append(f"top5 prob sum > 1.015: max={float(v_mass.max()):.4f}")

                # Invalid rows checks
                inv = ~valid
                if inv.any():
                    if not (top1[inv] == INVALID_ACTION).all():
                        sh_issues.append("invalid rows top1 != 65535")
                    if not (topk_ids[inv] == INVALID_ACTION).all():
                        sh_issues.append("invalid rows topk_ids != 65535")
                    if not (conf[inv] == 0).all():
                        sh_issues.append("invalid rows conf != 0")
                    if not (topk_probs[inv] == 0).all():
                        sh_issues.append("invalid rows topk_probs != 0")

                # 3. Replay & gap boundary leakage check
                dt_col = arr[:, c_idx["env.dt"]].astype(np.float32)
                boundary_leaks = 0
                gap_leaks = 0
                replays = meta["replays"]
                self_team_per_row = np.zeros(N, dtype=np.int8)  # 0=blue, 1=orange
                replay_starts = np.zeros(N, dtype=bool)
                for rep in replays:
                    s, L = int(rep["start"]), int(rep["length"])
                    if s + L > N or L < 1:
                        continue
                    replay_starts[s] = True
                    t_flag = 0 if rep.get("self_team", "blue") == "blue" else 1
                    self_team_per_row[s : s + L] = t_flag
                    # Last frame of every replay MUST be invalid (no t -> t+1 inside same replay)
                    if valid[s + L - 1]:
                        boundary_leaks += 1
                    # Any gap dt[t+1] > GAP_DT_THRESHOLD MUST invalidate row t
                    if L >= 2:
                        gaps = np.flatnonzero(dt_col[s + 1 : s + L] > GAP_DT_THRESHOLD)
                        if len(gaps) > 0:
                            gap_leaks += int(valid[s + gaps].sum())

                if boundary_leaks > 0:
                    sh_issues.append(f"replay boundary leaks={boundary_leaks}")
                if gap_leaks > 0:
                    sh_issues.append(f"dt-gap boundary leaks={gap_leaks}")

                for iss in sh_issues:
                    hard_failures.append(f"{split}/{stem}: {iss}")

                # 4. Marginal bin counts & Top-5 soft mass per perspective
                for p in range(2):
                    bin_counts_top1[p] += np.bincount(v_top1[:, p], minlength=N_CLASSES)
                    np.add.at(bin_mass_top5[p], v_ids[:, p].ravel(), v_prb[:, p].astype(np.float64).ravel())

                # 5. Perspective (player/opponent) x Team (blue/orange) behavioral checks
                kickoff = arr[:, c_idx["env.kickoff"]] > 0
                for p, p_name, col_off in ((0, "player", 10), (1, "opponent", 36)):
                    demo = arr[:, col_off + 24] > 0
                    boost_amt = arr[:, col_off + 18].astype(np.float32) / 2.55
                    boost_act = arr[:, col_off + 22] > 0
                    j_act = (np.round(arr[:, col_off + 19]).astype(np.int32) & 1) == 1
                    d_act = (np.round(arr[:, col_off + 20]).astype(np.int32) & 1) == 1
                    dj_act = (np.round(arr[:, col_off + 21]).astype(np.int32) & 1) == 1
                    any_j_gt = j_act | d_act | dj_act

                    # Predicted controls for valid rows
                    safe_top1 = np.where(valid, top1[:, p], 0)
                    safe_top5 = np.where(valid[:, None], topk_ids[:, p, :], 0)
                    pr_ctrl = TABLE[safe_top1]  # [N, 8]
                    pr_boost1 = pr_ctrl[:, 6] > 0.5
                    pr_boost_all5 = TABLE[safe_top5, 6] > 0.5  # [N, 5] bool
                    pr_jump1 = pr_ctrl[:, 5] > 0.5
                    pr_jump5 = (TABLE[safe_top5, 5] > 0.5).any(axis=-1)

                    live = valid & (~kickoff) & (~demo)
                    # For boost agreement across [t -> t+1], need t+1 < N
                    boost_gt_next = np.zeros(N, dtype=bool)
                    boost_gt_next[:-1] = boost_act[:-1] | boost_act[1:]
                    has_fuel = live & (boost_amt > 1.5)
                    has_fuel[-1] = False
                    empty_tank = live & (boost_amt < 0.5)
                    empty_tank[-1] = False
                    empty_tank[:-1] &= (boost_amt[1:] < 0.5)

                    # Confidence & mass
                    mass_p = topk_probs[:, p, :].astype(np.float32).sum(axis=-1)

                    for t_id, t_name in ((0, "blue"), (1, "orange")):
                        g = grp[f"{p_name}_{t_name}"]
                        tm = self_team_per_row == t_id
                        vm = valid & tm
                        g["n_valid"] += float(vm.sum())
                        if vm.any():
                            g["conf_sum"] += float(conf[vm, p].astype(np.float64).sum())
                            g["top5_mass_sum"] += float(mass_p[vm].astype(np.float64).sum())
                            s_val = pr_ctrl[vm, 1]
                            y_val = pr_ctrl[vm, 3]
                            r_val = pr_ctrl[vm, 4]
                            g["steer_neg"] += float((s_val < -0.05).sum())
                            g["steer_zero"] += float((np.abs(s_val) <= 0.05).sum())
                            g["steer_pos"] += float((s_val > 0.05).sum())
                            g["yaw_neg"] += float((y_val < -0.05).sum())
                            g["yaw_pos"] += float((y_val > 0.05).sum())
                            g["roll_neg"] += float((r_val < -0.05).sum())
                            g["roll_pos"] += float((r_val > 0.05).sum())

                        bf = has_fuel & tm
                        if bf.any():
                            gt_b = boost_gt_next[bf]
                            pr_b = pr_boost1[bf]
                            g["boost_n"] += float(bf.sum())
                            g["boost_tp"] += float((gt_b & pr_b).sum())
                            g["boost_fp"] += float(((~gt_b) & pr_b).sum())
                            g["boost_fn"] += float((gt_b & (~pr_b)).sum())
                            g["boost_tn"] += float(((~gt_b) & (~pr_b)).sum())
                            g["boost_top5_hit"] += float((pr_boost_all5[bf] == gt_b[:, None]).any(axis=-1).sum())

                        em = empty_tank & tm
                        if em.any():
                            g["empty_n"] += float(em.sum())
                            g["empty_boost_on"] += float(pr_boost1[em].sum())

                        # Jump/dodge onsets (excluding replay start frames)
                        lm = live & tm
                        jo = _eval_jump_onsets(any_j_gt, pr_jump1, pr_jump5, valid & tm, lm, replay_starts)
                        for jk, jv in jo.items():
                            g[jk] += float(jv)

                    # 6. Ground vs Airborne control marginals (exact car block offsets: +2=pos_z, +17=up_z)
                    pos_z = arr[:, col_off + 2].astype(np.float32)
                    up_z = arr[:, col_off + 17].astype(np.float32)

                    # 6b. Dodge-direction physical sign gate (guards against pitch/roll reflection bugs!)
                    # Vectorized on dodge rising edges where t..t+2 are valid & inside same replay
                    da_rise = np.zeros(N, dtype=bool)
                    da_rise[:-2] = (~d_act[:-2]) & d_act[1:-1] & live[:-2] & valid[1:-1] & (~replay_starts[1:-1]) & (~replay_starts[2:])
                    idx_dr = np.flatnonzero(da_rise)
                    if len(idx_dr) > 0:
                        # Subsample up to 4000 dodge onsets per shard/perspective for fast exact check
                        if len(idx_dr) > 4000:
                            idx_dr = idx_dr[:: max(1, len(idx_dr) // 4000)]
                        f_dr = arr[idx_dr, col_off + 9 : col_off + 12].astype(np.float32) * B2_FWD_SIGN
                        u_dr = arr[idx_dr, col_off + 15 : col_off + 18].astype(np.float32) * B2_UP_SIGN
                        R_dr = _rotation_frame(f_dr, u_dr)  # [M, 3, 3]
                        v0_dr = arr[idx_dr, col_off + 3 : col_off + 6].astype(np.float32) / 10.0
                        v2_dr = arr[idx_dr + 2, col_off + 3 : col_off + 6].astype(np.float32) / 10.0
                        dv_dr = v2_dr - v0_dr
                        dv_f = np.sum(dv_dr * R_dr[:, 0], axis=-1)
                        dv_r = np.sum(dv_dr * R_dr[:, 1], axis=-1)
                        # Pick predicted jump bin within [t, t-1, t+1]
                        pref = "p0" if p == 0 else "p1"
                        for j_i, t_i in enumerate(idx_dr):
                            df_v, dr_v = float(dv_f[j_i]), float(dv_r[j_i])
                            if df_v > 280.0 and abs(dr_v) < 160.0:
                                key_dg, axis_i, sign_req = f"{pref}_fwd", 2, -1
                            elif df_v < -280.0 and abs(dr_v) < 160.0:
                                key_dg, axis_i, sign_req = f"{pref}_bck", 2, +1
                            elif dr_v > 280.0 and abs(df_v) < 160.0:
                                key_dg, axis_i, sign_req = f"{pref}_rgt", 4, +1
                            elif dr_v < -280.0 and abs(df_v) < 160.0:
                                key_dg, axis_i, sign_req = f"{pref}_lft", 4, -1
                            else:
                                continue
                            d = dodge_acc[key_dg]
                            bc = None
                            for k_o in (0, -1, 1):
                                tk = t_i + k_o
                                if 0 <= tk < N and valid[tk] and pr_jump1[tk]:
                                    bc = pr_ctrl[tk]
                                    break
                            if bc is None:
                                d["missed"] = d.get("missed", 0) + 1
                                continue
                            d["n"] += 1
                            val_c = float(bc[axis_i])
                            d["ok"] += int((val_c * sign_req) > 0.1)
                            d["mean_sum"] += val_c
                    gnd_m = live & (pos_z < 40.0) & (up_z > 0.80)
                    air_m = live & (pos_z > 120.0)
                    for r_name, rm in (("ground", gnd_m), ("air", air_m)):
                        if rm.any():
                            rc = reg_ctrl[r_name]
                            c_sub = pr_ctrl[rm]
                            rc["n"] += float(rm.sum())
                            rc["thr_neg"] += float((c_sub[:, 0] < -0.05).sum())
                            rc["thr_zero"] += float((np.abs(c_sub[:, 0]) <= 0.05).sum())
                            rc["thr_pos"] += float((c_sub[:, 0] > 0.05).sum())
                            rc["str_neg"] += float((c_sub[:, 1] < -0.05).sum())
                            rc["str_zero"] += float((np.abs(c_sub[:, 1]) <= 0.05).sum())
                            rc["str_pos"] += float((c_sub[:, 1] > 0.05).sum())
                            rc["pit_nz"] += float((np.abs(c_sub[:, 2]) > 0.05).sum())
                            rc["yaw_nz"] += float((np.abs(c_sub[:, 3]) > 0.05).sum())
                            rc["rol_nz"] += float((np.abs(c_sub[:, 4]) > 0.05).sum())
                            rc["jump_on"] += float((c_sub[:, 5] > 0.5).sum())
                            rc["boost_on"] += float((c_sub[:, 6] > 0.5).sum())
                            rc["hb_on"] += float((c_sub[:, 7] > 0.5).sum())
                            rc["conf_sum"] += float(conf[rm, p].astype(np.float64).sum())
                            rc["top5_mass_sum"] += float(mass_p[rm].astype(np.float64).sum())

                    # 7. Temporal coherence on consecutive valid live pairs
                    consec = live[:-1] & live[1:] & (dt_col[1:] <= GAP_DT_THRESHOLD)
                    if consec.any():
                        idx_c = np.flatnonzero(consec)
                        temp_acc["pairs"] += int(len(idx_c))
                        temp_acc["same_bin"] += int((top1[idx_c, p] == top1[idx_c + 1, p]).sum())
                        c0 = pr_ctrl[idx_c]
                        c1 = pr_ctrl[idx_c + 1]
                        temp_acc["same_thr"] += int((np.abs(c0[:, 0] - c1[:, 0]) < 0.05).sum())
                        temp_acc["same_str"] += int((np.abs(c0[:, 1] - c1[:, 1]) < 0.05).sum())
                        temp_acc["same_boost"] += int(((c0[:, 6] > 0.5) == (c1[:, 6] > 0.5)).sum())
                        temp_acc["same_hb"] += int(((c0[:, 7] > 0.5) == (c1[:, 7] > 0.5)).sum())
                        temp_acc["same_jump"] += int(((c0[:, 5] > 0.5) == (c1[:, 5] > 0.5)).sum())

                    # 8. Confidence calibration curve (pooled across both perspectives)
                    c_p_f = conf[:, p].astype(np.float32)
                    for lo, hi, lbl_b in conf_edges:
                        bm = live & (c_p_f >= lo) & (c_p_f < hi)
                        if bm.any():
                            cal_acc[lbl_b]["n"] += int(bm.sum())
                            cal_acc[lbl_b]["top5_mass_sum"] += float(mass_p[bm].astype(np.float64).sum())
                        bf_b = has_fuel & (c_p_f >= lo) & (c_p_f < hi)
                        if bf_b.any():
                            cal_acc[lbl_b]["boost_n"] += int(bf_b.sum())
                            cal_acc[lbl_b]["boost_ok"] += int((boost_gt_next[bf_b] == pr_boost1[bf_b]).sum())

                    # 9. Tile-seam check across ALL contiguous valid segments >= tile_len using exact compute_tile_plan joins
                    if p == 0:
                        t_len = int(sc.get("tile_len") or 512)
                        t_ov = int(sc.get("tile_overlap") or 32)
                        for rep in replays:
                            s, L = int(rep["start"]), int(rep["length"])
                            if s + L > N or L < t_len + 10:
                                continue
                            v_rep = valid[s : s + L]
                            padded_v = np.concatenate(([False], v_rep, [False]))
                            r_starts = np.flatnonzero((~padded_v[:-1]) & padded_v[1:])
                            r_ends = np.flatnonzero(padded_v[:-1] & (~padded_v[1:]))
                            for r0, r1 in zip(r_starts.tolist(), r_ends.tolist()):
                                T_seg = r1 - r0
                                if T_seg <= t_len:
                                    continue
                                plan = compute_tile_plan(T_seg, tile_len=t_len, overlap=t_ov)
                                # Tile join occurs at s_i + l_cut for every tile after the first
                                seams = [s_i + l_c for s_i, l_c, _ in plan[1:] if 1 <= s_i + l_c < T_seg]
                                if seams:
                                    g_seams = np.array([s + r0 + k for k in seams], dtype=np.int64)
                                    g_intrs = np.array([s + r0 + max(1, k - 120) for k in seams], dtype=np.int64)
                                    seam_acc["seam_n"] += len(g_seams)
                                    seam_acc["seam_conf"] += float(conf[g_seams, 0].astype(np.float64).sum())
                                    seam_acc["seam_flip"] += int((top1[g_seams, 0] != top1[g_seams - 1, 0]).sum())
                                    sf = has_fuel[g_seams]
                                    if sf.any():
                                        seam_acc["seam_boost_n"] += int(sf.sum())
                                        seam_acc["seam_boost_ok"] += int((boost_gt_next[g_seams[sf]] == pr_boost1[g_seams[sf]]).sum())

                                    seam_acc["intr_n"] += len(g_intrs)
                                    seam_acc["intr_conf"] += float(conf[g_intrs, 0].astype(np.float64).sum())
                                    seam_acc["intr_flip"] += int((top1[g_intrs, 0] != top1[g_intrs - 1, 0]).sum())
                                    inf = has_fuel[g_intrs]
                                    if inf.any():
                                        seam_acc["intr_boost_n"] += int(inf.sum())
                                        seam_acc["intr_boost_ok"] += int((boost_gt_next[g_intrs[inf]] == pr_boost1[g_intrs[inf]]).sum())

                per_shard_checks.append({
                    "shard": stem,
                    "rows": N,
                    "valid_rows": int(valid.sum()),
                    "issues": sh_issues,
                    "elapsed_s": round(time.perf_counter() - t0, 1),
                })
            finally:
                src_zst.unlink(missing_ok=True)
                src_json.unlink(missing_ok=True)
                idm_zst.unlink(missing_ok=True)

    # Summarize groups
    def _summarize_group(g: dict[str, float]) -> dict:
        n = max(g["n_valid"], 1.0)
        bn = max(g["boost_n"], 1.0)
        tp, fp, fn, tn = g["boost_tp"], g["boost_fp"], g["boost_fn"], g["boost_tn"]
        b_acc = (tp + tn) / bn
        b_prec = tp / max(tp + fp, 1.0)
        b_rec = tp / max(tp + fn, 1.0)
        b_f1 = 2 * b_prec * b_rec / max(b_prec + b_rec, 1e-12)

        gt_on = max(g["gt_onsets"], 1.0)
        pr_on = max(g["pred_onsets"], 1.0)
        j_ex = g["exact_hit1"] / gt_on
        j_r1 = g["pm1_hit1"] / gt_on
        j_r5 = g["pm1_hit5"] / gt_on
        j_p1 = g["pred_pm1_tp"] / pr_on
        j_f1 = 2 * j_p1 * j_r1 / max(j_p1 + j_r1, 1e-12)

        s_tot = max(g["steer_neg"] + g["steer_pos"], 1.0)
        y_tot = max(g["yaw_neg"] + g["yaw_pos"], 1.0)
        r_tot = max(g["roll_neg"] + g["roll_pos"], 1.0)

        return {
            "valid_rows": int(g["n_valid"]),
            "mean_conf": round(g["conf_sum"] / n, 4),
            "mean_top5_mass": round(g["top5_mass_sum"] / n, 4),
            "boost_fuel_n": int(g["boost_n"]),
            "boost_acc": round(b_acc, 4),
            "boost_prec": round(b_prec, 4),
            "boost_rec": round(b_rec, 4),
            "boost_f1": round(b_f1, 4),
            "boost_top5_acc": round(g["boost_top5_hit"] / bn, 4),
            "empty_tank_n": int(g["empty_n"]),
            "empty_tank_boost_on_bias": round(g["empty_boost_on"] / max(g["empty_n"], 1.0), 4),
            "jump_gt_onsets": int(g["gt_onsets"]),
            "jump_exact_recall": round(j_ex, 4),
            "jump_pm1_recall_top1": round(j_r1, 4),
            "jump_pm1_recall_top5": round(j_r5, 4),
            "jump_pm1_prec_top1": round(j_p1, 4),
            "jump_pm1_f1_top1": round(j_f1, 4),
            "lr_balance": {
                "steer_neg_share_of_turns": round(g["steer_neg"] / s_tot, 4),
                "yaw_neg_share_of_yaws": round(g["yaw_neg"] / y_tot, 4),
                "roll_neg_share_of_rolls": round(g["roll_neg"] / r_tot, 4),
            },
        }

    # Combine player (blue+orange) and opponent (blue+orange) as well
    def _merge_groups(k1: str, k2: str) -> dict[str, float]:
        return {k: grp[k1][k] + grp[k2][k] for k in grp[k1]}

    persp_team_summary = {k: _summarize_group(grp[k]) for k in group_keys}
    persp_summary = {
        "player_all": _summarize_group(_merge_groups("player_blue", "player_orange")),
        "opponent_all": _summarize_group(_merge_groups("opponent_blue", "opponent_orange")),
    }

    # 279-bin coverage & distribution stats
    tot_top1 = bin_counts_top1.sum(axis=0)
    tot_mass5 = bin_mass_top5.sum(axis=0)
    p1 = tot_top1 / max(tot_top1.sum(), 1)
    p5 = tot_mass5 / max(tot_mass5.sum(), 1e-12)
    ent1 = float(-np.sum(p1[p1 > 0] * np.log(p1[p1 > 0])))
    ent5 = float(-np.sum(p5[p5 > 0] * np.log(p5[p5 > 0])))
    max_ent = math.log(N_CLASSES)
    top10_idx = np.argsort(-tot_top1)[:10]

    bin_health = {
        "unique_bins_top1": int((tot_top1 > 0).sum()),
        "unique_nexto_top1": int((tot_top1[NEXTO_MASK] > 0).sum()),
        "unique_added_top1": int((tot_top1[~NEXTO_MASK] > 0).sum()),
        "unique_bins_top5": int((tot_mass5 > 0).sum()),
        "nexto_share_top1": round(float(p1[NEXTO_MASK].sum()), 4),
        "added_share_top1": round(float(p1[~NEXTO_MASK].sum()), 4),
        "nexto_share_top5_mass": round(float(p5[NEXTO_MASK].sum()), 4),
        "added_share_top5_mass": round(float(p5[~NEXTO_MASK].sum()), 4),
        "entropy_top1_nats": round(ent1, 4),
        "entropy_top1_pct_max": round(100.0 * ent1 / max_ent, 2),
        "entropy_top5_nats": round(ent5, 4),
        "entropy_top5_pct_max": round(100.0 * ent5 / max_ent, 2),
        "top10_bins_cum_share": round(float(p1[top10_idx].sum()), 4),
        "top10_bins": [
            {"bin": int(b), "share": round(float(p1[b]), 4), "controls": [round(float(x), 2) for x in TABLE[b]]}
            for b in top10_idx
        ],
        "player_vs_opponent_top1_cosine": round(_cosine_sim(bin_counts_top1[0], bin_counts_top1[1]), 6),
        "player_vs_opponent_top1_jsd": round(_js_divergence(bin_counts_top1[0], bin_counts_top1[1]), 6),
        "player_vs_opponent_top5_cosine": round(_cosine_sim(bin_mass_top5[0], bin_mass_top5[1]), 6),
    }

    regime_summary = {}
    for r_name in regimes:
        rc = reg_ctrl[r_name]
        rn = max(rc["n"], 1.0)
        regime_summary[r_name] = {
            "n": int(rc["n"]),
            "mean_conf": round(rc["conf_sum"] / rn, 4),
            "mean_top5_mass": round(rc["top5_mass_sum"] / rn, 4),
            "throttle_neg_zero_pos": [
                round(rc["thr_neg"] / rn, 4),
                round(rc["thr_zero"] / rn, 4),
                round(rc["thr_pos"] / rn, 4),
            ],
            "steer_neg_zero_pos": [
                round(rc["str_neg"] / rn, 4),
                round(rc["str_zero"] / rn, 4),
                round(rc["str_pos"] / rn, 4),
            ],
            "pitch_nonzero": round(rc["pit_nz"] / rn, 4),
            "yaw_nonzero": round(rc["yaw_nz"] / rn, 4),
            "roll_nonzero": round(rc["rol_nz"] / rn, 4),
            "jump_on": round(rc["jump_on"] / rn, 4),
            "boost_on": round(rc["boost_on"] / rn, 4),
            "handbrake_on": round(rc["hb_on"] / rn, 4),
        }

    tp_n = max(temp_acc["pairs"], 1)
    temporal_summary = {
        "pairs": temp_acc["pairs"],
        "same_bin_rate": round(temp_acc["same_bin"] / tp_n, 4),
        "same_throttle_rate": round(temp_acc["same_thr"] / tp_n, 4),
        "same_steer_rate": round(temp_acc["same_str"] / tp_n, 4),
        "same_boost_rate": round(temp_acc["same_boost"] / tp_n, 4),
        "same_handbrake_rate": round(temp_acc["same_hb"] / tp_n, 4),
        "same_jump_rate": round(temp_acc["same_jump"] / tp_n, 4),
    }

    tile_seam_summary = {
        "seam_n": seam_acc["seam_n"],
        "seam_mean_conf": round(seam_acc["seam_conf"] / max(seam_acc["seam_n"], 1), 4),
        "intr_mean_conf": round(seam_acc["intr_conf"] / max(seam_acc["intr_n"], 1), 4),
        "seam_flip_rate": round(seam_acc["seam_flip"] / max(seam_acc["seam_n"], 1), 4),
        "intr_flip_rate": round(seam_acc["intr_flip"] / max(seam_acc["intr_n"], 1), 4),
        "seam_boost_acc": round(seam_acc["seam_boost_ok"] / max(seam_acc["seam_boost_n"], 1), 4),
        "intr_boost_acc": round(seam_acc["intr_boost_ok"] / max(seam_acc["intr_boost_n"], 1), 4),
    }

    tot_cal_n = max(sum(v["n"] for v in cal_acc.values()), 1)
    calibration_summary = {
        lbl_b: {
            "n": v["n"],
            "share": round(v["n"] / tot_cal_n, 4),
            "mean_top5_mass": round(v["top5_mass_sum"] / max(v["n"], 1), 4),
            "boost_acc": round(v["boost_ok"] / max(v["boost_n"], 1), 4),
        }
        for lbl_b, v in cal_acc.items()
    }

    dodge_summary = {
        k: {
            "n": int(v["n"]),
            "missed": int(v.get("missed", 0)),
            "miss_rate": round(v.get("missed", 0) / max(v["n"] + v.get("missed", 0), 1), 4),
            "right_sign_rate": round(v["ok"] / max(v["n"], 1), 4),
            "mean_ctrl": round(v["mean_sum"] / max(v["n"], 1), 3),
        }
        for k, v in dodge_acc.items()
    }

    return {
        "split": split,
        "audited_shards": stems,
        "hard_failures": hard_failures,
        "per_shard_checks": per_shard_checks,
        "perspective_summary": persp_summary,
        "perspective_x_team": persp_team_summary,
        "bin_health": bin_health,
        "regime_controls": regime_summary,
        "temporal_coherence": temporal_summary,
        "tile_seam_check": tile_seam_summary,
        "confidence_calibration": calibration_summary,
        "dodge_direction_gate": dodge_summary,
        "_bin_counts_total": tot_top1.tolist(),
    }


def compute_verdict(layer_a: dict[str, dict], layer_b: dict[str, dict], allow_partial: bool = False) -> dict:
    """Compute PASS / WARN / FAIL BC-readiness scorecard."""
    fails: list[str] = []
    warns: list[str] = []

    for sp, rep in layer_a.items():
        if not allow_partial and (rep["missing_zst"] or rep["missing_json"]):
            fails.append(f"{sp}: missing files (zst={len(rep['missing_zst'])}, json={len(rep['missing_json'])})")
        if allow_partial and rep["complete_shards"] == 0:
            fails.append(f"{sp}: 0 complete shards found under idm prefix")
        if rep["zero_byte_zst"] or rep["zero_byte_json"] or rep["json_parse_errors"]:
            fails.append(f"{sp}: corrupted/empty files")
        if rep["schema_mismatches"] or rep["size_mismatches"]:
            fails.append(f"{sp}: schema={len(rep['schema_mismatches'])}, size={len(rep['size_mismatches'])} mismatches")
        if rep["mismatched_checkpoint_shards"]:
            fails.append(
                f"{sp}: {len(rep['mismatched_checkpoint_shards'])} shard(s) labeled by a DIFFERENT checkpoint "
                f"(e.g. {[x['shard'] for x in rep['mismatched_checkpoint_shards'][:5]]})"
            )
        if rep["telemetry_outliers"]:
            warns.append(f"{sp}: {len(rep['telemetry_outliers'])} telemetry outlier shard(s)")

    for sp, rep in layer_b.items():
        if rep["hard_failures"]:
            fails.append(f"{sp} Layer B hard contract failures: {len(rep['hard_failures'])}")

        p0 = rep["perspective_summary"]["player_all"]
        p1 = rep["perspective_summary"]["opponent_all"]
        if abs(p0["boost_acc"] - p1["boost_acc"]) > 0.015:
            fails.append(f"{sp}: player vs opponent boost_acc mismatch ({p0['boost_acc']} vs {p1['boost_acc']})")
        if abs(p0["jump_pm1_f1_top1"] - p1["jump_pm1_f1_top1"]) > 0.03:
            warns.append(f"{sp}: player vs opponent jump F1 gap ({p0['jump_pm1_f1_top1']} vs {p1['jump_pm1_f1_top1']})")
        if rep["bin_health"]["player_vs_opponent_top1_cosine"] < 0.995:
            fails.append(f"{sp}: player vs opponent marginal cosine={rep['bin_health']['player_vs_opponent_top1_cosine']}")

        # Blue vs Orange check
        pb = rep["perspective_x_team"]["player_blue"]
        po = rep["perspective_x_team"]["player_orange"]
        if pb["valid_rows"] > 1000 and po["valid_rows"] > 1000:
            if abs(pb["boost_acc"] - po["boost_acc"]) > 0.015:
                fails.append(f"{sp}: blue vs orange player boost_acc gap ({pb['boost_acc']} vs {po['boost_acc']})")

        # Left/right symmetry check
        for grp_name, g in rep["perspective_x_team"].items():
            if g["valid_rows"] < 5000:
                continue
            lr = g["lr_balance"]["steer_neg_share_of_turns"]
            if not (0.45 <= lr <= 0.55):
                warns.append(f"{sp} {grp_name}: asymmetric steer balance ({lr})")

        # Tile seam continuity check
        ts = rep["tile_seam_check"]
        if ts["seam_n"] >= 50:
            if abs(ts["seam_boost_acc"] - ts["intr_boost_acc"]) > 0.02 or abs(ts["seam_flip_rate"] - ts["intr_flip_rate"]) > 0.05:
                warns.append(f"{sp}: tile-seam discontinuity (seam={ts['seam_boost_acc']}/{ts['seam_flip_rate']} vs intr={ts['intr_boost_acc']}/{ts['intr_flip_rate']})")

        # Hard Dodge-Direction Physical Sign Gate (blocks pitch/roll reflection bugs!)
        dg = rep.get("dodge_direction_gate", {})
        for k_dg, min_req in (
            ("p0_fwd", 0.85), ("p1_fwd", 0.85),
            ("p0_bck", 0.65), ("p1_bck", 0.65),
            ("p0_rgt", 0.70), ("p1_rgt", 0.70),
            ("p0_lft", 0.70), ("p1_lft", 0.70),
        ):
            dv = dg.get(k_dg)
            if dv and dv["n"] >= 30 and dv["right_sign_rate"] < min_req:
                fails.append(
                    f"{sp} dodge gate FAILED {k_dg}: right_sign={dv['right_sign_rate']:.3f} < {min_req:.2f} "
                    f"(mean_ctrl={dv['mean_ctrl']:+.2f}, n={dv['n']})"
                )

    status = "FAIL" if fails else ("PASS_WITH_WARNINGS" if warns else "PASS")
    return {"status": status, "failures": fails, "warnings": warns}


def print_summary(result: dict) -> None:
    print("\n" + "=" * 78)
    print(f"BC TARGET READINESS VERDICT: {result['verdict']['status']}")
    print("=" * 78)
    if result["verdict"]["failures"]:
        print("FAILURES:")
        for f in result["verdict"]["failures"]:
            print(f"  [FAIL] {f}")
    if result["verdict"]["warnings"]:
        print("WARNINGS:")
        for w in result["verdict"]["warnings"]:
            print(f"  [WARN] {w}")

    for sp, a in result["layer_a"].items():
        t = a["totals"]
        d = a["distributions"]
        print(f"\n--- {sp.upper()} Layer A (100% Corpus) ---")
        print(
            f"  Shards: {a['complete_shards']}/{a['source_shards']} complete | "
            f"Replays: {t['replays']:,} | Valid rows: {t['valid_rows']:,} ({t['valid_player_decisions_2p']:,} 2P decisions) | "
            f"Size: {t['total_gb']:.2f} GB"
        )
        print(f"  Checkpoints: {a['checkpoint_signatures']}")
        if d["boost_active_agreement"]:
            b = d["boost_active_agreement"]
            print(f"  Boost agreement: mean={b['mean']:.4f} (min={b['min']:.4f}, p05={b['p05']:.4f}, p50={b['p50']:.4f}, max={b['max']:.4f})")
        if d["mean_confidence_player"]:
            c = d["mean_confidence_player"]
            print(f"  Mean confidence: mean={c['mean']:.4f} (p05={c['p05']:.4f}, p50={c['p50']:.4f}, p95={c['p95']:.4f})")
        if a["mismatched_checkpoint_shards"]:
            print(f"  MISMATCHED CHECKPOINT SHARDS ({len(a['mismatched_checkpoint_shards'])}): {a['mismatched_checkpoint_shards'][:10]}")
        if a["telemetry_outliers"]:
            print(f"  Telemetry outliers ({len(a['telemetry_outliers'])}): {a['telemetry_outliers'][:5]}")

    for sp, b in result["layer_b"].items():
        p0 = b["perspective_summary"]["player_all"]
        p1 = b["perspective_summary"]["opponent_all"]
        bh = b["bin_health"]
        tc = b["temporal_coherence"]
        ts = b["tile_seam_check"]
        print(f"\n--- {sp.upper()} Layer B (Deep Audit: {len(b['audited_shards'])} shards) ---")
        print(f"  Hard contract failures: {len(b['hard_failures'])}")
        print(
            f"  Player   (col 0): boost={p0['boost_acc']:.4f} (F1={p0['boost_f1']:.4f}, top5={p0['boost_top5_acc']:.4f}) | "
            f"jump exact={p0['jump_exact_recall']:.4f} pm1_F1={p0['jump_pm1_f1_top1']:.4f} top5_R={p0['jump_pm1_recall_top5']:.4f} | "
            f"conf={p0['mean_conf']:.4f} top5_mass={p0['mean_top5_mass']:.4f} empty_bias={p0['empty_tank_boost_on_bias']:.4f}"
        )
        print(
            f"  Opponent (col 1): boost={p1['boost_acc']:.4f} (F1={p1['boost_f1']:.4f}, top5={p1['boost_top5_acc']:.4f}) | "
            f"jump exact={p1['jump_exact_recall']:.4f} pm1_F1={p1['jump_pm1_f1_top1']:.4f} top5_R={p1['jump_pm1_recall_top5']:.4f} | "
            f"conf={p1['mean_conf']:.4f} top5_mass={p1['mean_top5_mass']:.4f} empty_bias={p1['empty_tank_boost_on_bias']:.4f}"
        )
        print(
            f"  279-bin health: {bh['unique_bins_top1']}/279 top1 ({bh['unique_nexto_top1']}/90 Nexto, {bh['unique_added_top1']}/189 Added) | "
            f"top5={bh['unique_bins_top5']}/279 | H1={bh['entropy_top1_nats']:.2f} ({bh['entropy_top1_pct_max']:.1f}%) | "
            f"P-vs-O cos={bh['player_vs_opponent_top1_cosine']:.6f} JSD={bh['player_vs_opponent_top1_jsd']:.6f}"
        )
        print(
            f"  Temporal persistence: bin={tc['same_bin_rate']:.3f} thr={tc['same_throttle_rate']:.3f} "
            f"str={tc['same_steer_rate']:.3f} boost={tc['same_boost_rate']:.3f} hb={tc['same_handbrake_rate']:.3f}"
        )
        print(
            f"  Tile seam check (n={ts['seam_n']}): seam boost={ts['seam_boost_acc']:.4f} flip={ts['seam_flip_rate']:.4f} conf={ts['seam_mean_conf']:.4f} "
            f"vs intr boost={ts['intr_boost_acc']:.4f} flip={ts['intr_flip_rate']:.4f} conf={ts['intr_mean_conf']:.4f}"
        )
        print("  Team x Perspective (Blue vs Orange & L/R symmetry):")
        for gk, gv in b["perspective_x_team"].items():
            if gv["valid_rows"] == 0:
                continue
            lr = gv["lr_balance"]
            print(
                f"    {gk:16s}: n={gv['valid_rows']:,} | boost={gv['boost_acc']:.4f} | "
                f"jump exact={gv['jump_exact_recall']:.4f} pm1_F1={gv['jump_pm1_f1_top1']:.4f} | "
                f"L/R steer={lr['steer_neg_share_of_turns']:.4f} yaw={lr['yaw_neg_share_of_yaws']:.4f} roll={lr['roll_neg_share_of_rolls']:.4f}"
            )
        print("  Regime controls (Ground vs Air):")
        for rk, rv in b["regime_controls"].items():
            print(
                f"    {rk:6s}: n={rv['n']:,} | conf={rv['mean_conf']:.4f} top5_mass={rv['mean_top5_mass']:.4f} | "
                f"thr(-/0/+)={rv['throttle_neg_zero_pos']} str(-/0/+)={rv['steer_neg_zero_pos']} | "
                f"pit={rv['pitch_nonzero']:.3f} yaw={rv['yaw_nonzero']:.3f} rol={rv['roll_nonzero']:.3f} | "
                f"jmp={rv['jump_on']:.3f} bst={rv['boost_on']:.3f} hb={rv['handbrake_on']:.3f}"
            )
        if b.get("dodge_direction_gate"):
            dg = b["dodge_direction_gate"]
            print("  Dodge-Direction Physics Gate (Player p0 / Opponent p1):")
            for pair_lbl, k0, k1 in (("Frontflips (p<0)", "p0_fwd", "p1_fwd"), ("Backflips  (p>0)", "p0_bck", "p1_bck"),
                                     ("Rightflips (r>0)", "p0_rgt", "p1_rgt"), ("Leftflips  (r<0)", "p0_lft", "p1_lft")):
                v0, v1 = dg[k0], dg[k1]
                print(
                    f"    {pair_lbl}: p0={v0['right_sign_rate']*100:5.1f}% (mean={v0['mean_ctrl']:+.2f}, n={v0['n']:4d}) | "
                    f"p1={v1['right_sign_rate']*100:5.1f}% (mean={v1['mean_ctrl']:+.2f}, n={v1['n']:4d})"
                )
        print("  Confidence calibration:")
        for k, v in b["confidence_calibration"].items():
            print(f"    conf {k:9s}: share={v['share']*100:5.1f}% | top5_mass={v['mean_top5_mass']:.4f} | boost_acc={v['boost_acc']:.4f}")
    if result.get("cross_split"):
        print(f"\n--- Cross-Split (GC vs Champ3) ---\n  {result['cross_split']}")
    print("=" * 78)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--splits", nargs="+", default=["gc", "champ3"])
    ap.add_argument("--src-root", type=str, default="v2-15hz")
    ap.add_argument("--idm-root", type=str, default="v2-15hz-idm")
    ap.add_argument("--deep-shards", type=int, default=6, help="Stratified shards per split for Layer B deep audit")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--allow-partial", action="store_true", help="Do not fail Layer A on unlabeled source shards (for small-scale test runs)")
    ap.add_argument("--out", type=Path, default=ROOT / "diagnostics" / "results" / "b2_corpus_audit.json")
    args = ap.parse_args()

    t0 = time.perf_counter()
    b2 = B2Client()

    layer_a: dict[str, dict] = {}
    layer_b: dict[str, dict] = {}
    sidecars_by_split: dict[str, list[tuple[str, dict]]] = {}

    for sp in args.splits:
        rep_a, scs = audit_split_layer_a(b2, sp, args.src_root, args.idm_root, workers=args.workers)
        layer_a[sp] = rep_a
        sidecars_by_split[sp] = scs

    for idx, sp in enumerate(args.splits):
        stems = _pick_deep_shards(sidecars_by_split[sp], args.deep_shards, seed=args.seed + idx)
        if stems:
            layer_b[sp] = audit_split_layer_b(b2, sp, stems, args.src_root, args.idm_root)

    # Cross-split consistency (gc vs champ3) if both audited
    cross_split = {}
    if "gc" in layer_b and "champ3" in layer_b:
        c_gc = np.asarray(layer_b["gc"]["_bin_counts_total"], dtype=np.float64)
        c_c3 = np.asarray(layer_b["champ3"]["_bin_counts_total"], dtype=np.float64)
        cross_split["gc_vs_champ3_top1_cosine"] = round(_cosine_sim(c_gc, c_c3), 6)
        cross_split["gc_vs_champ3_top1_jsd"] = round(_js_divergence(c_gc, c_c3), 6)

    for rep in layer_b.values():
        rep.pop("_bin_counts_total", None)

    verdict = compute_verdict(layer_a, layer_b, allow_partial=args.allow_partial)
    result = {
        "audit_version": "1.0",
        "elapsed_seconds": round(time.perf_counter() - t0, 1),
        "expected_table_fingerprint": EXPECTED_FINGERPRINT,
        "verdict": verdict,
        "cross_split": cross_split,
        "layer_a": layer_a,
        "layer_b": layer_b,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print_summary(result)
    print(f"\nSaved full audit report to {args.out}")
    if verdict["status"] == "FAIL":
        sys.exit(1)


if __name__ == "__main__":
    main()
