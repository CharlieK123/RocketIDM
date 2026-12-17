"""Fast GPU-batched Backblaze v2-15hz shard pseudo-labeler (Production RocketIDM).

Produces 1-to-1 row-aligned pseudo-labels for Backblaze 70-dim float16 replay shards:
  - Uses the winning Human-Polish 5.43M-param IDM checkpoint by default:
      runs/production_b2/models/prod_b2_human_polish_6m/best_ema_compat.pt
  - Strictly isolates the ±10-frame Transformer context at BOTH replay boundaries AND
    goal-reset/pause gaps (env.dt > 0.25s) so no window ever crosses a reset.
  - Labels BOTH perspectives in one pass: col 0 = shard `player`, col 1 = shard `opponent`.
  - Outputs compact zstd-compressed NPZ (`shard_NNNNN.idm.npz.zst`) + JSON sidecar
    (`shard_NNNNN.idm.json`) containing:
      * top1       : uint16[N, 2]     (0..278 action IDs; 65535 where invalid)
      * conf       : float16[N, 2]    (Top-1 softmax probability)
      * topk_ids   : uint16[N, 2, K]  (when --top-k > 1, default K=5)
      * topk_probs : float16[N, 2, K] (when --top-k > 1, default K=5)
      * valid      : bool[N]          (True iff transition i -> i+1 is in-segment & dt <= 0.25s)

Loading in Rocket_BC (2 lines):
    import io, numpy as np, zstandard as zstd
    with open("shard_00000.idm.npz.zst", "rb") as f:
        lbl = np.load(io.BytesIO(zstd.ZstdDecompressor().decompress(f.read())))
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

import numpy as np
import torch
import zstandard as zstd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from actions import N_CLASSES, read_table, table_fingerprint
from diagnostics.b2_audit import b2_authorize, b2_download, b2_post, load_env
from diagnostics.gpu_models import IDMTransformer
from production_b2.b2_features import B2_FEATURE_DIM, extract_b2_features, shard_to_b2_inputs

DEFAULT_CKPT = ROOT / "runs" / "production_b2" / "models" / "prod_b2_human_polish_6m" / "best_ema_compat.pt"
INVALID_ACTION = np.uint16(65535)
GAP_DT_THRESHOLD = 0.25  # Backblaze collapses pauses/goals > 250 ms into a single large env.dt step

_, TABLE = read_table(ROOT / "actions_279.csv")
TABLE_FINGERPRINT = table_fingerprint(TABLE)


class ShardLabeler:
    """Fast GPU bf16 batched inference engine for Backblaze v2-15hz shards."""

    def __init__(self, ckpt_path: Path, device: torch.device, batch_size: int = 8192, top_k: int = 5):
        self.ckpt_path = ckpt_path.resolve()
        self.device = device
        self.batch_size = int(batch_size)
        self.top_k = int(top_k)
        assert 1 <= self.top_k <= N_CLASSES

        ck = torch.load(self.ckpt_path, map_location="cpu", weights_only=True)
        assert ck["table_sha256"] == TABLE_FINGERPRINT, "Checkpoint table SHA-256 mismatch!"
        self.ck_meta = {
            "name": ck.get("name", self.ckpt_path.parent.name),
            "format": ck.get("format", "unknown"),
            "epoch": int(ck.get("epoch", -1)),
            "parameters": int(ck.get("parameters", 0)),
            "table_sha256": ck["table_sha256"],
        }
        self.before = int(ck["before"])
        self.after = int(ck["after"])
        self.window = self.before + self.after + 1
        self.offsets = np.arange(-self.before, self.after + 1, dtype=np.int32)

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

    @staticmethod
    def _extract_replay_segments(
        blk: np.ndarray,
        start_row: int,
        self_team: str,
    ) -> list[tuple[int, np.ndarray, bool]]:
        """Split one replay into contiguous segments across goal resets/pauses (dt > 0.25s)
        and extract 106-dim B2 features per segment.

        Returns list of (global_row_start, feats[T_seg, 2, 106] float16, swap_player_opp).
        """
        L = len(blk)
        if L < 2:
            return []
        dt = blk[:, 69].astype(np.float32)
        # Gap at row k means transition (k-1 -> k) crossed a goal reset or pause
        gap_idx = np.flatnonzero(dt[1:] > GAP_DT_THRESHOLD) + 1
        cuts = [0] + gap_idx.tolist() + [L]
        swap_po = self_team != "blue"

        segs: list[tuple[int, np.ndarray, bool]] = []
        for a, b in zip(cuts[:-1], cuts[1:]):
            if b - a < 2:
                continue
            sub = blk[a:b]
            raw41, actors, hit_team, sub_dt = shard_to_b2_inputs(sub, self_team)
            feats = extract_b2_features(raw41, actors, hit_team, sub_dt, quantize_b2=False).astype(np.float16)
            segs.append((start_row + a, feats, swap_po))
        return segs

    @torch.inference_mode()
    def _infer_chunk(
        self,
        chunk_segs: list[tuple[int, np.ndarray, bool]],
        out_top1: np.ndarray,
        out_conf: np.ndarray,
        out_topk_ids: np.ndarray | None,
        out_topk_probs: np.ndarray | None,
        out_valid: np.ndarray,
    ) -> None:
        """Run one GPU-resident chunk of segments (~200k-400k transitions) through the model."""
        if not chunk_segs:
            return
        total_rows = sum(f.shape[0] * 2 for _, f, _ in chunk_segs)
        feats_flat = np.zeros((total_rows + 1, B2_FEATURE_DIM), dtype=np.float16)
        win_idx = np.empty((total_rows, self.window), dtype=np.int32)
        pad_mask = np.empty((total_rows, self.window), dtype=bool)

        cursor = 0
        for _, f, _ in chunk_segs:
            T = f.shape[0]
            n = 2 * T
            base = cursor + 1
            feats_flat[base : base + n] = f.reshape(n, B2_FEATURE_DIM)
            steps = np.arange(T, dtype=np.int32)[:, None] + self.offsets[None, :]
            oob = (steps < 0) | (steps >= T)
            clipped = np.clip(steps, 0, T - 1)
            for p in (0, 1):
                rids = np.where(oob, 0, base + 2 * clipped + p)
                win_idx[cursor + p : cursor + n : 2] = rids
                pad_mask[cursor + p : cursor + n : 2] = oob
            cursor += n

        feats_gpu = torch.from_numpy(feats_flat).to(self.device, non_blocking=True)
        win_gpu = torch.from_numpy(win_idx).to(self.device, non_blocking=True)
        pad_gpu = torch.from_numpy(pad_mask).to(self.device, non_blocking=True)

        pred_ids = np.empty((total_rows, self.top_k), dtype=np.uint16)
        pred_probs = np.empty((total_rows, self.top_k), dtype=np.float16)

        for start in range(0, total_rows, self.batch_size):
            end = min(start + self.batch_size, total_rows)
            x = feats_gpu[win_gpu[start:end]].to(torch.bfloat16)
            pm = pad_gpu[start:end]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                logits = self.model(x, pm)
            probs = torch.softmax(logits.float(), dim=-1)
            vals, idxs = torch.topk(probs, k=self.top_k, dim=-1)
            pred_ids[start:end] = idxs.to(torch.int32).cpu().numpy().astype(np.uint16)
            pred_probs[start:end] = vals.to(torch.float16).cpu().numpy()

        del feats_gpu, win_gpu, pad_gpu

        # Scatter back into shard-row-aligned arrays (col 0 = player, col 1 = opponent)
        cursor = 0
        for g_start, f, swap_po in chunk_segs:
            T = f.shape[0]
            n = 2 * T
            ids_t = pred_ids[cursor : cursor + n].reshape(T, 2, self.top_k)
            prb_t = pred_probs[cursor : cursor + n].reshape(T, 2, self.top_k)
            if swap_po:
                # In IDM slot order, 0=blue, 1=orange; shard expects col 0=player (orange), col 1=opp (blue)
                ids_t = ids_t[:, [1, 0], :]
                prb_t = prb_t[:, [1, 0], :]
            sl = slice(g_start, g_start + T)
            out_top1[sl] = ids_t[:, :, 0]
            out_conf[sl] = prb_t[:, :, 0]
            if out_topk_ids is not None and out_topk_probs is not None:
                out_topk_ids[sl] = ids_t
                out_topk_probs[sl] = prb_t
            out_valid[sl] = True
            cursor += n

    def label_shard(
        self,
        zst_path: Path,
        json_path: Path,
        out_zst_path: Path,
        out_json_path: Path,
        cpu_workers: int = 8,
        chunk_rows: int = 250_000,
    ) -> dict:
        t0 = time.perf_counter()
        meta = json.loads(json_path.read_text(encoding="utf-8"))
        N, D = int(meta["shape"][0]), int(meta["shape"][1])
        assert D == 70, f"Expected 70-dim v2-15hz shard, got {D}"

        # Decompress entire shard into memory (~357 MB for 2.55M x 70 float16)
        t_dec0 = time.perf_counter()
        with open(zst_path, "rb") as f:
            raw = zstd.ZstdDecompressor().stream_reader(f).read()
        arr = np.frombuffer(raw, dtype=np.float16).reshape(N, D)
        del raw
        t_dec = time.perf_counter() - t_dec0

        # Allocate shard-aligned output arrays
        out_top1 = np.full((N, 2), INVALID_ACTION, dtype=np.uint16)
        out_conf = np.zeros((N, 2), dtype=np.float16)
        out_topk_ids = np.full((N, 2, self.top_k), INVALID_ACTION, dtype=np.uint16) if self.top_k > 1 else None
        out_topk_probs = np.zeros((N, 2, self.top_k), dtype=np.float16) if self.top_k > 1 else None
        out_valid = np.zeros(N, dtype=bool)

        replays = meta["replays"]
        t_feat = 0.0
        t_gpu = 0.0

        def _extract_one(rep: dict):
            s, L = int(rep["start"]), int(rep["length"])
            if s + L > N or L < 2:
                return []
            return self._extract_replay_segments(arr[s : s + L], s, rep.get("self_team", "blue"))

        # Process replays in chunks so RAM stays bounded (<1.5 GB) while keeping GPU saturated
        with ThreadPoolExecutor(max_workers=cpu_workers) as pool:
            batch_reps: list[dict] = []
            batch_n = 0
            for rep in replays:
                batch_reps.append(rep)
                batch_n += int(rep["length"])
                if batch_n >= chunk_rows:
                    tf0 = time.perf_counter()
                    segs = []
                    for s_list in pool.map(_extract_one, batch_reps):
                        segs.extend(s_list)
                    t_feat += time.perf_counter() - tf0

                    tg0 = time.perf_counter()
                    self._infer_chunk(segs, out_top1, out_conf, out_topk_ids, out_topk_probs, out_valid)
                    t_gpu += time.perf_counter() - tg0
                    batch_reps.clear()
                    batch_n = 0

            if batch_reps:
                tf0 = time.perf_counter()
                segs = []
                for s_list in pool.map(_extract_one, batch_reps):
                    segs.extend(s_list)
                t_feat += time.perf_counter() - tf0

                tg0 = time.perf_counter()
                self._infer_chunk(segs, out_top1, out_conf, out_topk_ids, out_topk_probs, out_valid)
                t_gpu += time.perf_counter() - tg0

        # Quick live telemetry check on player (col 0) boost_active agreement & sanity
        assert not np.isnan(out_conf).any(), "NaN detected in confidence scores!"
        valid_n = int(out_valid.sum())
        c_idx = {n: i for i, n in enumerate(meta["feature_names"])}
        live_mask = (
            out_valid
            & (arr[:, c_idx["env.kickoff"]] == 0)
            & (arr[:, c_idx["player.demolished"]] == 0)
        )
        # Fuel-available boost_active agreement check (player col 0)
        has_fuel = live_mask & (arr[:, c_idx["player.boost"]] > 1.5)
        boost_acc = None
        if int(has_fuel.sum()) > 100:
            # Real Backblaze boost_active peaks at t+1 (and also check t)
            idx_hf = np.flatnonzero(has_fuel)
            idx_hf = idx_hf[idx_hf + 1 < N]
            gt_b = (arr[idx_hf, c_idx["player.boost_active"]] > 0) | (arr[idx_hf + 1, c_idx["player.boost_active"]] > 0)
            pr_b = TABLE[out_top1[idx_hf, 0], 6] > 0.5
            boost_acc = float((gt_b == pr_b).mean())

        mean_conf = float(out_conf[out_valid, 0].astype(np.float32).mean()) if valid_n else 0.0
        conf_ge_070 = float((out_conf[out_valid, 0] >= 0.70).mean()) if valid_n else 0.0
        bins_used = int(len(np.unique(out_top1[out_valid]))) if valid_n else 0

        # Pack to zstd-compressed NPZ (fast level-3 compression, atomic write)
        t_save0 = time.perf_counter()
        out_zst_path.parent.mkdir(parents=True, exist_ok=True)
        buf = io.BytesIO()
        payload = {
            "top1": out_top1,
            "conf": out_conf,
            "valid": out_valid,
        }
        if out_topk_ids is not None and out_topk_probs is not None:
            payload["topk_ids"] = out_topk_ids
            payload["topk_probs"] = out_topk_probs
        np.savez(buf, **payload)
        compressed = zstd.ZstdCompressor(level=3, threads=4).compress(buf.getvalue())
        tmp_zst = out_zst_path.with_suffix(out_zst_path.suffix + ".tmp")
        tmp_zst.write_bytes(compressed)
        tmp_zst.replace(out_zst_path)
        t_save = time.perf_counter() - t_save0

        total_s = time.perf_counter() - t0
        sidecar = {
            "source_shard": zst_path.name,
            "rows": N,
            "valid_rows": valid_n,
            "replays": len(replays),
            "perspectives": ["player", "opponent"],
            "top_k": self.top_k,
            "invalid_action_sentinel": int(INVALID_ACTION),
            "gap_dt_threshold": GAP_DT_THRESHOLD,
            "checkpoint": self.ck_meta,
            "telemetry": {
                "mean_confidence_player": round(mean_conf, 4),
                "conf_ge_070_rate": round(conf_ge_070, 4),
                "unique_bins_used": bins_used,
                "boost_active_agreement": round(boost_acc, 4) if boost_acc is not None else None,
            },
            "output_bytes": len(compressed),
            "timing_seconds": {
                "total": round(total_s, 2),
                "decompress": round(t_dec, 2),
                "features_cpu": round(t_feat, 2),
                "inference_gpu": round(t_gpu, 2),
                "compress_save": round(t_save, 2),
                "rows_per_sec": round(N / max(total_s, 1e-6), 0),
            },
        }
        tmp_json = out_json_path.with_suffix(out_json_path.suffix + ".tmp")
        tmp_json.write_text(json.dumps(sidecar, indent=2), encoding="utf-8")
        tmp_json.replace(out_json_path)
        return sidecar


def b2_list_prefix(api_url: str, auth_token: str, bucket_id: str, prefix: str) -> list[str]:
    names: list[str] = []
    start_name = None
    while True:
        payload = {"bucketId": bucket_id, "prefix": prefix, "maxFileCount": 10000}
        if start_name is not None:
            payload["startFileName"] = start_name
        res = b2_post(api_url, auth_token, "b2_list_file_names", payload)
        files = res.get("files", [])
        names.extend(f["fileName"] for f in files)
        start_name = res.get("nextFileName")
        if not start_name:
            break
    return names


def b2_upload_bytes(
    api_url: str,
    auth_token: str,
    bucket_id: str,
    remote_name: str,
    data: bytes,
    content_type: str = "application/octet-stream",
    retries: int = 4,
) -> None:
    sha1 = hashlib.sha1(data).hexdigest()
    enc_name = urllib.parse.quote(remote_name, safe="/")
    for attempt in range(retries):
        try:
            up = b2_post(api_url, auth_token, "b2_get_upload_url", {"bucketId": bucket_id})
            req = urllib.request.Request(
                up["uploadUrl"],
                data=data,
                headers={
                    "Authorization": up["authorizationToken"],
                    "X-Bz-File-Name": enc_name,
                    "Content-Type": content_type,
                    "X-Bz-Content-Sha1": sha1,
                    "Content-Length": str(len(data)),
                },
            )
            with urllib.request.urlopen(req, timeout=180) as resp:
                if resp.status == 200:
                    return
        except Exception as exc:
            if attempt == retries - 1:
                raise
            time.sleep(2.0 * (attempt + 1))


def main() -> None:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=Path, default=DEFAULT_CKPT)
    ap.add_argument("--local-dir", type=Path, default=None, help="Directory with local shard_*.zst + .json files")
    ap.add_argument("--b2-prefix", type=str, default=None, help="Backblaze B2 prefix, e.g. v2-15hz/champ3/")
    ap.add_argument("--out-dir", type=Path, required=True, help="Local directory for .idm.npz.zst + .idm.json outputs")
    ap.add_argument("--upload-prefix", type=str, default=None, help="Optional B2 prefix to upload outputs back to")
    ap.add_argument("--delete-local-after-upload", action="store_true")
    ap.add_argument("--top-k", type=int, default=5, help="Number of top action IDs/probs to save (1 or 5)")
    ap.add_argument("--batch-size", type=int, default=8192)
    ap.add_argument("--cpu-workers", type=int, default=8)
    ap.add_argument("--max-shards", type=int, default=0, help="0 = process all matching shards")
    ap.add_argument("--start-index", type=int, default=0)
    args = ap.parse_args()

    assert (args.local_dir is not None) ^ (args.b2_prefix is not None), "Pass exactly one of --local-dir or --b2-prefix"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    labeler = ShardLabeler(args.checkpoint, device=device, batch_size=args.batch_size, top_k=args.top_k)
    print(
        f"Loaded {labeler.ck_meta['name']} (ep {labeler.ck_meta['epoch']}, "
        f"{labeler.ck_meta['parameters']:,} params) on {device} | top_k={args.top_k} bs={args.batch_size}",
        flush=True,
    )

    if args.local_dir is not None:
        shards = sorted(args.local_dir.glob("shard_*.zst"))
        shards = [p for p in shards if not p.name.endswith(".idm.npz.zst")]
        shards = shards[args.start_index :]
        if args.max_shards > 0:
            shards = shards[: args.max_shards]
        assert shards, f"No shard_*.zst found in {args.local_dir}"

        for i, zst_p in enumerate(shards, 1):
            stem = zst_p.name[:-4]  # strip .zst
            json_p = zst_p.with_suffix(".json")
            out_zst = args.out_dir / f"{stem}.idm.npz.zst"
            out_json = args.out_dir / f"{stem}.idm.json"
            if out_json.is_file() and out_zst.is_file():
                print(f"[{i}/{len(shards)}] {stem} already labeled, skipping.", flush=True)
                continue
            sc = labeler.label_shard(zst_p, json_p, out_zst, out_json, cpu_workers=args.cpu_workers)
            tm = sc["timing_seconds"]
            tl = sc["telemetry"]
            print(
                f"[{i}/{len(shards)}] {stem}: {sc['valid_rows']:,}/{sc['rows']:,} valid | "
                f"boost_acc={tl['boost_active_agreement']} conf={tl['mean_confidence_player']:.3f} "
                f"(>=0.70:{tl['conf_ge_070_rate']*100:.1f}%) bins={tl['unique_bins_used']}/279 | "
                f"{sc['output_bytes']/1e6:.1f} MB | {tm['total']:.1f}s ({tm['rows_per_sec']:,.0f} rows/s)",
                flush=True,
            )
        return

    # Backblaze B2 streaming mode
    env = load_env()
    auth = b2_authorize(env["B2_KEY_ID"], env["B2_APP_KEY"])
    api_url = auth["apiUrl"]
    dl_url = auth["downloadUrl"]
    token = auth["authorizationToken"]
    bucket_name = env["B2_BUCKET"]
    buckets = b2_post(api_url, token, "b2_list_buckets", {"accountId": auth["accountId"], "bucketName": bucket_name})
    bucket_id = buckets["buckets"][0]["bucketId"]

    prefix = args.b2_prefix
    if not prefix.endswith("/"):
        prefix += "/"
    all_files = b2_list_prefix(api_url, token, bucket_id, prefix)
    shard_zsts = sorted(f for f in all_files if f.endswith(".zst") and not f.endswith(".idm.npz.zst"))

    existing_remote = set()
    if args.upload_prefix:
        up_pref = args.upload_prefix if args.upload_prefix.endswith("/") else args.upload_prefix + "/"
        existing_remote = set(b2_list_prefix(api_url, token, bucket_id, up_pref))
    else:
        up_pref = None

    shard_zsts = shard_zsts[args.start_index :]
    if args.max_shards > 0:
        shard_zsts = shard_zsts[: args.max_shards]

    tmp_cache = args.out_dir / "_tmp_download"
    tmp_cache.mkdir(parents=True, exist_ok=True)
    print(f"Found {len(shard_zsts):,} B2 shards under {prefix}", flush=True)

    for i, remote_zst in enumerate(shard_zsts, 1):
        rel_name = remote_zst[len(prefix) :]
        stem = rel_name[:-4]
        out_zst = args.out_dir / f"{stem}.idm.npz.zst"
        out_json = args.out_dir / f"{stem}.idm.json"
        if up_pref and f"{up_pref}{stem}.idm.json" in existing_remote:
            continue
        if out_json.is_file() and out_zst.is_file() and not up_pref:
            continue

        loc_zst = tmp_cache / f"{stem}.zst"
        loc_json = tmp_cache / f"{stem}.json"
        try:
            b2_download(dl_url, token, bucket_name, remote_zst, loc_zst)
            b2_download(dl_url, token, bucket_name, remote_zst[:-4] + ".json", loc_json)
            sc = labeler.label_shard(loc_zst, loc_json, out_zst, out_json, cpu_workers=args.cpu_workers)
            if up_pref:
                b2_upload_bytes(api_url, token, bucket_id, f"{up_pref}{stem}.idm.npz.zst", out_zst.read_bytes())
                b2_upload_bytes(
                    api_url, token, bucket_id, f"{up_pref}{stem}.idm.json", out_json.read_bytes(), "application/json"
                )
                if args.delete_local_after_upload:
                    out_zst.unlink(missing_ok=True)
                    out_json.unlink(missing_ok=True)
            tm = sc["timing_seconds"]
            tl = sc["telemetry"]
            print(
                f"[{i}/{len(shard_zsts)}] {stem}: {sc['valid_rows']:,}/{sc['rows']:,} valid | "
                f"boost_acc={tl['boost_active_agreement']} conf={tl['mean_confidence_player']:.3f} | "
                f"{sc['output_bytes']/1e6:.1f} MB | {tm['total']:.1f}s ({tm['rows_per_sec']:,.0f} rows/s)",
                flush=True,
            )
        finally:
            loc_zst.unlink(missing_ok=True)
            loc_json.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
