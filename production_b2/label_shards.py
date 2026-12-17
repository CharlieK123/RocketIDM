"""Fast GPU-batched & 3-stage pipelined Backblaze v2-15hz shard pseudo-labeler (Production RocketIDM).

Produces 1-to-1 row-aligned pseudo-labels for Backblaze 70-dim float16 replay shards:
  - Uses the winning Human-Polish 5.43M-param IDM checkpoint by default:
      runs/production_b2/models/prod_b2_human_polish_6m/best_ema_compat.pt
    (or auto-downloads from Backblaze B2 via --checkpoint-b2 on Colab / cloud GPUs).
  - Strictly isolates the ±10-frame Transformer context at BOTH replay boundaries AND
    goal-reset/pause gaps (env.dt > 0.25s) so no window ever crosses a reset.
  - Supports --perspectives both (default: col 0 = player, col 1 = opponent) or player-only.
  - A100 / cloud optimizations:
      * --compile (torch.compile with dynamic=True on Linux GPUs)
      * Overlapped CPU feature extraction + GPU bf16 inference within each shard
      * Background prefetch (B2 download) + background B2 upload across shards
      * Automatic B2 auth-token refresh every 8h (never expires on long runs)
      * --worker-id / --num-workers sharding for multi-Colab parallel labeling
      * Reads B2 credentials from env vars (B2_BUCKET, B2_KEY_ID, B2_APP_KEY) or .local/b2.env.
  - Outputs compact zstd-compressed NPZ (`shard_NNNNN.idm.npz.zst`) + JSON sidecar
    (`shard_NNNNN.idm.json`) containing:
      * top1       : uint16[N, P]     (0..278 action IDs; 65535 where invalid; P=2 or 1)
      * conf       : float16[N, P]    (Top-1 softmax probability)
      * topk_ids   : uint16[N, P, K]  (when --top-k > 1, default K=5)
      * topk_probs : float16[N, P, K] (when --top-k > 1, default K=5)
      * valid      : bool[N]          (True iff transition i -> i+1 is in-segment & dt <= 0.25s)

Loading in Rocket_BC (2 lines):
    import io, numpy as np, zstandard as zstd
    lbl = np.load(io.BytesIO(zstd.ZstdDecompressor().decompress(open("shard_00000.idm.npz.zst", "rb").read())))
"""

from __future__ import annotations

import argparse
from concurrent.futures import Future, ThreadPoolExecutor
import hashlib
import io
import json
import os
from pathlib import Path
import queue
import sys
import threading
import time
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


def _fmt_duration(seconds: float) -> str:
    s = max(0, int(round(seconds)))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    if h > 0:
        return f"{h}h {m:02d}m {sec:02d}s"
    if m > 0:
        return f"{m}m {sec:02d}s"
    return f"{sec}s"


def load_b2_credentials() -> dict[str, str]:
    """Load Backblaze credentials from environment variables (e.g. Colab Secrets) or .local/b2.env."""
    keys = ("B2_BUCKET", "B2_KEY_ID", "B2_APP_KEY")
    if all(os.environ.get(k) for k in keys):
        return {k: os.environ[k].strip() for k in keys}
    return load_env()


class B2Client:
    """Thread-safe Backblaze B2 client with automatic 8-hour auth token refresh."""

    def __init__(self) -> None:
        self.env = load_b2_credentials()
        self.bucket_name = self.env["B2_BUCKET"]
        self._lock = threading.Lock()
        self._auth_time = 0.0
        self.api_url = ""
        self.dl_url = ""
        self.token = ""
        self.bucket_id = ""
        self._refresh(force=True)

    def _refresh(self, force: bool = False) -> None:
        with self._lock:
            if not force and (time.time() - self._auth_time) < 8 * 3600:
                return
            auth = b2_authorize(self.env["B2_KEY_ID"], self.env["B2_APP_KEY"])
            self.api_url = auth["apiUrl"]
            self.dl_url = auth["downloadUrl"]
            self.token = auth["authorizationToken"]
            if not self.bucket_id:
                buckets = b2_post(
                    self.api_url, self.token, "b2_list_buckets",
                    {"accountId": auth["accountId"], "bucketName": self.bucket_name},
                )
                self.bucket_id = buckets["buckets"][0]["bucketId"]
            self._auth_time = time.time()

    def list_prefix(self, prefix: str) -> list[str]:
        self._refresh()
        names: list[str] = []
        start_name = None
        while True:
            payload = {"bucketId": self.bucket_id, "prefix": prefix, "maxFileCount": 10000}
            if start_name is not None:
                payload["startFileName"] = start_name
            res = b2_post(self.api_url, self.token, "b2_list_file_names", payload)
            names.extend(f["fileName"] for f in res.get("files", []))
            start_name = res.get("nextFileName")
            if not start_name:
                break
        return names

    def download(self, remote_name: str, dest: Path, retries: int = 4) -> Path:
        self._refresh()
        for attempt in range(retries):
            try:
                return b2_download(self.dl_url, self.token, self.bucket_name, remote_name, dest)
            except Exception:
                if attempt == retries - 1:
                    raise
                self._refresh(force=True)
                dest.unlink(missing_ok=True)
                time.sleep(2.0 * (attempt + 1))
        return dest

    def upload_bytes(
        self,
        remote_name: str,
        data: bytes,
        content_type: str = "application/octet-stream",
        retries: int = 5,
    ) -> None:
        self._refresh()
        sha1 = hashlib.sha1(data).hexdigest()
        enc_name = urllib.parse.quote(remote_name, safe="/")
        for attempt in range(retries):
            try:
                up = b2_post(self.api_url, self.token, "b2_get_upload_url", {"bucketId": self.bucket_id})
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
                with urllib.request.urlopen(req, timeout=240) as resp:
                    if resp.status == 200:
                        return
            except Exception:
                if attempt == retries - 1:
                    raise
                self._refresh(force=True)
                time.sleep(2.0 * (attempt + 1))


class ShardLabeler:
    """Fast GPU bf16 batched inference engine for Backblaze v2-15hz shards."""

    def __init__(
        self,
        ckpt_path: Path,
        device: torch.device,
        batch_size: int = 0,
        top_k: int = 5,
        perspectives: str = "both",
        use_compile: bool = False,
    ):
        self.ckpt_path = ckpt_path.resolve()
        self.device = device
        self.top_k = int(top_k)
        self.perspectives = perspectives
        assert self.perspectives in ("both", "player")
        self.n_persp = 2 if self.perspectives == "both" else 1
        assert 1 <= self.top_k <= N_CLASSES

        if batch_size <= 0:
            if device.type == "cuda":
                vram_gb = torch.cuda.get_device_properties(device).total_memory / 1e9
                self.batch_size = 16384 if vram_gb >= 20.0 else 8192
            else:
                self.batch_size = 2048
        else:
            self.batch_size = int(batch_size)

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

        model = IDMTransformer(
            in_dim=int(ck["in_dim"]),
            before=self.before,
            after=self.after,
            width=int(ck["width"]),
            layers=int(ck["layers"]),
            heads=int(ck["heads"]),
            dropout=float(ck.get("dropout", 0.1)),
        )
        model.load_state_dict(ck["model"])
        model.to(device).eval()
        if use_compile:
            model = torch.compile(model, dynamic=True)
        self.model = model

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
        """Run one GPU-resident chunk of segments through the model."""
        if not chunk_segs:
            return
        P = self.n_persp
        total_rows = sum(f.shape[0] * P for _, f, _ in chunk_segs)
        feats_flat = np.zeros((total_rows + 1, B2_FEATURE_DIM), dtype=np.float16)
        win_idx = np.empty((total_rows, self.window), dtype=np.int32)
        pad_mask = np.empty((total_rows, self.window), dtype=bool)

        cursor = 0
        for _, f, swap_po in chunk_segs:
            T = f.shape[0]
            base = cursor + 1
            steps = np.arange(T, dtype=np.int32)[:, None] + self.offsets[None, :]
            oob = (steps < 0) | (steps >= T)
            clipped = np.clip(steps, 0, T - 1)
            if P == 2:
                n = 2 * T
                feats_flat[base : base + n] = f.reshape(n, B2_FEATURE_DIM)
                for p in (0, 1):
                    rids = np.where(oob, 0, base + 2 * clipped + p)
                    win_idx[cursor + p : cursor + n : 2] = rids
                    pad_mask[cursor + p : cursor + n : 2] = oob
                cursor += n
            else:
                p_slot = 1 if swap_po else 0
                feats_flat[base : base + T] = f[:, p_slot, :]
                win_idx[cursor : cursor + T] = np.where(oob, 0, base + clipped)
                pad_mask[cursor : cursor + T] = oob
                cursor += T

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

        # Scatter back into shard-row-aligned arrays (col 0 = player, optional col 1 = opponent)
        cursor = 0
        for g_start, f, swap_po in chunk_segs:
            T = f.shape[0]
            n = P * T
            ids_t = pred_ids[cursor : cursor + n].reshape(T, P, self.top_k)
            prb_t = pred_probs[cursor : cursor + n].reshape(T, P, self.top_k)
            if P == 2 and swap_po:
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

        t_dec0 = time.perf_counter()
        with open(zst_path, "rb") as f:
            raw = zstd.ZstdDecompressor().stream_reader(f).read()
        arr = np.frombuffer(raw, dtype=np.float16).reshape(N, D)
        del raw
        t_dec = time.perf_counter() - t_dec0

        P = self.n_persp
        out_top1 = np.full((N, P), INVALID_ACTION, dtype=np.uint16)
        out_conf = np.zeros((N, P), dtype=np.float16)
        out_topk_ids = np.full((N, P, self.top_k), INVALID_ACTION, dtype=np.uint16) if self.top_k > 1 else None
        out_topk_probs = np.zeros((N, P, self.top_k), dtype=np.float16) if self.top_k > 1 else None
        out_valid = np.zeros(N, dtype=bool)

        replays = meta["replays"]
        # Partition replays into chunks (~250k rows each)
        replay_chunks: list[list[dict]] = []
        cur_batch: list[dict] = []
        cur_n = 0
        for rep in replays:
            cur_batch.append(rep)
            cur_n += int(rep["length"])
            if cur_n >= chunk_rows:
                replay_chunks.append(cur_batch)
                cur_batch = []
                cur_n = 0
        if cur_batch:
            replay_chunks.append(cur_batch)

        def _extract_one(rep: dict):
            s, L = int(rep["start"]), int(rep["length"])
            if s + L > N or L < 2:
                return []
            return self._extract_replay_segments(arr[s : s + L], s, rep.get("self_team", "blue"))

        def _extract_chunk(reps: list[dict], pool: ThreadPoolExecutor):
            segs = []
            for s_list in pool.map(_extract_one, reps):
                segs.extend(s_list)
            return segs

        # Overlap CPU feature extraction of chunk k+1 with GPU inference of chunk k!
        t_feat_wait = 0.0
        t_gpu = 0.0
        rows_done = 0
        n_chunks = len(replay_chunks)
        with ThreadPoolExecutor(max_workers=cpu_workers) as feat_pool, ThreadPoolExecutor(max_workers=1) as coord_pool:
            if replay_chunks:
                next_fut: Future | None = coord_pool.submit(_extract_chunk, replay_chunks[0], feat_pool)
                for ci in range(n_chunks):
                    tf0 = time.perf_counter()
                    segs = next_fut.result()
                    t_feat_wait += time.perf_counter() - tf0

                    if ci + 1 < n_chunks:
                        next_fut = coord_pool.submit(_extract_chunk, replay_chunks[ci + 1], feat_pool)
                    else:
                        next_fut = None

                    tg0 = time.perf_counter()
                    self._infer_chunk(segs, out_top1, out_conf, out_topk_ids, out_topk_probs, out_valid)
                    t_gpu += time.perf_counter() - tg0

                    rows_done += sum(int(r["length"]) for r in replay_chunks[ci])
                    pct = 100.0 * rows_done / max(N, 1)
                    sh_el = time.perf_counter() - t0
                    sh_eta = sh_el * (N - rows_done) / max(rows_done, 1)
                    print(
                        f"  ... {zst_path.stem}: {pct:5.1f}% ({rows_done:,}/{N:,} rows) | "
                        f"elapsed {_fmt_duration(sh_el)} | shard ETA {_fmt_duration(sh_eta)}",
                        end="\r" if ci + 1 < n_chunks else "\n",
                        flush=True,
                    )

        # Live sanity & real-human boost telemetry check on player (col 0)
        assert not np.isnan(out_conf).any(), "NaN detected in confidence scores!"
        valid_n = int(out_valid.sum())
        c_idx = {n: i for i, n in enumerate(meta["feature_names"])}
        live_mask = (
            out_valid
            & (arr[:, c_idx["env.kickoff"]] == 0)
            & (arr[:, c_idx["player.demolished"]] == 0)
        )
        has_fuel = live_mask & (arr[:, c_idx["player.boost"]] > 1.5)
        boost_acc = None
        if int(has_fuel.sum()) > 100:
            idx_hf = np.flatnonzero(has_fuel)
            idx_hf = idx_hf[idx_hf + 1 < N]
            gt_b = (arr[idx_hf, c_idx["player.boost_active"]] > 0) | (arr[idx_hf + 1, c_idx["player.boost_active"]] > 0)
            pr_b = TABLE[out_top1[idx_hf, 0], 6] > 0.5
            boost_acc = float((gt_b == pr_b).mean())

        mean_conf = float(out_conf[out_valid, 0].astype(np.float32).mean()) if valid_n else 0.0
        conf_ge_070 = float((out_conf[out_valid, 0] >= 0.70).mean()) if valid_n else 0.0
        bins_used = int(len(np.unique(out_top1[out_valid]))) if valid_n else 0

        t_save0 = time.perf_counter()
        out_zst_path.parent.mkdir(parents=True, exist_ok=True)
        buf = io.BytesIO()
        payload = {"top1": out_top1, "conf": out_conf, "valid": out_valid}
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
            "perspectives": ["player", "opponent"] if P == 2 else ["player"],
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
                "features_wait_cpu": round(t_feat_wait, 2),
                "inference_gpu": round(t_gpu, 2),
                "compress_save": round(t_save, 2),
                "rows_per_sec": round(N / max(total_s, 1e-6), 0),
            },
        }
        tmp_json = out_json_path.with_suffix(out_json_path.suffix + ".tmp")
        tmp_json.write_text(json.dumps(sidecar, indent=2), encoding="utf-8")
        tmp_json.replace(out_json_path)
        return sidecar


def main() -> None:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=Path, default=DEFAULT_CKPT)
    ap.add_argument(
        "--checkpoint-b2",
        type=str,
        default=None,
        help="Optional Backblaze path to download checkpoint from if --checkpoint is missing locally",
    )
    ap.add_argument("--local-dir", type=Path, default=None, help="Directory with local shard_*.zst + .json files")
    ap.add_argument("--b2-prefix", type=str, default=None, help="Backblaze B2 prefix, e.g. v2-15hz/champ3/")
    ap.add_argument("--out-dir", type=Path, required=True, help="Local directory for .idm.npz.zst + .idm.json outputs")
    ap.add_argument("--upload-prefix", type=str, default=None, help="Optional B2 prefix to upload outputs back to")
    ap.add_argument("--delete-local-after-upload", action="store_true")
    ap.add_argument("--perspectives", choices=("both", "player"), default="both")
    ap.add_argument("--top-k", type=int, default=5, help="Number of top action IDs/probs to save (1 or 5)")
    ap.add_argument("--batch-size", type=int, default=0, help="0 = auto (16384 on A100/20GB+, 8192 on 12GB)")
    ap.add_argument("--cpu-workers", type=int, default=8)
    ap.add_argument("--compile", action="store_true", help="Enable torch.compile (recommended on Linux A100)")
    ap.add_argument("--worker-id", type=int, default=0, help="Worker index for multi-Colab parallel runs")
    ap.add_argument("--num-workers", type=int, default=1, help="Total parallel workers sharing the same prefix")
    ap.add_argument("--max-shards", type=int, default=0, help="0 = process all matching shards")
    ap.add_argument("--start-index", type=int, default=0)
    args = ap.parse_args()

    assert (args.local_dir is not None) ^ (args.b2_prefix is not None), "Pass exactly one of --local-dir or --b2-prefix"
    assert 0 <= args.worker_id < args.num_workers

    b2: B2Client | None = None
    if args.b2_prefix is not None or (args.checkpoint_b2 and not args.checkpoint.is_file()):
        b2 = B2Client()
    if args.checkpoint_b2 and not args.checkpoint.is_file():
        assert b2 is not None
        print(f"Downloading checkpoint from B2: {args.checkpoint_b2} -> {args.checkpoint}", flush=True)
        b2.download(args.checkpoint_b2, args.checkpoint)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    labeler = ShardLabeler(
        args.checkpoint,
        device=device,
        batch_size=args.batch_size,
        top_k=args.top_k,
        perspectives=args.perspectives,
        use_compile=args.compile,
    )
    print(
        f"Loaded {labeler.ck_meta['name']} (ep {labeler.ck_meta['epoch']}, {labeler.ck_meta['parameters']:,} params) "
        f"on {device} | persp={args.perspectives} top_k={args.top_k} bs={labeler.batch_size} compile={args.compile}",
        flush=True,
    )

    if args.local_dir is not None:
        shards = sorted(p for p in args.local_dir.glob("shard_*.zst") if not p.name.endswith(".idm.npz.zst"))
        shards = [p for idx, p in enumerate(shards) if idx % args.num_workers == args.worker_id]
        shards = shards[args.start_index :]
        if args.max_shards > 0:
            shards = shards[: args.max_shards]
        assert shards, f"No shard_*.zst found in {args.local_dir}"

        t_run0 = time.perf_counter()
        recent_secs: list[float] = []
        done_cnt = 0
        todo_local = [
            p
            for p in shards
            if not ((args.out_dir / f"{p.name[:-4]}.idm.json").is_file() and (args.out_dir / f"{p.name[:-4]}.idm.npz.zst").is_file())
        ]
        skipped_local = len(shards) - len(todo_local)
        if skipped_local:
            print(f"Skipping {skipped_local} already-labeled shards; {len(todo_local)} remaining.", flush=True)

        for i, zst_p in enumerate(todo_local, 1):
            stem = zst_p.name[:-4]
            json_p = zst_p.with_suffix(".json")
            out_zst = args.out_dir / f"{stem}.idm.npz.zst"
            out_json = args.out_dir / f"{stem}.idm.json"
            t_sh0 = time.perf_counter()
            sc = labeler.label_shard(zst_p, json_p, out_zst, out_json, cpu_workers=args.cpu_workers)
            recent_secs.append(time.perf_counter() - t_sh0)
            if len(recent_secs) > 10:
                recent_secs.pop(0)
            done_cnt += 1
            tm = sc["timing_seconds"]
            tl = sc["telemetry"]
            elapsed = time.perf_counter() - t_run0
            avg_s = sum(recent_secs) / len(recent_secs)
            eta_s = avg_s * (len(todo_local) - done_cnt)
            est_tot_s = elapsed + eta_s
            pct = 100.0 * done_cnt / max(len(todo_local), 1)
            print(
                f"[{pct:5.1f}% | {done_cnt}/{len(todo_local)}] {stem}: {sc['valid_rows']:,}/{sc['rows']:,} valid | "
                f"boost={tl['boost_active_agreement']} conf={tl['mean_confidence_player']:.3f} | "
                f"{sc['output_bytes']/1e6:.1f} MB | {tm['total']:.1f}s ({tm['rows_per_sec']:,.0f} rows/s) | "
                f"elapsed {_fmt_duration(elapsed)} | ETA {_fmt_duration(eta_s)} | est total {_fmt_duration(est_tot_s)}",
                flush=True,
            )
        return

    # Backblaze B2 3-stage pipelined streaming mode:
    #   Stage 1 (bg thread): prefetch-download next shard .zst + .json
    #   Stage 2 (main + CPU pool): overlapped CPU features + GPU inference + compress
    #   Stage 3 (bg pool): upload .idm.npz.zst + .idm.json and clean up local files
    assert b2 is not None
    prefix = args.b2_prefix if args.b2_prefix.endswith("/") else args.b2_prefix + "/"
    all_files = b2.list_prefix(prefix)
    shard_zsts = sorted(f for f in all_files if f.endswith(".zst") and not f.endswith(".idm.npz.zst"))

    up_pref = None
    existing_remote: set[str] = set()
    if args.upload_prefix:
        up_pref = args.upload_prefix if args.upload_prefix.endswith("/") else args.upload_prefix + "/"
        existing_remote = set(b2.list_prefix(up_pref))

    # Filter to this worker's slice and skip already-completed shards
    todo: list[tuple[str, str]] = []
    for idx, remote_zst in enumerate(shard_zsts):
        if idx % args.num_workers != args.worker_id:
            continue
        stem = remote_zst[len(prefix) : -4]
        out_zst = args.out_dir / f"{stem}.idm.npz.zst"
        out_json = args.out_dir / f"{stem}.idm.json"
        if up_pref and f"{up_pref}{stem}.idm.json" in existing_remote:
            continue
        if not up_pref and out_json.is_file() and out_zst.is_file():
            continue
        todo.append((remote_zst, stem))

    todo = todo[args.start_index :]
    if args.max_shards > 0:
        todo = todo[: args.max_shards]

    tmp_cache = args.out_dir / f"_tmp_download_w{args.worker_id}"
    tmp_cache.mkdir(parents=True, exist_ok=True)
    print(
        f"Worker {args.worker_id}/{args.num_workers}: {len(todo):,} shards to label "
        f"(total in {prefix}: {len(shard_zsts):,}, already done: {len(existing_remote)//2:,})",
        flush=True,
    )
    if not todo:
        return

    dl_queue: queue.Queue = queue.Queue(maxsize=2)
    stop_ev = threading.Event()
    dl_err: list[BaseException] = []

    def _prefetch_loop() -> None:
        try:
            for remote_zst, stem in todo:
                if stop_ev.is_set():
                    break
                loc_zst = tmp_cache / f"{stem}.zst"
                loc_json = tmp_cache / f"{stem}.json"
                b2.download(remote_zst, loc_zst)
                b2.download(remote_zst[:-4] + ".json", loc_json)
                dl_queue.put((stem, loc_zst, loc_json))
        except BaseException as exc:
            dl_err.append(exc)
        finally:
            dl_queue.put(None)

    def _upload_one(stem: str, out_zst: Path, out_json: Path) -> None:
        assert up_pref is not None
        b2.upload_bytes(f"{up_pref}{stem}.idm.npz.zst", out_zst.read_bytes())
        b2.upload_bytes(f"{up_pref}{stem}.idm.json", out_json.read_bytes(), "application/json")
        if args.delete_local_after_upload:
            out_zst.unlink(missing_ok=True)
            out_json.unlink(missing_ok=True)

    prefetch_thread = threading.Thread(target=_prefetch_loop, daemon=True)
    prefetch_thread.start()

    t_run0 = time.perf_counter()
    upload_futs: list[Future] = []
    recent_secs: list[float] = []
    done_cnt = 0
    try:
        with ThreadPoolExecutor(max_workers=2) as up_pool:
            while True:
                t_iter0 = time.perf_counter()
                item = dl_queue.get()
                if item is None:
                    break
                stem, loc_zst, loc_json = item
                out_zst = args.out_dir / f"{stem}.idm.npz.zst"
                out_json = args.out_dir / f"{stem}.idm.json"
                try:
                    sc = labeler.label_shard(loc_zst, loc_json, out_zst, out_json, cpu_workers=args.cpu_workers)
                finally:
                    loc_zst.unlink(missing_ok=True)
                    loc_json.unlink(missing_ok=True)

                if up_pref:
                    upload_futs.append(up_pool.submit(_upload_one, stem, out_zst, out_json))
                    # Reap completed uploads & surface any upload failure immediately
                    still_running = []
                    for uf in upload_futs:
                        if uf.done():
                            uf.result()
                        else:
                            still_running.append(uf)
                    upload_futs = still_running

                done_cnt += 1
                recent_secs.append(time.perf_counter() - t_iter0)
                if len(recent_secs) > 10:
                    recent_secs.pop(0)
                tm = sc["timing_seconds"]
                tl = sc["telemetry"]
                elapsed = time.perf_counter() - t_run0
                avg_s = sum(recent_secs) / len(recent_secs)
                eta_s = avg_s * (len(todo) - done_cnt)
                est_tot_s = elapsed + eta_s
                pct = 100.0 * done_cnt / max(len(todo), 1)
                print(
                    f"[{pct:5.1f}% | {done_cnt}/{len(todo)}] {stem}: {sc['valid_rows']:,} valid | "
                    f"boost={tl['boost_active_agreement']} conf={tl['mean_confidence_player']:.3f} | "
                    f"{sc['output_bytes']/1e6:.1f} MB | {tm['total']:.1f}s (gpu={tm['inference_gpu']:.1f}s) | "
                    f"avg={avg_s:.1f}s/sh | elapsed {_fmt_duration(elapsed)} | "
                    f"ETA {_fmt_duration(eta_s)} | est total {_fmt_duration(est_tot_s)}",
                    flush=True,
                )

            for uf in upload_futs:
                uf.result()
    finally:
        stop_ev.set()
        prefetch_thread.join(timeout=10)
        if dl_err:
            raise dl_err[0]

    print(
        f"Worker {args.worker_id}/{args.num_workers} finished 100.0% ({done_cnt} shards) "
        f"in {_fmt_duration(time.perf_counter() - t_run0)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
