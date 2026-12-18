"""Read-only local audit of saved K=5 labels against the full SeqIDM posterior.

python -m diagnostics.bc_target_probe SOURCE.zst LABELS.idm.npz.zst CHECKPOINT.pt
Reads neighboring .json files. Requires zstandard. No network access.
"""
import argparse
from collections import defaultdict
import io
import json
from pathlib import Path

import numpy as np
import torch
import zstandard as zstd

from actions import CONTROL_FIELDS
from production_b2.label_shards import ShardLabeler, TABLE, TABLE_FINGERPRINT
from production_b2.seq_idm import SeqIDM


def decompress(path):
    with path.open("rb") as f, zstd.ZstdDecompressor().stream_reader(f) as reader:
        return reader.read()


def compare(full, ids, probs):
    """TV distances between each categorical control marginal, including zero."""
    mass = probs.sum(-1)
    if not torch.isfinite(probs).all() or (probs < 0).any() or (mass <= 0).any() or (mass > 1.015).any():
        raise ValueError("Invalid top-k probabilities")
    sparse = torch.zeros_like(full).scatter_(1, ids, probs / mass[:, None])
    delta = full - sparse
    out = {"mass": mass, "bin_tv": delta.abs().sum(1) / 2}
    for i, name in enumerate(CONTROL_FIELDS):
        _, group = np.unique(TABLE[:, i], return_inverse=True)
        idx = torch.as_tensor(group, device=full.device).expand_as(delta)
        marg = full.new_zeros((len(full), int(group.max()) + 1))
        out[name + "_tv"] = marg.scatter_add_(1, idx, delta).abs().sum(1) / 2
    return out


@torch.inference_mode()
def run(source, labels, checkpoint, replays):
    meta = json.loads(source.with_suffix(".json").read_text())
    info = json.loads(labels.with_suffix("").with_suffix(".json").read_text())
    ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    n, d = meta["shape"]
    k_saved = int(info.get("top_k", 0))
    if (d != 70 or meta["dtype"] != "float16" or meta["fps"] != 15 or
            meta["feature_names"][69] != "env.dt" or info["source_shard"] != source.name or
            info["rows"] != n or info["perspectives"] != ["player", "opponent"] or not (5 <= k_saved <= 279)):
        raise ValueError("Unexpected source or sidecar schema")
    if (ck["arch"] != "seq_idm" or ck["table_sha256"] != TABLE_FINGERPRINT or
            any(ck[k] != info["checkpoint"][k] for k in ("arch", "epoch", "table_sha256", "name"))):
        raise ValueError("Checkpoint mismatch")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SeqIDM(**{k: ck[k] for k in ("in_dim", "width", "layers", "heads", "band_radius")})
    model.load_state_dict(ck["model"])
    model.to(device).eval()
    raw = np.frombuffer(decompress(source), np.float16).reshape(n, d)
    with np.load(io.BytesIO(decompress(labels)), allow_pickle=False) as data:
        valid, ids, pr = data["valid"], data["topk_ids"], data["topk_probs"]
        if (valid.shape != (n,) or ids.shape != (n, 2, k_saved) or pr.shape != ids.shape or
                not np.array_equal(data["top1"], ids[..., 0]) or not np.array_equal(data["conf"], pr[..., 0])):
            raise ValueError("Unexpected payload")
    kickoff = meta["feature_names"].index("env.kickoff")
    stats = defaultdict(list)
    rng = np.random.default_rng(42)
    indices = rng.permutation(len(meta["replays"]))[:replays]
    for i in indices:
        rep = meta["replays"][i]
        start, length, team = rep["start"], rep["length"], rep["self_team"]
        block = raw[start:start + length]
        if team not in ("blue", "orange") or len(block) != length or not np.isfinite(block).all():
            raise ValueError(f"Bad replay {i}")
        expected = np.zeros(length, bool)
        for s, f, swap in ShardLabeler._extract_replay_segments(block, start, team):
            t = len(f)
            expected[s-start:s-start+t] = True
            rows = raw[s:s+t+1]
            for col in (0, 1):
                x = torch.tensor(f[:, col ^ int(swap)], device=device, dtype=torch.float32)
                full_ov = 4 + int(ck["layers"]) * int(ck["band_radius"])
                full = model.predict_sequence(x, overlap=full_ov).float().softmax(-1)
                if not torch.isfinite(full).all():
                    raise ValueError("Non-finite reference posterior")
                ov32 = model.predict_sequence(x, overlap=32).float()
                masked = x.clone()
                masked[:, 99] = 0
                no_touch = model.predict_sequence(masked, overlap=full_ov).float()
                values, indices_k = full.topk(16)
                saved_ids = torch.tensor(ids[s:s+t, col].astype(np.int64), device=device)
                saved_pr = torch.tensor(pr[s:s+t, col], device=device, dtype=torch.float32)
                best = indices_k[:, 0]
                metrics = {
                    "saved_argmax_change": best != saved_ids[:, 0],
                    "context_argmax_change": best != ov32.argmax(-1),
                    "context_tv": (full - ov32.softmax(-1)).abs().sum(1) / 2,
                    "no_touch_argmax_change": best != no_touch.argmax(-1),
                }
                for k in (1, 5, 16, "saved"):
                    a, p = ((saved_ids, saved_pr) if k == "saved" else (indices_k[:, :k], values[:, :k]))
                    metrics.update({f"{k}_{key}": val for key, val in compare(full, a, p).items()})
                mat = torch.stack([v.float() for v in metrics.values()], -1).cpu().numpy()
                dt = rows[1:, 69]
                ok = (rows[:, kickoff] == 0) & (rows[:, 34 + col * 26] == 0)
                live = ok[:-1] & ok[1:] & (dt > .03) & (dt < .12)
                frozen = x[:, 100].cpu().numpy() == 0
                low = pr[s:s+t, col, 0].astype(np.float32) < .3
                onset = f[:, col ^ int(swap), 96:99].any(1)
                for key, mask in {"live": live, "frozen": live & frozen, "updated": live & ~frozen,
                                  "low": live & low, "actor_rise": live & onset,
                                  "touch_change": live & (x[:, 99].cpu().numpy() > 0),
                                  f"{team}_col{col}": live}.items():
                    if mask.any():
                        stats[key].append(mat[mask])
        np.testing.assert_array_equal(valid[start:start+length], expected)
    if not stats:
        raise ValueError("No live rows")
    return {key: dict(n=len(arr), **dict(zip(metrics, arr.mean(0, dtype=np.float64).tolist(), strict=True)))
            for key, parts in stats.items() for arr in [np.concatenate(parts)]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("source", "labels", "checkpoint"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--replays", type=int, default=20)
    print(json.dumps(run(**vars(parser.parse_args())), indent=2))
