"""Train 1-Pass Full-Sequence SeqIDM (~5.49M params) on all 4.28M phase-aligned labels.

Trains on the EXACT same 7,568 episodes (6,000 phase-patched base + 1,568 human-style v2)
and evaluates on the EXACT same 5 holdouts as prod_b2_human_polish_6m — at ~10x faster
training speed (~25s/epoch) and ~15x-20x faster shard labeling (~8.3s/shard on RTX 3060)!
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
import json
import math
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from actions import read_table, table_fingerprint
from idm import action_equivalence_masks, collection, equivalence_loss
from production_b2.b2_features import B2_FEATURE_DIM, NOMINAL_DT, extract_b2_features
from production_b2.b2_finetune_human import _patch_legacy_b2_episode
from production_b2.b2_train import update_ema
from production_b2.seq_idm import SeqIDM

DATA_ROOT = ROOT / "runs" / "production_b2"
_, TABLE = read_table(ROOT / "actions_279.csv")
FINGERPRINT = table_fingerprint(TABLE)
MASKS_NP = action_equivalence_masks(TABLE)


class SeqDataset:
    """Compact CPU float16 sequence dataset (15k player sequences = 4.28M frames in ~1 GB RAM)."""

    def __init__(
        self,
        items: list[tuple[Path, bool]],
        *,
        use_b2_replicated: bool = True,
        clean_mix_prob: float = 0.0,
        max_workers: int = 10,
    ):
        t0 = perf_counter()
        self.clean_mix_prob = float(clean_mix_prob)

        def _load_one(item: tuple[Path, bool]):
            path, is_v2 = item
            with np.load(path) as ep:
                labels = ep["labels"]  # [T, 2]
                ground = ep["grounded_throughout"] & (TABLE[labels, 5] == 0)
                empty = ep["empty_boost_throughout"]
                flags = (ground.astype(np.int8) + 2 * empty.astype(np.int8))  # [T, 2]
                if use_b2_replicated:
                    if is_v2:
                        b2_s, b2_a, b2_h, b2_dt = ep["b2_states"], ep["b2_actors"], ep["b2_hit_team"], ep["b2_dt"]
                    else:
                        b2_s, b2_a, b2_h, b2_dt = _patch_legacy_b2_episode(ep)
                    f_main = extract_b2_features(b2_s, b2_a, b2_h, b2_dt, quantize_b2=False).astype(np.float16)
                else:
                    clean_dt = np.full(len(ep["states"]), NOMINAL_DT, dtype=np.float32)
                    f_main = extract_b2_features(
                        ep["states"], ep["actors"], ep["hit_team"], clean_dt, quantize_b2=True
                    ).astype(np.float16)

                f_clean = None
                if clean_mix_prob > 0.0 and use_b2_replicated:
                    clean_dt = np.full(len(ep["states"]), NOMINAL_DT, dtype=np.float32)
                    f_clean = extract_b2_features(
                        ep["states"], ep["actors"], ep["hit_team"], clean_dt, quantize_b2=True
                    ).astype(np.float16)
            return f_main, f_clean, labels.astype(np.int16), flags

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            loaded = list(pool.map(_load_one, items))

        # Split each episode into 2 independent player sequences: [T, 106], [T], [T]
        self.feats: list[np.ndarray] = []
        self.feats_clean: list[np.ndarray] | None = [] if (clean_mix_prob > 0.0 and use_b2_replicated) else None
        self.labels: list[np.ndarray] = []
        self.flags: list[np.ndarray] = []
        self.lengths: list[int] = []

        for f_main, f_clean, y, fl in loaded:
            T = f_main.shape[0]
            if T < 2:
                continue
            for p in (0, 1):
                self.feats.append(np.ascontiguousarray(f_main[:, p, :]))
                if self.feats_clean is not None and f_clean is not None:
                    self.feats_clean.append(np.ascontiguousarray(f_clean[:, p, :]))
                self.labels.append(np.ascontiguousarray(y[:, p]))
                self.flags.append(np.ascontiguousarray(fl[:, p]))
                self.lengths.append(T)

        self.lengths_np = np.asarray(self.lengths, dtype=np.int32)
        self.n_seqs = len(self.feats)
        self.n_labels = int(self.lengths_np.sum())
        self.load_seconds = perf_counter() - t0

    def iter_batches(
        self,
        max_tokens: int,
        device: torch.device,
        *,
        shuffle: bool = False,
        rng: np.random.Generator | None = None,
        training: bool = False,
    ):
        """Yield length-bucketed batches of (x [B, L, D] bf16, pad [B, L] bool, y [B, L], fl [B, L])."""
        if shuffle:
            assert rng is not None
            # Sort by length + jitter so sequences in each batch have nearly identical lengths (<3% pad)
            keys = self.lengths_np.astype(np.float32) + rng.uniform(-24.0, 24.0, size=self.n_seqs)
            order = np.argsort(keys)
        else:
            order = np.argsort(self.lengths_np)

        # Pack into batches where B * max_L <= max_tokens
        batches: list[list[int]] = []
        cur: list[int] = []
        cur_max = 0
        for idx in order.tolist():
            L = int(self.lengths_np[idx])
            new_max = max(cur_max, L)
            if cur and (len(cur) + 1) * new_max > max_tokens:
                batches.append(cur)
                cur = [idx]
                cur_max = L
            else:
                cur.append(idx)
                cur_max = new_max
        if cur:
            batches.append(cur)

        if shuffle and rng is not None:
            rng.shuffle(batches)

        for b_idx in batches:
            B = len(b_idx)
            max_L = max(int(self.lengths_np[i]) for i in b_idx)
            x_np = np.zeros((B, max_L, B2_FEATURE_DIM), dtype=np.float16)
            pad_np = np.ones((B, max_L), dtype=bool)
            y_np = np.zeros((B, max_L), dtype=np.int16)
            fl_np = np.zeros((B, max_L), dtype=np.int8)

            for bi, seq_i in enumerate(b_idx):
                L = int(self.lengths_np[seq_i])
                use_c = (
                    training
                    and self.feats_clean is not None
                    and self.clean_mix_prob > 0.0
                    and rng is not None
                    and rng.random() < self.clean_mix_prob
                )
                src = self.feats_clean[seq_i] if use_c else self.feats[seq_i]
                x_np[bi, :L] = src
                pad_np[bi, :L] = False
                y_np[bi, :L] = self.labels[seq_i]
                fl_np[bi, :L] = self.flags[seq_i]

            x_t = torch.from_numpy(x_np).to(device=device, dtype=torch.bfloat16, non_blocking=True)
            pad_t = torch.from_numpy(pad_np).to(device=device, non_blocking=True)
            y_t = torch.from_numpy(y_np).to(device=device, dtype=torch.long, non_blocking=True)
            fl_t = torch.from_numpy(fl_np).to(device=device, dtype=torch.long, non_blocking=True)
            yield x_t, pad_t, y_t, fl_t


@torch.inference_mode()
def evaluate_seq_ds(model: nn.Module, ds: SeqDataset, masks_gpu: torch.Tensor, device: torch.device) -> dict:
    model.eval()
    ce_sum = 0.0
    eq_sum = 0.0
    ex1 = cp1 = g_n = g_cp1 = o_n = o_cp1 = total = 0
    for x, pad, y, fl in ds.iter_batches(max_tokens=16384, device=device, shuffle=False):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(x, pad)
        valid = ~pad
        z = logits[valid].float()
        yv = y[valid]
        flv = fl[valid]
        n = int(yv.numel())
        total += n

        ce_sum += nn.functional.cross_entropy(z, yv, reduction="sum").item()
        compat_row = masks_gpu[flv, yv]
        eq_losses = z.logsumexp(dim=1) - z.masked_fill(~compat_row, -torch.inf).logsumexp(dim=1)
        eq_sum += eq_losses.sum().item()

        pred = z.argmax(dim=-1)
        e1 = pred == yv
        c1 = masks_gpu[flv, yv, pred]
        ex1 += int(e1.sum())
        cp1 += int(c1.sum())
        is_g = (flv & 1) != 0
        g_n += int(is_g.sum())
        g_cp1 += int(c1[is_g].sum())
        o_n += int((~is_g).sum())
        o_cp1 += int(c1[~is_g].sum())

    return {
        "samples": total,
        "ce_loss": ce_sum / total,
        "eq_loss": eq_sum / total,
        "exact_top1": ex1 / total,
        "compat_top1": cp1 / total,
        "ground_compat_top1": g_cp1 / g_n if g_n else None,
        "other_compat_top1": o_cp1 / o_n if o_n else None,
    }


def main() -> None:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--name", default="prod_b2_seq_6m")
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--band-radius", type=int, default=16)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--epochs", type=int, default=36)
    ap.add_argument("--max-tokens", type=int, default=6144, help="Valid+padded tokens per optimizer step (~700 steps/ep)")
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--clean-mix", type=float, default=0.05)
    ap.add_argument("--ema-decay", type=float, default=0.998)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = DATA_ROOT / "models" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)

    # Exact same training & holdout splits as prod_b2_human_polish_6m
    train_items: list[tuple[Path, bool]] = []
    for d in sorted(DATA_ROOT.glob("train_*")):
        if d.is_dir() and (d / "collection.json").is_file():
            meta, paths = collection(d)
            assert meta["table_sha256"] == FINGERPRINT
            train_items.extend((p, False) for p in paths)

    hs_val_items: list[tuple[Path, bool]] = []
    for d in sorted((DATA_ROOT / "human_style").glob("hs_*")):
        if d.is_dir() and (d / "collection.json").is_file():
            meta, paths = collection(d)
            assert meta["table_sha256"] == FINGERPRINT
            if d.name in ("hs_e45_4", "hs_e65_4"):
                hs_val_items.extend((p, True) for p in paths[-16:])
                train_items.extend((p, True) for p in paths[:-16])
            else:
                train_items.extend((p, True) for p in paths)

    print(f"Loading {len(train_items):,} episodes into SeqDataset...", flush=True)
    train_ds = SeqDataset(train_items, use_b2_replicated=True, clean_mix_prob=args.clean_mix)
    val_sets = {
        "val_human_style": SeqDataset(hs_val_items, use_b2_replicated=True),
    }
    for vname in ("val_native", "val_contact35", "val_contact55"):
        _, vp = collection(DATA_ROOT / vname)
        val_sets[vname] = SeqDataset([(p, False) for p in vp], use_b2_replicated=True)
    _, vp35 = collection(DATA_ROOT / "val_contact35")
    val_sets["val_contact35_clean"] = SeqDataset([(p, False) for p in vp35], use_b2_replicated=False)

    print(
        f"Loaded {train_ds.n_seqs:,} seqs ({train_ds.n_labels:,} labels) in {train_ds.load_seconds:.1f}s | "
        + " ".join(f"{k}={v.n_labels:,}" for k, v in val_sets.items()),
        flush=True,
    )

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    model = SeqIDM(
        in_dim=B2_FEATURE_DIM,
        width=args.width,
        layers=args.layers,
        heads=args.heads,
        band_radius=args.band_radius,
        dropout=args.dropout,
    ).to(device)
    ema_model = copy.deepcopy(model).eval()
    n_params = sum(p.numel() for p in model.parameters())
    masks_gpu = torch.from_numpy(MASKS_NP).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    est_steps_per_ep = max(1, math.ceil(train_ds.n_labels / (args.max_tokens * 0.92)))
    total_steps = args.epochs * est_steps_per_ep
    warmup_steps = max(1, int(2.0 * est_steps_per_ep))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    rng = np.random.default_rng(args.seed)

    meta_ck = {
        "name": args.name,
        "format": "production_b2_seq_v1",
        "arch": "seq_idm",
        "in_dim": B2_FEATURE_DIM,
        "width": args.width,
        "layers": args.layers,
        "heads": args.heads,
        "band_radius": args.band_radius,
        "dropout": args.dropout,
        "loss_kind": "equivalence",
        "clean_mix": args.clean_mix,
        "seed": args.seed,
        "parameters": n_params,
        "train_labels": train_ds.n_labels,
        "table_sha256": FINGERPRINT,
        "ticks_per_decision": 8,
    }

    history = []
    best_loss = float("inf")
    best_compat = -1.0
    best_ema_compat = -1.0
    start_epoch = 1
    resume_path = out_dir / "resume_state.pt"
    if resume_path.is_file():
        st = torch.load(resume_path, map_location="cpu", weights_only=False)
        if st.get("epochs") == args.epochs and st.get("parameters") == n_params:
            model.load_state_dict(st["model"])
            ema_model.load_state_dict(st["ema_model"])
            optimizer.load_state_dict(st["optimizer"])
            scheduler.load_state_dict(st["scheduler"])
            history = st["history"]
            best_loss = st["best_loss"]
            best_compat = st["best_compat"]
            best_ema_compat = st["best_ema_compat"]
            start_epoch = st["epoch"] + 1
            print(f"[{args.name}] Resuming from epoch {start_epoch}/{args.epochs}", flush=True)

    print(
        f"\n=== [{args.name}] 1-PASS SeqIDM | params={n_params:,} | band=±{args.band_radius} | "
        f"train={train_ds.n_labels:,} | ep={args.epochs} max_tok={args.max_tokens} lr={args.lr} ===",
        flush=True,
    )

    t0 = perf_counter()
    for epoch in range(start_epoch, args.epochs + 1):
        ep_t0 = perf_counter()
        model.train()
        tr_loss_sum = 0.0
        n_batches = 0

        for x, pad, y, fl in train_ds.iter_batches(args.max_tokens, device, shuffle=True, rng=rng, training=True):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(x, pad)
            valid = ~pad
            z = logits[valid].float()
            yv = y[valid]
            flv = fl[valid]
            loss = equivalence_loss(z, yv, masks_gpu[flv, yv], None)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            update_ema(ema_model, model, args.ema_decay)

            tr_loss_sum += float(loss.item())
            n_batches += 1

        tr_loss = tr_loss_sum / max(1, n_batches)
        val_raw = {k: evaluate_seq_ds(model, ds, masks_gpu, device) for k, ds in val_sets.items()}
        val_ema = {k: evaluate_seq_ds(ema_model, ds, masks_gpu, device) for k, ds in val_sets.items()}
        ep_sec = perf_counter() - ep_t0
        cur_lr = float(optimizer.param_groups[0]["lr"])

        rec = {
            "epoch": epoch,
            "seconds": round(ep_sec, 1),
            "steps": n_batches,
            "lr": cur_lr,
            "train_loss": tr_loss,
            "val_raw": val_raw,
            "val_ema": val_ema,
        }
        history.append(rec)

        sel_raw = 0.5 * (val_raw["val_human_style"]["compat_top1"] + val_raw["val_contact35"]["compat_top1"])
        sel_ema = 0.5 * (val_ema["val_human_style"]["compat_top1"] + val_ema["val_contact35"]["compat_top1"])
        loss_ema = 0.5 * (val_ema["val_human_style"]["eq_loss"] + val_ema["val_contact35"]["eq_loss"])

        marks = []
        if loss_ema < best_loss:
            best_loss = loss_ema
            torch.save({**meta_ck, "epoch": epoch, "ema": True, "model": ema_model.state_dict()}, out_dir / "best_loss.pt")
            marks.append("best_loss")
        if sel_raw > best_compat:
            best_compat = sel_raw
            torch.save({**meta_ck, "epoch": epoch, "ema": False, "model": model.state_dict()}, out_dir / "best_compat.pt")
            marks.append("best_raw")
        if sel_ema > best_ema_compat:
            best_ema_compat = sel_ema
            torch.save(
                {**meta_ck, "epoch": epoch, "ema": True, "model": ema_model.state_dict()},
                out_dir / "best_ema_compat.pt",
            )
            marks.append("best_ema")

        # Single-file overwrite per epoch
        torch.save({**meta_ck, "epoch": epoch, "ema": True, "model": ema_model.state_dict()}, out_dir / "latest.pt")
        torch.save(
            {
                "epoch": epoch,
                "epochs": args.epochs,
                "parameters": n_params,
                "model": model.state_dict(),
                "ema_model": ema_model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "history": history,
                "best_loss": best_loss,
                "best_compat": best_compat,
                "best_ema_compat": best_ema_compat,
            },
            resume_path,
        )

        hs_e = val_ema["val_human_style"]
        c35_e = val_ema["val_contact35"]
        nat_e = val_ema["val_native"]
        cln_e = val_ema["val_contact35_clean"]
        print(
            f"ep {epoch:2d}/{args.epochs} ({ep_sec:4.1f}s, {n_batches}st) lr={cur_lr:.2e} tr={tr_loss:.4f} | "
            f"hs_ema={hs_e['compat_top1']*100:5.2f}% (ex={hs_e['exact_top1']*100:5.2f}%) | "
            f"c35_ema={c35_e['compat_top1']*100:5.2f}% | nat_ema={nat_e['compat_top1']*100:5.2f}% | "
            f"clean={cln_e['compat_top1']*100:5.2f}% {' '.join(marks)}",
            flush=True,
        )

        report = {**meta_ck, "total_seconds": round(perf_counter() - t0, 1), "history": history}
        (out_dir / "train_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\nFinished {args.epochs} epochs in {(perf_counter()-t0)/60.0:.1f} min -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
