"""Train the Final Production Backblaze v2-15hz IDM (~5.4M-param Conv+Transformer).

Features:
  - GPU-resident float16 feature table (~640 MB VRAM for 3M labels x 106 dims)
    with zero CPU DataLoader overhead!
  - Trains on exact Backblaze-replicated states (async ~12 Hz car RBState,
    ~30 Hz env.dt jitter, b2_carball_f16 quantization, row-exact B2 actor flags)
    with optional clean-f16 mix (default 90% B2-replicated / 10% clean-b2-f16).
  - Two-Rule Equivalence Loss (ground air-axes + empty-tank boost)
  - Exponential Moving Average (EMA) weights (decay=0.999)
  - Cosine LR schedule with linear warmup, bf16 Tensor Cores, per-epoch auto-resume.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from actions import N_CLASSES, read_table, table_fingerprint
from diagnostics.gpu_models import IDMTransformer
from idm import action_equivalence_masks, collection, equivalence_loss
from production_b2.b2_features import B2_FEATURE_DIM, NOMINAL_DT, extract_b2_features

ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = ROOT / "runs" / "production_b2"
_, TABLE = read_table(ROOT / "actions_279.csv")
FINGERPRINT = table_fingerprint(TABLE)
MASKS_NP = action_equivalence_masks(TABLE)


class B2WindowStore:
    """Compact GPU-resident float16 feature store supporting 3M+ labels in <1 GB VRAM."""

    def __init__(
        self,
        paths: list[Path],
        before: int,
        after: int,
        device: torch.device,
        *,
        use_b2_replicated: bool = True,
        clean_mix_prob: float = 0.0,
        max_workers: int = 10,
    ):
        t0 = perf_counter()
        self.before = before
        self.after = after
        self.window = before + after + 1
        self.dim = B2_FEATURE_DIM
        self.clean_mix_prob = float(clean_mix_prob)

        def _load_one(path: Path):
            with np.load(path) as ep:
                labels = ep["labels"]
                ground = ep["grounded_throughout"] & (TABLE[labels, 5] == 0)
                empty = ep["empty_boost_throughout"]
                flags = ground.astype(np.int8) + 2 * empty.astype(np.int8)
                if use_b2_replicated:
                    f_main = extract_b2_features(
                        ep["b2_states"], ep["b2_actors"], ep["b2_hit_team"], ep["b2_dt"], quantize_b2=False
                    ).astype(np.float16)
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
            loaded = list(pool.map(_load_one, paths))

        total_rows = sum(f.shape[0] * 2 for f, _, _, _ in loaded)
        feats_flat = np.zeros((total_rows + 1, self.dim), dtype=np.float16)
        feats_clean_flat = np.zeros((total_rows + 1, self.dim), dtype=np.float16) if (clean_mix_prob > 0.0 and use_b2_replicated) else None
        win_idx = np.zeros((total_rows, self.window), dtype=np.int32)
        pad_mask = np.zeros((total_rows, self.window), dtype=bool)
        y_flat = np.empty(total_rows, dtype=np.int16)
        flags_flat = np.empty(total_rows, dtype=np.int8)

        offsets = np.arange(-before, after + 1, dtype=np.int32)
        cursor = 0
        for f_main, f_clean, labels, flags in loaded:
            T = f_main.shape[0]
            base_row = cursor + 1
            n = 2 * T
            feats_flat[base_row : base_row + n] = f_main.reshape(n, self.dim)
            if feats_clean_flat is not None:
                feats_clean_flat[base_row : base_row + n] = f_clean.reshape(n, self.dim)
            y_flat[cursor : cursor + n] = labels.reshape(n)
            flags_flat[cursor : cursor + n] = flags.reshape(n)

            steps = np.arange(T, dtype=np.int32)[:, None] + offsets[None, :]
            oob = (steps < 0) | (steps >= T)
            clipped = np.clip(steps, 0, T - 1)
            for p in (0, 1):
                rids = np.where(oob, 0, base_row + 2 * clipped + p)
                win_idx[cursor + p : cursor + n : 2] = rids
                pad_mask[cursor + p : cursor + n : 2] = oob
            cursor += n

        self.n = total_rows
        self.feats = torch.from_numpy(feats_flat).to(device=device, non_blocking=True)
        self.feats_clean = (
            torch.from_numpy(feats_clean_flat).to(device=device, non_blocking=True)
            if feats_clean_flat is not None
            else None
        )
        self.win_idx = torch.from_numpy(win_idx).to(device=device, non_blocking=True)
        self.pad_mask = torch.from_numpy(pad_mask).to(device=device, non_blocking=True)
        self.y = torch.from_numpy(y_flat).to(device=device, non_blocking=True)
        self.flags = torch.from_numpy(flags_flat).to(device=device, non_blocking=True)
        self.load_seconds = perf_counter() - t0

    def get_batch(self, idx: torch.Tensor, training: bool = False, gen: torch.Generator | None = None):
        w = self.win_idx[idx]
        x = self.feats[w]
        if training and self.feats_clean is not None and self.clean_mix_prob > 0.0:
            use_c = torch.rand(len(idx), generator=gen, device=x.device) < self.clean_mix_prob
            if use_c.any():
                x = torch.where(use_c[:, None, None], self.feats_clean[w], x)
        return x.to(torch.bfloat16), self.pad_mask[idx], self.y[idx].long(), self.flags[idx].long()


@torch.inference_mode()
def evaluate_store(model: nn.Module, ds: B2WindowStore, masks_gpu: torch.Tensor, batch_size: int = 2048) -> dict:
    model.eval()
    n = ds.n
    ce_sum = 0.0
    eq_sum = 0.0
    ex1 = cp1 = g_n = g_cp1 = o_n = o_cp1 = 0
    for start in range(0, n, batch_size):
        idx = torch.arange(start, min(start + batch_size, n), device=ds.y.device)
        x, pad, y, fl = ds.get_batch(idx)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
            logits = model(x, pad)
        z = logits.float()
        ce_sum += nn.functional.cross_entropy(z, y, reduction="sum").item()
        compat_row = masks_gpu[fl, y]
        eq_losses = z.logsumexp(dim=1) - z.masked_fill(~compat_row, -torch.inf).logsumexp(dim=1)
        eq_sum += eq_losses.sum().item()

        pred = z.argmax(dim=-1)
        e1 = pred == y
        c1 = masks_gpu[fl, y, pred]
        ex1 += int(e1.sum())
        cp1 += int(c1.sum())
        is_g = (fl & 1) != 0
        g_n += int(is_g.sum())
        g_cp1 += int(c1[is_g].sum())
        o_n += int((~is_g).sum())
        o_cp1 += int(c1[~is_g].sum())

    return {
        "samples": n,
        "ce_loss": ce_sum / n,
        "eq_loss": eq_sum / n,
        "exact_top1": ex1 / n,
        "compat_top1": cp1 / n,
        "ground_compat_top1": g_cp1 / g_n if g_n else None,
        "other_compat_top1": o_cp1 / o_n if o_n else None,
    }


@torch.no_grad()
def update_ema(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    for ep, p in zip(ema_model.parameters(), model.parameters(), strict=True):
        ep.lerp_(p, 1.0 - decay)
    for eb, b in zip(ema_model.buffers(), model.buffers(), strict=True):
        eb.copy_(b)


def main():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--name", default="prod_b2_transformer_6m")
    parser.add_argument("--loss", choices=("equivalence", "ce"), default="equivalence")
    parser.add_argument("--before", type=int, default=10)
    parser.add_argument("--after", type=int, default=10)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--layers", type=int, default=6)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--clean-mix", type=float, default=0.10)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = args.data_root / "models" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)

    # Gather all train_* shard episodes
    train_paths = []
    for d in sorted(args.data_root.glob("train_*")):
        if d.is_dir() and (d / "collection.json").is_file():
            meta, paths = collection(d)
            assert meta["table_sha256"] == FINGERPRINT
            train_paths.extend(paths)
    assert train_paths, f"No train_* collections found under {args.data_root}"

    val_sets = {}
    for vname in ("val_native", "val_contact35", "val_contact55"):
        _, vp = collection(args.data_root / vname)
        val_sets[vname] = B2WindowStore(vp, args.before, args.after, device, use_b2_replicated=True)
    # Also track clean 15 Hz b2_f16 validation on val_contact35
    _, vp35 = collection(args.data_root / "val_contact35")
    val_sets["val_contact35_clean"] = B2WindowStore(vp35, args.before, args.after, device, use_b2_replicated=False)

    print(f"Loading {len(train_paths):,} training episodes into GPU float16 store...", flush=True)
    train_ds = B2WindowStore(
        train_paths,
        args.before,
        args.after,
        device,
        use_b2_replicated=True,
        clean_mix_prob=args.clean_mix,
    )
    vram_gb = torch.cuda.memory_allocated() / 1e9 if device.type == "cuda" else 0.0
    print(
        f"Loaded {train_ds.n:,} training labels in {train_ds.load_seconds:.1f}s | "
        f"GPU VRAM allocated: {vram_gb:.2f} GB | "
        + " ".join(f"{k}={v.n:,}" for k, v in val_sets.items()),
        flush=True,
    )

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    model = IDMTransformer(
        in_dim=B2_FEATURE_DIM,
        before=args.before,
        after=args.after,
        width=args.width,
        layers=args.layers,
        heads=args.heads,
        dropout=args.dropout,
    ).to(device)
    ema_model = copy.deepcopy(model).eval()
    n_params = sum(p.numel() for p in model.parameters())
    masks_gpu = torch.from_numpy(MASKS_NP).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = math.ceil(train_ds.n / args.batch_size)
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = max(1, int(1.5 * steps_per_epoch))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    gen = torch.Generator(device=device).manual_seed(args.seed)

    meta_ck = {
        "name": args.name,
        "format": "production_b2_v1",
        "arch": "transformer",
        "in_dim": B2_FEATURE_DIM,
        "before": args.before,
        "after": args.after,
        "width": args.width,
        "layers": args.layers,
        "heads": args.heads,
        "dropout": args.dropout,
        "loss_kind": args.loss,
        "clean_mix": args.clean_mix,
        "seed": args.seed,
        "parameters": n_params,
        "train_labels": train_ds.n,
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
            gen.set_state(st["gen_state"].cpu())
            history = st["history"]
            best_loss = st["best_loss"]
            best_compat = st["best_compat"]
            best_ema_compat = st["best_ema_compat"]
            start_epoch = st["epoch"] + 1
            print(f"[{args.name}] Resuming from epoch {start_epoch}/{args.epochs}", flush=True)

    print(
        f"\n=== [{args.name}] params={n_params:,} | D={B2_FEATURE_DIM} ctx=±{args.before} | "
        f"loss={args.loss} clean_mix={args.clean_mix} | train={train_ds.n:,} ep={args.epochs} bs={args.batch_size} ===",
        flush=True,
    )

    t0 = perf_counter()
    for epoch in range(start_epoch, args.epochs + 1):
        ep_t0 = perf_counter()
        model.train()
        perm = torch.randperm(train_ds.n, generator=gen, device=device)
        tr_loss_sum = 0.0
        n_batches = 0

        for start in range(0, train_ds.n, args.batch_size):
            idx = perm[start : start + args.batch_size]
            x, pad, y, fl = train_ds.get_batch(idx, training=True, gen=gen)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(x, pad)
            z = logits.float()
            if args.loss == "equivalence":
                loss = equivalence_loss(z, y, masks_gpu[fl, y], None)
            else:
                loss = nn.functional.cross_entropy(z, y)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            update_ema(ema_model, model, args.ema_decay)
            tr_loss_sum += loss.item()
            n_batches += 1

        val_raw = {k: evaluate_store(model, vds, masks_gpu) for k, vds in val_sets.items()}
        val_ema = {k: evaluate_store(ema_model, vds, masks_gpu) for k, vds in val_sets.items()}
        ep_sec = perf_counter() - ep_t0

        v35 = val_raw["val_contact35"]
        v35_ema = val_ema["val_contact35"]
        vnat = val_ema["val_native"]
        vclean = val_ema["val_contact35_clean"]
        mon_loss = v35["eq_loss"] if args.loss == "equivalence" else v35["ce_loss"]

        tags = []
        if mon_loss < best_loss:
            best_loss = mon_loss
            tags.append("best_loss")
            torch.save({"model": {k: v.cpu() for k, v in model.state_dict().items()}, "epoch": epoch, **meta_ck}, out_dir / "best_loss.pt")
        if v35["compat_top1"] > best_compat:
            best_compat = v35["compat_top1"]
            tags.append("best_compat")
            torch.save({"model": {k: v.cpu() for k, v in model.state_dict().items()}, "epoch": epoch, **meta_ck}, out_dir / "best_compat.pt")
        if v35_ema["compat_top1"] > best_ema_compat:
            best_ema_compat = v35_ema["compat_top1"]
            tags.append("best_ema")
            torch.save({"model": {k: v.cpu() for k, v in ema_model.state_dict().items()}, "epoch": epoch, "is_ema": True, **meta_ck}, out_dir / "best_ema_compat.pt")

        row = {
            "epoch": epoch,
            "seconds": round(ep_sec, 1),
            "lr": float(scheduler.get_last_lr()[0]),
            "train_loss": tr_loss_sum / max(1, n_batches),
            "val_raw": val_raw,
            "val_ema": val_ema,
        }
        history.append(row)
        tag_s = f" *[{','.join(tags)}]" if tags else ""
        print(
            f"[{args.name}] ep {epoch:02d}/{args.epochs} | {ep_sec:5.1f}s | tr={row['train_loss']:.4f} | "
            f"b2_c35 raw={v35['compat_top1']:.2%} ema={v35_ema['compat_top1']:.2%} "
            f"(g={v35_ema['ground_compat_top1']:.2%} air={v35_ema['other_compat_top1']:.2%}) | "
            f"b2_nat={vnat['compat_top1']:.2%} | clean_c35={vclean['compat_top1']:.2%}{tag_s}",
            flush=True,
        )

        # Atomically overwrite latest.pt after every finished epoch (no per-epoch file buildup)
        latest_tmp = out_dir / "latest.tmp"
        torch.save(
            {
                "model": {k: v.cpu() for k, v in ema_model.state_dict().items()},
                "raw_model": {k: v.cpu() for k, v in model.state_dict().items()},
                "epoch": epoch,
                "is_ema": True,
                "val_raw": val_raw,
                "val_ema": val_ema,
                **meta_ck,
            },
            latest_tmp,
        )
        latest_tmp.replace(out_dir / "latest.pt")

        # Save per-epoch resume state safely
        tmp = out_dir / "resume_state.tmp"
        torch.save(
            {
                "model": {k: v.cpu() for k, v in model.state_dict().items()},
                "ema_model": {k: v.cpu() for k, v in ema_model.state_dict().items()},
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "gen_state": gen.get_state().cpu(),
                "epoch": epoch,
                "epochs": args.epochs,
                "parameters": n_params,
                "history": history,
                "best_loss": best_loss,
                "best_compat": best_compat,
                "best_ema_compat": best_ema_compat,
            },
            tmp,
        )
        tmp.replace(resume_path)
        (out_dir / "train_report.json").write_text(
            json.dumps({**meta_ck, "total_seconds": round(perf_counter() - t0, 1), "history": history}, indent=2) + "\n"
        )

    torch.save({"model": {k: v.cpu() for k, v in ema_model.state_dict().items()}, "epoch": args.epochs, "is_ema": True, **meta_ck}, out_dir / "last_ema.pt")
    print(f"\nFinished training {args.name} in {(perf_counter() - t0)/60:.1f} min | best_ema_compat={best_ema_compat:.2%}", flush=True)


if __name__ == "__main__":
    main()
