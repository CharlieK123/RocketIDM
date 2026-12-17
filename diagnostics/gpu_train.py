"""Fast CUDA + torch.compile training & feature-ablation harness for RTX 3060.

Keeps interval features and window index maps resident in GPU VRAM (~350 MB for
650k labels x 107 dims) to eliminate CPU DataLoader overhead.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from actions import N_CLASSES, read_table, table_fingerprint
from diagnostics.gpu_features import PRESETS, extract_features, feature_dim, round_states_for_bc_test
from diagnostics.gpu_models import build_model
from idm import action_equivalence_masks, collection, equivalence_loss

ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = ROOT / "runs" / "gpu_3060"
_, TABLE = read_table(ROOT / "actions_279.csv")
FINGERPRINT = table_fingerprint(TABLE)
MASKS_NP = action_equivalence_masks(TABLE)


class GPUWindowDataset:
    """Contiguous GPU-resident interval feature store + window index table."""

    def __init__(
        self,
        paths: list[Path],
        preset: str,
        before: int,
        after: int,
        device: torch.device,
        max_workers: int = 8,
        f16_aug: float = 0.0,
    ):
        t0 = perf_counter()
        self.preset = preset
        self.before = before
        self.after = after
        self.window = before + after + 1
        self.dim = feature_dim(preset)
        self.f16_aug = float(f16_aug)

        def _load_one(path: Path):
            with np.load(path) as ep:
                raw = ep["states"]
                labels = ep["labels"]
                ground = ep["grounded_throughout"] & (TABLE[labels, 5] == 0)
                empty = ep["empty_boost_throughout"]
            feats = extract_features(raw, preset)  # [T, 2, D]
            feats_q = extract_features(round_states_for_bc_test(raw, "b2_carball_f16"), preset) if self.f16_aug > 0 else None
            flags = (ground.astype(np.int8) + 2 * empty.astype(np.int8))  # [T, 2]
            return feats, feats_q, labels.astype(np.int64), flags

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            loaded = list(pool.map(_load_one, paths))

        # Row 0 is reserved as all-zero padding row
        total_rows = sum(f.shape[0] * 2 for f, _, _, _ in loaded)
        feats_flat = np.zeros((total_rows + 1, self.dim), dtype=np.float32)
        feats_q_flat = np.zeros((total_rows + 1, self.dim), dtype=np.float32) if self.f16_aug > 0 else None
        win_idx = np.zeros((total_rows, self.window), dtype=np.int32)
        pad_mask = np.zeros((total_rows, self.window), dtype=bool)
        y_flat = np.empty(total_rows, dtype=np.int64)
        flags_flat = np.empty(total_rows, dtype=np.int64)

        offsets = np.arange(-before, after + 1, dtype=np.int32)
        cursor = 0
        for feats, feats_q, labels, flags in loaded:
            T = feats.shape[0]
            # Interleave [T, 2] -> [2*T]: index for (t, p) is base + 2*t + p (1-indexed because row 0 is pad)
            base_row = cursor + 1
            n = 2 * T
            feats_flat[base_row : base_row + n] = feats.reshape(n, self.dim)
            if feats_q_flat is not None:
                feats_q_flat[base_row : base_row + n] = feats_q.reshape(n, self.dim)
            y_flat[cursor : cursor + n] = labels.reshape(n)
            flags_flat[cursor : cursor + n] = flags.reshape(n)

            steps = np.arange(T, dtype=np.int32)[:, None] + offsets[None, :]  # [T, W]
            oob = (steps < 0) | (steps >= T)  # [T, W]
            clipped = np.clip(steps, 0, T - 1)
            for p in (0, 1):
                row_ids = base_row + 2 * clipped + p
                row_ids = np.where(oob, 0, row_ids)
                win_idx[cursor + p : cursor + n : 2] = row_ids
                pad_mask[cursor + p : cursor + n : 2] = oob
            cursor += n

        self.n = total_rows
        self.feats = torch.from_numpy(feats_flat).to(device=device, non_blocking=True)
        self.feats_q = torch.from_numpy(feats_q_flat).to(device=device, non_blocking=True) if feats_q_flat is not None else None
        self.win_idx = torch.from_numpy(win_idx).to(device=device, non_blocking=True)
        self.pad_mask = torch.from_numpy(pad_mask).to(device=device, non_blocking=True)
        self.y = torch.from_numpy(y_flat).to(device=device, non_blocking=True)
        self.flags = torch.from_numpy(flags_flat).to(device=device, non_blocking=True)
        self.load_seconds = perf_counter() - t0

    def get_batch(self, idx: torch.Tensor, training: bool = False, gen: torch.Generator | None = None):
        w = self.win_idx[idx]
        x = self.feats[w]
        if training and self.feats_q is not None and self.f16_aug > 0:
            use_q = torch.rand(len(idx), generator=gen, device=x.device) < self.f16_aug
            if use_q.any():
                x = torch.where(use_q[:, None, None], self.feats_q[w], x)
        pad = self.pad_mask[idx]
        return x, pad, self.y[idx], self.flags[idx]


@torch.inference_mode()
def evaluate_dataset(
    model: nn.Module,
    ds: GPUWindowDataset,
    masks_gpu: torch.Tensor,
    nexto_mask_gpu: torch.Tensor,
    batch_size: int = 2048,
    use_bf16: bool = True,
) -> dict:
    model.eval()
    n = ds.n
    ce_sum = 0.0
    eq_sum = 0.0
    exact_hits = torch.zeros(3, dtype=torch.long, device=ds.y.device)
    compat_hits = torch.zeros(3, dtype=torch.long, device=ds.y.device)
    ground_n = 0
    ground_exact1 = 0
    ground_compat1 = 0
    other_n = 0
    other_exact1 = 0
    other_compat1 = 0
    nexto_n = 0
    nexto_exact1 = 0
    added_n = 0
    added_exact1 = 0

    for start in range(0, n, batch_size):
        idx = torch.arange(start, min(start + batch_size, n), device=ds.y.device)
        x, pad, y, fl = ds.get_batch(idx)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16 and x.is_cuda):
            logits = model(x, pad)
        logits_f32 = logits.float()
        ce_sum += nn.functional.cross_entropy(logits_f32, y, reduction="sum").item()
        compat_row = masks_gpu[fl, y]
        eq_losses = logits_f32.logsumexp(dim=1) - logits_f32.masked_fill(~compat_row, -torch.inf).logsumexp(dim=1)
        eq_sum += eq_losses.sum().item()

        top5 = logits_f32.topk(5, dim=-1).indices
        ex = top5 == y[:, None]
        cp = masks_gpu[fl[:, None], y[:, None], top5]

        ex1 = ex[:, 0]
        cp1 = cp[:, 0]
        exact_hits[0] += ex1.sum()
        exact_hits[1] += ex[:, :3].any(dim=1).sum()
        exact_hits[2] += ex.any(dim=1).sum()
        compat_hits[0] += cp1.sum()
        compat_hits[1] += cp[:, :3].any(dim=1).sum()
        compat_hits[2] += cp.any(dim=1).sum()

        is_g = (fl & 1) != 0
        is_o = ~is_g
        ground_n += int(is_g.sum())
        ground_exact1 += int(ex1[is_g].sum())
        ground_compat1 += int(cp1[is_g].sum())
        other_n += int(is_o.sum())
        other_exact1 += int(ex1[is_o].sum())
        other_compat1 += int(cp1[is_o].sum())

        is_nx = nexto_mask_gpu[y]
        nexto_n += int(is_nx.sum())
        nexto_exact1 += int(ex1[is_nx].sum())
        added_n += int((~is_nx).sum())
        added_exact1 += int(ex1[~is_nx].sum())

    return {
        "samples": n,
        "ce_loss": ce_sum / n,
        "eq_loss": eq_sum / n,
        "exact_top1": exact_hits[0].item() / n,
        "exact_top3": exact_hits[1].item() / n,
        "exact_top5": exact_hits[2].item() / n,
        "compat_top1": compat_hits[0].item() / n,
        "compat_top3": compat_hits[1].item() / n,
        "compat_top5": compat_hits[2].item() / n,
        "ground_samples": ground_n,
        "ground_exact_top1": ground_exact1 / ground_n if ground_n else None,
        "ground_compat_top1": ground_compat1 / ground_n if ground_n else None,
        "other_samples": other_n,
        "other_exact_top1": other_exact1 / other_n if other_n else None,
        "other_compat_top1": other_compat1 / other_n if other_n else None,
        "nexto_exact_top1": nexto_exact1 / nexto_n if nexto_n else None,
        "added_exact_top1": added_exact1 / added_n if added_n else None,
    }


def _unwrap_state_dict(model: nn.Module) -> dict:
    orig = getattr(model, "_orig_mod", model)
    return {k: v.detach().cpu() for k, v in orig.state_dict().items()}


def train_single_run(
    *,
    name: str,
    arch: str,
    preset: str,
    loss_kind: str,
    train_ds: GPUWindowDataset,
    val_sets: dict[str, GPUWindowDataset],
    out_dir: Path,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    warmup_epochs: float,
    width: int,
    layers: int,
    heads: int,
    dropout: float,
    seed: int,
    use_compile: bool,
    device: torch.device,
    nexto_ids: list[int],
    save_checkpoints: bool = True,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    kwargs = dict(width=width, dropout=dropout)
    if arch == "transformer":
        kwargs.update(layers=layers, heads=heads)

    raw_model = build_model(arch, train_ds.dim, train_ds.before, train_ds.after, **kwargs).to(device)
    n_params = sum(p.numel() for p in raw_model.parameters())
    model = torch.compile(raw_model) if use_compile else raw_model

    masks_gpu = torch.from_numpy(MASKS_NP).to(device)
    nexto_mask_gpu = torch.zeros(N_CLASSES, dtype=torch.bool, device=device)
    nexto_mask_gpu[nexto_ids] = True

    optimizer = torch.optim.AdamW(raw_model.parameters(), lr=lr, weight_decay=weight_decay)
    steps_per_epoch = (train_ds.n // batch_size) if use_compile else math.ceil(train_ds.n / batch_size)
    total_steps = epochs * steps_per_epoch
    warmup_steps = max(1, int(warmup_epochs * steps_per_epoch))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    gen = torch.Generator(device=device).manual_seed(seed)

    print(
        f"\n=== [{name}] arch={arch} preset={preset} (D={train_ds.dim}) "
        f"ctx=±{train_ds.before} loss={loss_kind} params={n_params:,} "
        f"train={train_ds.n:,} ep={epochs} bs={batch_size} lr={lr} compile={use_compile} ===",
        flush=True,
    )

    history = []
    best_val_loss = float("inf")
    best_val_compat = -1.0
    best_loss_epoch = 0
    best_compat_epoch = 0
    start_epoch = 1
    t_start = perf_counter()

    resume_path = out_dir / "resume_state.pt"
    if save_checkpoints and resume_path.is_file():
        st = torch.load(resume_path, map_location="cpu", weights_only=False)
        if st.get("epochs") == epochs and st.get("seed") == seed and st.get("arch") == arch:
            raw_model.load_state_dict(st["model"])
            optimizer.load_state_dict(st["optimizer"])
            scheduler.load_state_dict(st["scheduler"])
            gen.set_state(st["gen_state"].cpu())
            history = st["history"]
            best_val_loss = st["best_val_loss"]
            best_val_compat = st["best_val_compat"]
            best_loss_epoch = st["best_loss_epoch"]
            best_compat_epoch = st["best_compat_epoch"]
            start_epoch = st["epoch"] + 1
            print(f"[{name}] Resuming from epoch {start_epoch}/{epochs}", flush=True)

    meta_ck = {
        "name": name,
        "arch": arch,
        "preset": preset,
        "in_dim": train_ds.dim,
        "before": train_ds.before,
        "after": train_ds.after,
        "width": width,
        "layers": layers if arch == "transformer" else None,
        "heads": heads if arch == "transformer" else None,
        "dropout": dropout,
        "loss_kind": loss_kind,
        "seed": seed,
        "parameters": n_params,
        "table_sha256": FINGERPRINT,
        "ticks_per_decision": 8,
    }

    for epoch in range(start_epoch, epochs + 1):
        ep_t0 = perf_counter()
        model.train()
        perm = torch.randperm(train_ds.n, generator=gen, device=device)
        train_loss_sum = 0.0
        n_batches = 0

        for start in range(0, train_ds.n - (batch_size - 1 if use_compile else 0), batch_size):
            idx = perm[start : start + batch_size]
            x, pad, y, fl = train_ds.get_batch(idx, training=True, gen=gen)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(x, pad)
            logits_f32 = logits.float()
            if loss_kind == "ce":
                loss = nn.functional.cross_entropy(logits_f32, y)
            elif loss_kind == "equivalence":
                loss = equivalence_loss(logits_f32, y, masks_gpu[fl, y], None)
            else:
                raise ValueError(f"Unknown loss_kind: {loss_kind}")

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            train_loss_sum += loss.item()
            n_batches += 1

        val_metrics = {
            split_name: evaluate_dataset(raw_model, vds, masks_gpu, nexto_mask_gpu)
            for split_name, vds in val_sets.items()
        }
        ep_sec = perf_counter() - ep_t0
        v45 = val_metrics["val_swap45"]
        vnat = val_metrics["val_native"]
        monitor_loss = v45["ce_loss"] if loss_kind == "ce" else v45["eq_loss"]
        monitor_compat = v45["compat_top1"]

        row = {
            "epoch": epoch,
            "seconds": round(ep_sec, 2),
            "lr": float(scheduler.get_last_lr()[0]),
            "train_loss": train_loss_sum / max(1, n_batches),
            "monitor_loss": monitor_loss,
            "val": val_metrics,
        }
        history.append(row)

        improved_flags = []
        if monitor_loss < best_val_loss:
            best_val_loss = monitor_loss
            best_loss_epoch = epoch
            improved_flags.append("best_loss")
            if save_checkpoints:
                torch.save({"model": _unwrap_state_dict(model), "epoch": epoch, **meta_ck}, out_dir / "best_loss.pt")
        if monitor_compat > best_val_compat:
            best_val_compat = monitor_compat
            best_compat_epoch = epoch
            improved_flags.append("best_compat")
            if save_checkpoints:
                torch.save({"model": _unwrap_state_dict(model), "epoch": epoch, **meta_ck}, out_dir / "best_compat.pt")

        tag = f" *[{','.join(improved_flags)}]" if improved_flags else ""
        print(
            f"[{name}] ep {epoch:02d}/{epochs} | {ep_sec:4.1f}s | tr={row['train_loss']:.4f} | "
            f"s45 loss={monitor_loss:.4f} ex1={v45['exact_top1']:.2%} cp1={v45['compat_top1']:.2%} "
            f"(g={v45['ground_compat_top1']:.2%} o={v45['other_compat_top1']:.2%}) | "
            f"nat ex1={vnat['exact_top1']:.2%} cp1={vnat['compat_top1']:.2%}{tag}",
            flush=True,
        )
        if save_checkpoints:
            tmp = out_dir / "resume_state.tmp"
            torch.save(
                {
                    "model": _unwrap_state_dict(model),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "gen_state": gen.get_state().cpu(),
                    "epoch": epoch,
                    "epochs": epochs,
                    "seed": seed,
                    "arch": arch,
                    "history": history,
                    "best_val_loss": best_val_loss,
                    "best_val_compat": best_val_compat,
                    "best_loss_epoch": best_loss_epoch,
                    "best_compat_epoch": best_compat_epoch,
                },
                tmp,
            )
            tmp.replace(resume_path)

    if save_checkpoints:
        torch.save({"model": _unwrap_state_dict(model), "epoch": epochs, **meta_ck}, out_dir / "last.pt")

    summary = {
        **meta_ck,
        "train_labels": train_ds.n,
        "total_seconds": round(perf_counter() - t_start, 2),
        "best_loss_epoch": best_loss_epoch,
        "best_val_loss": best_val_loss,
        "best_compat_epoch": best_compat_epoch,
        "best_val_compat": best_val_compat,
        "best_loss_val": history[best_loss_epoch - 1]["val"],
        "best_compat_val": history[best_compat_epoch - 1]["val"],
        "final_val": history[-1]["val"],
        "history": history,
    }
    (out_dir / "train_report.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def load_splits(
    data_root: Path,
    preset: str,
    before: int,
    after: int,
    device: torch.device,
    max_train_per_split: int | None = None,
    f16_aug: float = 0.0,
):
    meta20, p20 = collection(data_root / "train_swap20")
    meta45, p45 = collection(data_root / "train_swap45")
    assert meta20["table_sha256"] == FINGERPRINT and meta45["table_sha256"] == FINGERPRINT
    if max_train_per_split is not None:
        p20 = p20[:max_train_per_split]
        p45 = p45[:max_train_per_split]
    train_paths = p20 + p45

    val_paths = {}
    for vname in ("val_native", "val_swap20", "val_swap45"):
        vm, vp = collection(data_root / vname)
        assert vm["table_sha256"] == FINGERPRINT
        val_paths[vname] = vp

    train_ds = GPUWindowDataset(train_paths, preset, before, after, device, f16_aug=f16_aug)
    val_sets = {k: GPUWindowDataset(vp, preset, before, after, device) for k, vp in val_paths.items()}
    print(
        f"Loaded preset={preset} ctx=±{before} in {train_ds.load_seconds:.1f}s | "
        f"train={train_ds.n:,} | "
        + " ".join(f"{k}={v.n:,}" for k, v in val_sets.items()),
        flush=True,
    )
    return train_ds, val_sets, meta20["nexto_to_bin"]


def run_ablation(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_root = args.data_root / "ablation"
    out_root.mkdir(parents=True, exist_ok=True)
    ablation_configs = [
        # (name, preset, before, after)
        ("body_ctx10", "body", 10, 10),
        ("body_rot_ctx10", "body_rot", 10, 10),
        ("body_slip_ctx10", "body_slip", 10, 10),
        ("body_arena_ctx10", "body_arena", 10, 10),
        ("body_inter_ctx10", "body_inter", 10, 10),
        ("native_v1_ctx10", "native_v1", 10, 10),
        ("native_v1_ctx2", "native_v1", 2, 2),
        ("body_slip_arena_ctx10", "body_slip_arena", 10, 10),
        ("native_v2_ctx10", "native_v2", 10, 10),
        ("native_v2_ctx6", "native_v2", 6, 6),
    ]
    summary_path = out_root / "ablation_summary.json"
    results = json.loads(summary_path.read_text()) if summary_path.is_file() else {}
    for name, preset, before, after in ablation_configs:
        if name in results:
            print(f"[ablate] skipping already-completed {name}", flush=True)
            continue
        train_ds, val_sets, nexto_ids = load_splits(
            args.data_root, preset, before, after, device, max_train_per_split=args.ablate_eps_per_split
        )
        res = train_single_run(
            name=name,
            arch="transformer",
            preset=preset,
            loss_kind="ce",
            train_ds=train_ds,
            val_sets=val_sets,
            out_dir=out_root / name,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            warmup_epochs=1.5,
            width=128,
            layers=3,
            heads=4,
            dropout=0.1,
            seed=args.seed,
            use_compile=args.compile,
            device=device,
            nexto_ids=nexto_ids,
            save_checkpoints=False,
        )
        results[name] = {
            "preset": preset,
            "in_dim": res["in_dim"],
            "ctx": before,
            "parameters": res["parameters"],
            "seconds": res["total_seconds"],
            "best_compat_epoch": res["best_compat_epoch"],
            "val_swap45": res["best_compat_val"]["val_swap45"],
            "val_native": res["best_compat_val"]["val_native"],
            "val_swap20": res["best_compat_val"]["val_swap20"],
        }
        del train_ds, val_sets
        torch.cuda.empty_cache()
        (out_root / "ablation_summary.json").write_text(json.dumps(results, indent=2) + "\n")

    print("\n=== FEATURE ABLATION SUMMARY (best compat epoch on val_swap45) ===", flush=True)
    for name, r in results.items():
        v45 = r["val_swap45"]
        vn = r["val_native"]
        print(
            f"{name:18s} | D={r['in_dim']:3d} | ctx=±{r['ctx']:2d} | "
            f"s45 ex1={v45['exact_top1']:.2%} cp1={v45['compat_top1']:.2%} "
            f"(g={v45['ground_compat_top1']:.2%} air/other={v45['other_compat_top1']:.2%}) | "
            f"nat ex1={vn['exact_top1']:.2%} cp1={vn['compat_top1']:.2%}",
            flush=True,
        )


def run_arm(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_ds, val_sets, nexto_ids = load_splits(
        args.data_root, args.preset, args.before, args.after, device,
        max_train_per_split=None, f16_aug=args.f16_aug,
    )
    train_single_run(
        name=args.name,
        arch=args.arch,
        preset=args.preset,
        loss_kind=args.loss,
        train_ds=train_ds,
        val_sets=val_sets,
        out_dir=args.data_root / "arms" / args.name,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        warmup_epochs=2.0,
        width=args.width,
        layers=args.layers,
        heads=args.heads,
        dropout=args.dropout,
        seed=args.seed,
        use_compile=args.compile,
        device=device,
        nexto_ids=nexto_ids,
        save_checkpoints=True,
    )


def main():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    ab = sub.add_parser("ablate")
    ab.add_argument("--data-root", type=Path, default=DATA_ROOT)
    ab.add_argument("--ablate-eps-per-split", type=int, default=160)
    ab.add_argument("--epochs", type=int, default=12)
    ab.add_argument("--batch-size", type=int, default=1024)
    ab.add_argument("--lr", type=float, default=1.5e-3)
    ab.add_argument("--weight-decay", type=float, default=1e-2)
    ab.add_argument("--seed", type=int, default=42)
    ab.add_argument("--compile", action="store_true")
    ab.set_defaults(run=run_ablation)

    tr = sub.add_parser("train")
    tr.add_argument("--name", required=True)
    tr.add_argument("--arch", choices=("transformer", "convnet"), required=True)
    tr.add_argument("--preset", choices=tuple(PRESETS.keys()), default="native_v1")
    tr.add_argument("--loss", choices=("ce", "equivalence"), default="ce")
    tr.add_argument("--data-root", type=Path, default=DATA_ROOT)
    tr.add_argument("--before", type=int, default=10)
    tr.add_argument("--after", type=int, default=10)
    tr.add_argument("--width", type=int, default=192)
    tr.add_argument("--layers", type=int, default=4)
    tr.add_argument("--heads", type=int, default=6)
    tr.add_argument("--dropout", type=float, default=0.1)
    tr.add_argument("--epochs", type=int, default=30)
    tr.add_argument("--batch-size", type=int, default=1024)
    tr.add_argument("--lr", type=float, default=1.2e-3)
    tr.add_argument("--weight-decay", type=float, default=1e-2)
    tr.add_argument("--seed", type=int, default=42)
    tr.add_argument("--f16-aug", type=float, default=0.0, help="fraction of training samples using unit_pos+float16 states")
    tr.add_argument("--compile", action="store_true")
    tr.set_defaults(run=run_arm)

    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
