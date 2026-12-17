"""Human-Polish Fine-Tuning of the 5.43M Production Backblaze v2-15hz IDM.

Warm-starts from prod_b2_transformer_6m/best_ema_compat.pt and fine-tunes on ~4.4M
Backblaze-phase-aligned labels:
  1. ~3.00M base episodes (train_*) patched on-the-fly with live ~29 Hz boost_amount +
     exact t+1-peaking actor flags (fixing the 1-frame actor-flag timing offset).
  2. ~1.4M fresh Human-Style Analog & Aerial episodes (human_style/hs_*) featuring smooth
     2-5 frame partial throttle (0.4/0.8), partial steer (±0.3/±0.7), powerslide arcs,
     boost-edge bursts, aerial rotations (±0.3/±0.6/±1.0), and sub-frame switch jitter.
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
from diagnostics.gpu_models import IDMTransformer
from idm import action_equivalence_masks, collection, equivalence_loss
from production_b2.b2_features import B2_FEATURE_DIM, NOMINAL_DT, extract_b2_features
from production_b2.b2_train import evaluate_store, update_ema

DATA_ROOT = ROOT / "runs" / "production_b2"
_, TABLE = read_table(ROOT / "actions_279.csv")
FINGERPRINT = table_fingerprint(TABLE)
MASKS_NP = action_equivalence_masks(TABLE)


def _patch_legacy_b2_episode(ep) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Patch legacy train_*/val_* episode to match real Backblaze shard_00000 timing:
      - Unfreeze boost_amount (cols 24 and 40) using byte-quantized live states[:, 24/40]
      - Use exact 8*t actors (ep["actors"]) where boost_active peaks at row t+1 (~98%)
        instead of the 1-frame-early searchsorted(side='left') b2_actors.
    """
    b2_s = ep["b2_states"].copy()
    clean_s = ep["states"]
    # Quantize live boost exactly like Backblaze raw 0..255 byte
    b2_s[:, 24] = np.round(np.clip(clean_s[:, 24], 0.0, 100.0) * 2.55) / 2.55
    b2_s[:, 40] = np.round(np.clip(clean_s[:, 40], 0.0, 100.0) * 2.55) / 2.55
    actors = ep["actors"]
    return b2_s, actors, ep["b2_hit_team"], ep["b2_dt"]


class B2AlignedWindowStore:
    """GPU-resident float16 store mixing phase-patched base episodes + native v2 human-style episodes."""

    def __init__(
        self,
        items: list[tuple[Path, bool]],  # (path, is_native_v2)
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

        def _load_one(item: tuple[Path, bool]):
            path, is_v2 = item
            with np.load(path) as ep:
                labels = ep["labels"]
                ground = ep["grounded_throughout"] & (TABLE[labels, 5] == 0)
                empty = ep["empty_boost_throughout"]
                flags = ground.astype(np.int8) + 2 * empty.astype(np.int8)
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

        total_rows = sum(f.shape[0] * 2 for f, _, _, _ in loaded)
        feats_flat = np.zeros((total_rows + 1, self.dim), dtype=np.float16)
        feats_clean_flat = (
            np.zeros((total_rows + 1, self.dim), dtype=np.float16)
            if (clean_mix_prob > 0.0 and use_b2_replicated)
            else None
        )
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


def main() -> None:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--init-ckpt",
        type=Path,
        default=DATA_ROOT / "models" / "prod_b2_transformer_6m" / "best_ema_compat.pt",
    )
    ap.add_argument("--name", default="prod_b2_human_polish_6m")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--clean-mix", type=float, default=0.05)
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = DATA_ROOT / "models" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)

    init_ck = torch.load(args.init_ckpt, map_location="cpu", weights_only=True)
    assert init_ck["table_sha256"] == FINGERPRINT
    before = int(init_ck["before"])
    after = int(init_ck["after"])
    width = int(init_ck["width"])
    layers = int(init_ck["layers"])
    heads = int(init_ck["heads"])
    dropout = float(init_ck.get("dropout", 0.1))

    # 1. Gather legacy base training episodes (patched on load)
    train_items: list[tuple[Path, bool]] = []
    for d in sorted(DATA_ROOT.glob("train_*")):
        if d.is_dir() and (d / "collection.json").is_file():
            meta, paths = collection(d)
            assert meta["table_sha256"] == FINGERPRINT
            train_items.extend((p, False) for p in paths)

    # 2. Gather fresh human-style analog/aerial episodes (hold out last 16 eps of hs_e45_4 + hs_e65_4)
    hs_val_items: list[tuple[Path, bool]] = []
    hs_root = DATA_ROOT / "human_style"
    for d in sorted(hs_root.glob("hs_*")):
        if d.is_dir() and (d / "collection.json").is_file():
            meta, paths = collection(d)
            assert meta["table_sha256"] == FINGERPRINT
            if d.name in ("hs_e45_4", "hs_e65_4"):
                hs_val_items.extend((p, True) for p in paths[-16:])
                train_items.extend((p, True) for p in paths[:-16])
            else:
                train_items.extend((p, True) for p in paths)

    assert hs_val_items, "No human_style/hs_* collections found!"

    val_sets = {}
    val_sets["val_human_style"] = B2AlignedWindowStore(hs_val_items, before, after, device, use_b2_replicated=True)
    for vname in ("val_native", "val_contact35", "val_contact55"):
        _, vp = collection(DATA_ROOT / vname)
        val_sets[vname] = B2AlignedWindowStore([(p, False) for p in vp], before, after, device, use_b2_replicated=True)
    _, vp35 = collection(DATA_ROOT / "val_contact35")
    val_sets["val_contact35_clean"] = B2AlignedWindowStore(
        [(p, False) for p in vp35], before, after, device, use_b2_replicated=False
    )

    n_base = sum(1 for _, v2 in train_items if not v2)
    n_hs = sum(1 for _, v2 in train_items if v2)
    print(
        f"Loading {len(train_items):,} episodes ({n_base:,} phase-patched base + {n_hs:,} human-style v2) into GPU...",
        flush=True,
    )
    train_ds = B2AlignedWindowStore(
        train_items,
        before,
        after,
        device,
        use_b2_replicated=True,
        clean_mix_prob=args.clean_mix,
    )
    vram_gb = torch.cuda.memory_allocated() / 1e9 if device.type == "cuda" else 0.0
    print(
        f"Loaded {train_ds.n:,} training labels in {train_ds.load_seconds:.1f}s | "
        f"GPU VRAM: {vram_gb:.2f} GB | " + " ".join(f"{k}={v.n:,}" for k, v in val_sets.items()),
        flush=True,
    )

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    model = IDMTransformer(
        in_dim=B2_FEATURE_DIM,
        before=before,
        after=after,
        width=width,
        layers=layers,
        heads=heads,
        dropout=dropout,
    ).to(device)
    model.load_state_dict(init_ck["model"])
    ema_model = copy.deepcopy(model).eval()
    n_params = sum(p.numel() for p in model.parameters())
    masks_gpu = torch.from_numpy(MASKS_NP).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = math.ceil(train_ds.n / args.batch_size)
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = max(1, int(0.5 * steps_per_epoch))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    gen = torch.Generator(device=device).manual_seed(args.seed)

    meta_ck = {
        "name": args.name,
        "format": "production_b2_v2_human_polish",
        "arch": "transformer",
        "in_dim": B2_FEATURE_DIM,
        "before": before,
        "after": after,
        "width": width,
        "layers": layers,
        "heads": heads,
        "dropout": dropout,
        "loss_kind": "equivalence",
        "clean_mix": args.clean_mix,
        "seed": args.seed,
        "parameters": n_params,
        "train_labels": train_ds.n,
        "table_sha256": FINGERPRINT,
        "ticks_per_decision": 8,
        "init_ckpt": str(args.init_ckpt),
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

    # Zero-shot baseline check before epoch 1
    if start_epoch == 1:
        pre_hs = evaluate_store(ema_model, val_sets["val_human_style"], masks_gpu)
        pre_c35 = evaluate_store(ema_model, val_sets["val_contact35"], masks_gpu)
        print(
            f"[pre-polish ep 0] val_human_style cp1={pre_hs['compat_top1']*100:.2f}% "
            f"(ex1={pre_hs['exact_top1']*100:.2f}%, eq={pre_hs['eq_loss']:.4f}) | "
            f"val_contact35_aligned cp1={pre_c35['compat_top1']*100:.2f}%",
            flush=True,
        )

    print(
        f"\n=== [{args.name}] warm-start fine-tune | params={n_params:,} | train={train_ds.n:,} | "
        f"ep={args.epochs} bs={args.batch_size} lr={args.lr} ===",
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
            loss = equivalence_loss(z, y, masks_gpu[fl, y], None)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            update_ema(ema_model, model, args.ema_decay)

            tr_loss_sum += float(loss.item())
            n_batches += 1

        tr_loss = tr_loss_sum / max(1, n_batches)
        val_raw = {k: evaluate_store(model, ds, masks_gpu) for k, ds in val_sets.items()}
        val_ema = {k: evaluate_store(ema_model, ds, masks_gpu) for k, ds in val_sets.items()}
        ep_sec = perf_counter() - ep_t0
        cur_lr = float(optimizer.param_groups[0]["lr"])

        rec = {
            "epoch": epoch,
            "seconds": round(ep_sec, 1),
            "lr": cur_lr,
            "train_loss": tr_loss,
            "val_raw": val_raw,
            "val_ema": val_ema,
        }
        history.append(rec)

        # Selection metric: average of human-style analog/aerial + contact35 aligned compat top-1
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

        # Overwrite single latest + resume checkpoint every epoch (no file buildup)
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
                "gen_state": gen.get_state().cpu(),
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
            f"ep {epoch:2d}/{args.epochs} ({ep_sec:5.1f}s) lr={cur_lr:.2e} tr={tr_loss:.4f} | "
            f"hs_ema={hs_e['compat_top1']*100:5.2f}% (ex={hs_e['exact_top1']*100:5.2f}%) | "
            f"c35_ema={c35_e['compat_top1']*100:5.2f}% | nat_ema={nat_e['compat_top1']*100:5.2f}% | "
            f"clean={cln_e['compat_top1']*100:5.2f}% {' '.join(marks)}",
            flush=True,
        )

        report = {**meta_ck, "total_seconds": round(perf_counter() - t0, 1), "history": history}
        (out_dir / "train_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\nFinished {args.epochs} polish epochs in {(perf_counter()-t0)/60.0:.1f} min -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
