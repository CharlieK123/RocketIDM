"""Bidirectional state-window classifier for the controls between two states."""

import json
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from actions import N_CLASSES, read_table, table_fingerprint

BALL_FEATURES = 9
CAR_FEATURES = 16
STATE_WIDTH = BALL_FEATURES + 2 * CAR_FEATURES


def viewpoints(states):
    ball, blue, orange = np.split(states, [BALL_FEATURES, BALL_FEATURES + CAR_FEATURES], axis=-1)
    ball_scale = np.repeat([4096, 6000, 6], 3).astype(np.float32)
    car_scale = np.array([4096] * 3 + [2300] * 3 + [5.5] * 3 + [1] * 6 + [100], dtype=np.float32)
    ball, blue, orange = ball / ball_scale, blue / car_scale, orange / car_scale
    turn = np.array([-1, -1, 1], dtype=np.float32)
    turn_car = np.array([*np.tile(turn, 5), 1], dtype=np.float32)
    return np.stack((
        np.concatenate((ball, blue, orange), axis=-1),
        np.concatenate((ball * np.tile(turn, 3), orange * turn_car, blue * turn_car), axis=-1),
    ), axis=1)


class Windows(Dataset):
    def __init__(self, episodes, before, after, ground_only=None, empty_boost=None):
        self.episodes = episodes
        self.ground_only = ground_only
        self.empty_boost = empty_boost
        self.offsets = np.arange(-before, after + 2)
        self.ends = np.cumsum([labels.size for _, labels in episodes])
        self.counts = np.bincount(np.concatenate([labels.ravel() for _, labels in episodes]), minlength=N_CLASSES)

    def __len__(self):
        return int(self.ends[-1])

    def __getitem__(self, index):
        episode = np.searchsorted(self.ends, index, side="right")
        local = index - (self.ends[episode - 1] if episode else 0)
        decision, player = divmod(local, 2)
        states, labels = self.episodes[episode]
        positions = decision + self.offsets
        padding = (positions < 0) | (positions >= len(states))
        window = states[np.clip(positions, 0, len(states) - 1), player].copy()
        window[padding] = 0
        example = window, padding, np.int64(labels[decision, player])
        if self.ground_only is not None or self.empty_boost is not None:
            ground = self.ground_only[episode][decision, player] if self.ground_only is not None else np.bool_(False)
            example = (*example, ground)
        if self.empty_boost is not None:
            return (*example, self.empty_boost[episode][decision, player])
        return example


class InverseDynamics(nn.Module):
    def __init__(self, before=15, after=15, width=64, layers=2):
        super().__init__()
        self.before = before
        self.input = nn.Linear(STATE_WIDTH, width)
        self.position = nn.Parameter(torch.randn(before + after + 2, width) * 0.02)
        layer = nn.TransformerEncoderLayer(width, 4, width * 2, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(2 * width + STATE_WIDTH),
                                  nn.Linear(2 * width + STATE_WIDTH, N_CLASSES))

    def forward(self, states, padding):
        tokens = self.encoder(self.input(states) + self.position, src_key_padding_mask=padding)
        center = tokens[:, self.before:self.before + 2].flatten(1)
        difference = states[:, self.before + 1] - states[:, self.before]
        return self.head(torch.cat((center, difference), dim=-1))


def load_episode(path, metadata, *, include_ground=False, include_empty_boost=False):
    with np.load(path) as episode:
        states, labels = episode["states"], episode["labels"]
        ticks, proposals = episode["ticks"], episode["proposals"]
        flags = []
        for field, requested in (("grounded_throughout", include_ground),
                                 ("empty_boost_throughout", include_empty_boost)):
            if requested:
                flag = episode.get(field)
                if flag is None or flag.shape != labels.shape or flag.dtype != np.dtype(bool):
                    raise ValueError(f"Invalid {field} data in {path}")
                flags.append(flag)
    if (
        states.shape != (len(labels) + 1, STATE_WIDTH)
        or ticks.shape != (len(states),)
        or labels.shape != (len(labels), 2)
        or not len(labels)
        or not np.isfinite(states).all()
        or not np.all(np.diff(ticks) == metadata["ticks_per_decision"])
        or np.any((labels < 0) | (labels >= N_CLASSES))
        or proposals.shape != labels.shape
        or np.any((proposals < 0) | (proposals >= len(metadata["nexto_to_bin"])))
    ):
        raise ValueError(f"Invalid transition data in {path}")
    base_ids = np.asarray(metadata["nexto_to_bin"])[proposals]
    original = np.isin(labels, metadata["nexto_to_bin"])
    if np.any(labels[original] != base_ids[original]):
        raise ValueError(f"Original labels do not match their Nexto proposals in {path}")
    return viewpoints(states), labels, *flags


def action_equivalence_masks(controls):
    """Bit 0 ignores air axes. Bit 1 ignores the boost button."""
    ignore = ((), (2, 3, 4), (6,), (2, 3, 4, 6))
    masks = []
    for omitted in ignore:
        fields = [field for field in range(controls.shape[1]) if field not in omitted]
        kept = controls[:, fields]
        masks.append(np.all(kept[:, None, :] == kept[None, :, :], axis=-1))
    return np.stack(masks)


def equivalence_loss(logits, labels, compatible, weights):
    losses = logits.logsumexp(dim=1) - logits.masked_fill(~compatible, -torch.inf).logsumexp(dim=1)
    if weights is None:
        return losses.mean()
    sample_weights = weights[labels]
    return (sample_weights * losses).sum() / sample_weights.sum()


@torch.inference_mode()
def evaluate(model, loader, groups, device, equivalence_masks=None):
    model.eval()
    count = torch.zeros(N_CLASSES, dtype=torch.long)
    top1 = torch.zeros_like(count)
    top3 = torch.zeros_like(count)
    top5 = torch.zeros_like(count)
    loss = 0.0
    condition_scores = {}
    for batch in loader:
        states, padding, label = batch[:3]
        logits = model(states.to(device), padding.to(device))
        loss += nn.functional.cross_entropy(logits, label.to(device), reduction="sum").item()
        predicted = logits.topk(5, dim=-1).indices.cpu()
        exact = predicted == label[:, None]
        exact_hits = torch.stack((exact[:, 0], exact[:, :3].any(dim=1), exact.any(dim=1)), dim=1)
        count += torch.bincount(label, minlength=N_CLASSES)
        top1 += torch.bincount(label[exact_hits[:, 0]], minlength=N_CLASSES)
        top3 += torch.bincount(label[exact_hits[:, 1]], minlength=N_CLASSES)
        top5 += torch.bincount(label[exact_hits[:, 2]], minlength=N_CLASSES)
        if equivalence_masks is not None:
            ground_only = batch[3]
            condition = ground_only.long()
            categories = {"ground_only": ground_only, "other_transitions": ~ground_only,
                          "all_transitions": torch.ones_like(ground_only)}
            if len(batch) == 5:
                empty_boost = batch[4]
                condition += 2 * empty_boost.long()
                categories.update(empty_boost=empty_boost, boost_available=~empty_boost)
            compatible = equivalence_masks[condition[:, None], label[:, None], predicted]
            compatible_hits = torch.stack((compatible[:, 0], compatible[:, :3].any(dim=1),
                                           compatible.any(dim=1)), dim=1)
            for name, contact in categories.items():
                row = condition_scores.setdefault(name, torch.zeros(7, dtype=torch.long))
                row[0] += contact.sum()
                row[1:4] += exact_hits[contact].sum(dim=0)
                row[4:7] += compatible_hits[contact].sum(dim=0)
    result = {"cross_entropy": loss / count.sum().item()}
    for group, ids in groups.items():
        support = count[ids]
        observed = support > 0
        n = support.sum().item()
        result[group] = {
            "samples": n,
            "bins_seen": observed.sum().item(),
            "bins_total": len(ids),
            "missing_ids": np.asarray(ids)[~observed.numpy()].tolist(),
            "top1": top1[ids].sum().item() / n if n else None,
            "top3": top3[ids].sum().item() / n if n else None,
            "top5": top5[ids].sum().item() / n if n else None,
            "macro_recall": (top1[ids][observed] / support[observed]).mean().item() if n else None,
        }
    if condition_scores:
        keys = ("exact_top1", "exact_top3", "exact_top5", "compatible_top1", "compatible_top3", "compatible_top5")
        for name, row in condition_scores.items():
            n = row[0].item()
            result[name] = {"samples": n, **dict(zip(keys, (row[1:] / n).tolist() if n else [None] * 6, strict=True))}
    return result


def make_windows(paths, metadata, before, after, controls=None, *, include_ground=True, include_empty_boost=False):
    if controls is None:
        return Windows([load_episode(path, metadata) for path in paths], before, after)
    episodes, ground_only, empty_boost = [], [], []
    for path in paths:
        states, labels, *flags = load_episode(path, metadata, include_ground=include_ground,
                                             include_empty_boost=include_empty_boost)
        episodes.append((states, labels))
        if include_ground:
            ground_only.append(flags[0] & (controls[labels, 5] == 0))
        if include_empty_boost:
            empty_boost.append(flags[-1])
    return Windows(episodes, before, after, ground_only if include_ground else None,
                   empty_boost if include_empty_boost else None)


def collection(directory):
    metadata = json.loads((directory / "collection.json").read_text())
    paths = sorted(directory.glob("episode-*.npz"))
    if not paths or len(paths) != metadata["episodes"]:
        raise ValueError(f"Incomplete collection at {directory}")
    return metadata, paths


def train_and_validate(args):
    if min(args.before, args.after) < 0 or min(args.epochs, args.batch_size, args.threads, args.layers) < 1:
        raise ValueError("Context must be nonnegative and training dimensions must be positive")
    if args.width < 4 or args.width % 4 or not 0 <= args.class_balance <= 1:
        raise ValueError("Width must be a positive multiple of four and class balance must be in [0, 1]")
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    metadata, paths = collection(args.data)
    if len(paths) < 2:
        raise ValueError("The primary collection needs at least two episodes for a holdout split")
    permutation = np.random.default_rng(args.seed).permutation(len(paths))
    n_valid = max(1, round(0.2 * len(paths)))
    train_paths = [paths[i] for i in permutation[n_valid:]]
    valid_paths = [paths[i] for i in permutation[:n_valid]]
    original_train_paths = list(train_paths)
    has_contact = metadata.get("records_ground_contact", False)
    has_empty_boost = metadata.get("records_empty_boost", False)
    required_metadata = ("table_sha256", "ticks_per_decision", "nexto_to_bin", "added_ids")
    for directory in args.extra_data:
        extra, extra_paths = collection(directory)
        if any(extra[key] != metadata[key] for key in required_metadata):
            raise ValueError(f"Incompatible action table or tick rate at {directory}")
        has_contact &= extra.get("records_ground_contact", False)
        has_empty_boost &= extra.get("records_empty_boost", False)
        train_paths.extend(extra_paths)
    if len({path.resolve() for path in train_paths + valid_paths}) != len(train_paths) + len(valid_paths):
        raise ValueError("The collections contain repeated episodes")
    if args.ground_equivalence and not has_contact:
        raise ValueError("--ground-equivalence requires collections made with --record-ground-contact")
    if args.empty_boost_equivalence and not has_empty_boost:
        raise ValueError("--empty-boost-equivalence requires collections made with --record-empty-boost")
    controls, equivalence_masks, training_groups = None, None, None
    if has_contact or has_empty_boost:
        _, controls = read_table(args.table)
        if table_fingerprint(controls) != metadata["table_sha256"]:
            raise ValueError("The supplied action table does not match the collection fingerprint")
        equivalence_masks = torch.from_numpy(action_equivalence_masks(controls))
        if args.ground_equivalence or args.empty_boost_equivalence:
            training_groups = equivalence_masks.to(device)
    output = args.output or args.data
    if args.output is not None:
        output.mkdir(parents=True)
    train_set, valid_set = (
        make_windows(split, metadata, args.before, args.after, controls, include_ground=has_contact,
                     include_empty_boost=has_empty_boost)
        for split in (train_paths, valid_paths)
    )
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True)
    valid_loader = DataLoader(valid_set, batch_size=args.batch_size)
    model = InverseDynamics(args.before, args.after, args.width, args.layers).to(device)
    if args.init_checkpoint is not None:
        checkpoint = torch.load(args.init_checkpoint, map_location="cpu", weights_only=True)
        saved_config = (
            checkpoint["table_sha256"], checkpoint["ticks_per_decision"],
            checkpoint["before"], checkpoint["after"], checkpoint.get("width", 64), checkpoint.get("layers", 2),
        )
        expected_config = (
            metadata["table_sha256"], metadata["ticks_per_decision"], args.before, args.after, args.width, args.layers,
        )
        if saved_config != expected_config:
            raise ValueError("The checkpoint action table, timing, and architecture must match the training configuration")
        model.load_state_dict(checkpoint["model"])
    if args.compile:
        model.compile()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    groups = {"all": list(range(N_CLASSES)), "nexto": metadata["nexto_to_bin"], "added": metadata["added_ids"]}
    weights = np.maximum(train_set.counts, 1).astype(np.float64) ** -args.class_balance
    weighted_counts = train_set.counts * weights
    loss_weights = torch.as_tensor(weights, dtype=torch.float32, device=device) if args.class_balance else None
    parameters = sum(parameter.numel() for parameter in model.parameters())
    report = {
        "table_sha256": metadata["table_sha256"],
        "context_before": args.before,
        "context_after": args.after,
        "seed": args.seed,
        "batch_size": args.batch_size,
        "width": args.width,
        "layers": args.layers,
        "parameters": parameters,
        "class_balance": args.class_balance,
        "ground_equivalence": args.ground_equivalence,
        "empty_boost_equivalence": args.empty_boost_equivalence,
        "compatibility_rules": {"ground_air_axes": has_contact, "empty_tank_boost_button": has_empty_boost},
        "ground_only_train_labels": (sum(int(mask.sum()) for mask in train_set.ground_only)
                                     if has_contact else None),
        "empty_boost_train_labels": (sum(int(mask.sum()) for mask in train_set.empty_boost)
                                     if has_empty_boost else None),
        "init_checkpoint": str(args.init_checkpoint) if args.init_checkpoint is not None else None,
        "loss_weights": weights.tolist(),
        "added_label_fraction": float(train_set.counts[groups["added"]].sum() / len(train_set)),
        "added_loss_weight_fraction": float(weighted_counts[groups["added"]].sum() / weighted_counts.sum()),
        "device": str(device),
        "compiled": args.compile,
        "threads": args.threads,
        "train_episodes": [path.name for path in original_train_paths],
        "extra_train_episodes": [str(path) for path in train_paths[len(original_train_paths):]],
        "validation_episodes": [path.name for path in valid_paths],
        "train_bin_counts": train_set.counts.tolist(),
        "validation_bin_counts": valid_set.counts.tolist(),
        "epochs": [],
    }
    print(f"Training on {len(train_paths)} episodes and {len(train_set)} labels. "
          f"Validating on {len(valid_paths)} episodes and {len(valid_set)} labels.", flush=True)
    print(f"{parameters:,} parameters | batch {args.batch_size} | "
          f"{args.before + args.after + 2} states | "
          f"added labels {report['added_label_fraction']:.1%} of data, "
          f"{report['added_loss_weight_fraction']:.1%} of loss weight", flush=True)
    start = perf_counter()
    for epoch in range(1, args.epochs + 1):
        epoch_start = perf_counter()
        model.train()
        for batch in train_loader:
            states, padding, labels = batch[:3]
            logits = model(states.to(device), padding.to(device))
            labels = labels.to(device)
            if training_groups is None:
                loss = nn.functional.cross_entropy(logits, labels, weight=loss_weights)
            else:
                condition = torch.zeros_like(labels)
                if args.ground_equivalence:
                    condition += batch[3].to(device=device, dtype=torch.long)
                if args.empty_boost_equivalence:
                    condition += 2 * batch[4].to(device=device, dtype=torch.long)
                loss = equivalence_loss(logits, labels, training_groups[condition, labels], loss_weights)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        result = evaluate(model, valid_loader, groups, device, equivalence_masks)
        result["seconds"] = perf_counter() - epoch_start
        report["epochs"].append(result)
        print(f"Epoch {epoch}/{args.epochs} | {result['seconds']:.1f}s | "
              f"validation CE {result['cross_entropy']:.3f}", flush=True)
        for split in ("nexto", "added"):
            metrics = result[split]
            top1 = f"{metrics['top1']:.1%}" if metrics["samples"] else "n/a"
            top5 = f"{metrics['top5']:.1%}" if metrics["samples"] else "n/a"
            print(f"  {split:>5} | top-1 {top1} | top-5 {top5} | {metrics['samples']} labels | "
                  f"{metrics['bins_seen']}/{metrics['bins_total']} bins", flush=True)
        report["training_seconds"] = perf_counter() - start
        checkpoint = output / "idm.pt"
        temporary = output / "idm.tmp"
        torch.save({
            "model": model.state_dict(), "before": args.before, "after": args.after,
            "width": args.width, "layers": args.layers, "epoch": epoch,
            "table_sha256": metadata["table_sha256"], "ticks_per_decision": metadata["ticks_per_decision"],
        }, temporary)
        temporary.replace(checkpoint)
        temporary = output / "validation.tmp"
        temporary.write_text(json.dumps(report, indent=2) + "\n")
        temporary.replace(output / "validation.json")
