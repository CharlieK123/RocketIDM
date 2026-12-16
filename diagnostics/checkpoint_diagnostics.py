"""Evaluate action-label fidelity on the original and two fresh simulation holdouts."""

import io
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from actions import CONTROL_FIELDS, read_table
from idm import InverseDynamics, Windows, collection, load_episode

root = Path("runs")
output = root / "diagnostics"
run = root / "desktop-context15-width64-layers2-100ep-compiled"
report = json.loads((run / "validation.json").read_text())
_, controls = read_table(Path("actions_279.csv"))
train_counts = np.array(report["train_bin_counts"])
prior = np.argsort(-train_counts)[:5]
shifts = (-12, -6, -1, 0, 1, 6, 12)


def dataset(directory, names=None):
    metadata, paths = collection(directory)
    assert metadata["table_sha256"] == report["table_sha256"]
    if names is not None:
        paths = [directory / name for name in names]
    episodes = [load_episode(path, metadata) for path in paths]
    return episodes, np.isin(np.arange(len(controls)), metadata["added_ids"])


def summary(hit, mask):
    count = int(mask.sum())
    return {"n": count, "acc": hit[mask].mean(axis=0).tolist() if count else None}


def evaluate(model, episodes, added, before, after):
    loader = DataLoader(Windows(episodes, before, after), batch_size=256)
    ranked, confidence, loss, targets = [], [], [], []
    with torch.inference_mode():
        for states, padding, target in loader:
            logits = model(states, padding)
            best = logits.topk(5, dim=1)
            normalizer = logits.logsumexp(dim=1)
            ranked.append(best.indices.numpy())
            confidence.append((best.values[:, 0] - normalizer).exp().numpy())
            loss.append((normalizer - logits.gather(1, target[:, None]).squeeze(1)).numpy())
            targets.append(target.numpy())

    ranked = np.concatenate(ranked)
    confidence = np.concatenate(confidence)
    targets = np.concatenate(targets)
    loss = np.concatenate(loss)
    matched = ranked == targets[:, None]
    hit = np.column_stack((matched[:, 0], matched[:, :3].any(axis=1), matched.any(axis=1)))
    wrong = ~hit[:, 0]

    actual, predicted = controls[targets], controls[ranked[:, 0]]
    fields_match = np.isclose(actual, predicted)
    differences = (~fields_match).sum(axis=1)
    height = np.concatenate([states[:-1, :, 11].ravel() * 4096 for states, _ in episodes])
    previous = np.concatenate([
        np.vstack((np.full((1, 2), -1), labels[:-1])).ravel() for _, labels in episodes
    ])
    groups = {
        "all": np.ones(len(targets), dtype=bool),
        "nexto": ~added[targets],
        "added": added[targets],
        "changed": (previous >= 0) & (targets != previous),
        "repeated": targets == previous,
        "near_floor": height < 35,
        "high_air": height > 160,
    }
    results = {name: summary(hit, mask) for name, mask in groups.items()}
    results["loss"] = float(loss.mean())
    results["prior"] = [
        float(np.isin(targets, prior[:k]).mean()) for k in (1, 3, 5)
    ]
    results["wrong_one_field"] = float((differences[wrong] == 1).mean())
    results["wrong_at_most_two_fields"] = float((differences[wrong] <= 2).mean())
    results["predicted_previous_on_wrong_changes"] = float(
        (ranked[groups["changed"] & wrong, 0] == previous[groups["changed"] & wrong]).mean()
    )
    results["previous_action_oracle_top1"] = float((targets[previous >= 0] == previous[previous >= 0]).mean())
    results["by_training_frequency"] = {}
    for lower, upper in ((0, 64), (64, 256), (256, 1024), (1024, None)):
        frequency = train_counts[targets]
        mask = frequency >= lower
        if upper is not None:
            mask &= frequency < upper
        results["by_training_frequency"][f"{lower}:{upper}"] = summary(hit, mask)

    results["controls"] = {}
    for idx, name in enumerate(CONTROL_FIELDS):
        truth, guess = actual[:, idx], predicted[:, idx]
        active, predicted_active = truth != 0, guess != 0
        results["controls"][name] = {
            "active_n": int(active.sum()),
            "exact": float(fields_match[:, idx].mean()),
            "exact_when_active": float(fields_match[active, idx].mean()),
            "sign_when_active": float((np.sign(truth[active]) == np.sign(guess[active])).mean()),
            "active_precision": float(active[predicted_active].mean()),
            "mae": float(np.abs(truth - guess).mean()),
        }
    jump = CONTROL_FIELDS.index("jump")
    jump_onset = (previous >= 0) & (actual[:, jump] == 1) & (controls[previous, jump] == 0)
    results["jump_onset"] = {
        "n": int(jump_onset.sum()),
        "jump_recall": float((predicted[jump_onset, jump] == 1).mean()),
        "bin_top1": float(hit[jump_onset, 0].mean()),
    }

    first = 0
    counts = []
    aligned = {shift: [0, 0] for shift in shifts}
    for _, labels in episodes:
        stop = first + labels.size
        pred = ranked[first:stop, 0].reshape(-1, 2)
        if len(labels) > 24:
            center = labels[12:-12]
            for shift in shifts:
                shifted = pred[12 + shift:len(labels) - 12 + shift]
                aligned[shift][0] += int((center == shifted).sum())
                aligned[shift][1] += center.size
        counts.append((int(hit[first:stop, 0].sum()), labels.size))
        first = stop
    results["alignment_top1"] = {shift: value[0] / value[1] for shift, value in aligned.items()}
    counts = np.asarray(counts)
    results["episode_top1_counts"] = counts.tolist()
    rng = np.random.default_rng(19)
    bootstrap = counts[rng.integers(len(counts), size=(1500, len(counts)))].sum(axis=1)
    results["top1_episode_bootstrap_95"] = np.quantile(bootstrap[:, 0] / bootstrap[:, 1], [0.025, 0.975]).tolist()
    results["confidence"] = {}
    for cutoff in (0.3, 0.5, 0.7, 0.8, 0.9, 0.95):
        mask = confidence >= cutoff
        row = summary(hit, mask)
        row["coverage"] = float(mask.mean())
        row["mean_confidence"] = float(confidence[mask].mean()) if mask.any() else None
        row["control_accuracy"] = {
            field: float(fields_match[mask, CONTROL_FIELDS.index(field)].mean()) if mask.any() else None
            for field in ("jump", "boost")
        }
        row["added_fraction"] = float(added[targets[mask]].mean()) if mask.any() else None
        row["action_change_fraction"] = float(groups["changed"][mask].mean()) if mask.any() else None
        results["confidence"][str(cutoff)] = row
    ordered = np.argsort(-confidence, kind="stable")
    results["accuracy_at_fixed_coverage"] = {
        str(fraction): hit[ordered[:max(1, round(len(ordered) * fraction))]].mean(axis=0).tolist()
        for fraction in (0.01, 0.02, 0.05, 0.10, 0.20)
    }
    return results


def run_diagnostics():
    torch.set_num_threads(2)
    datasets = {
        "original_holdout": dataset(root / "coverage", report["validation_episodes"]),
        "native_nexto": dataset(output / "native-nexto"),
        "high_swap": dataset(output / "high-swap"),
    }
    checkpoints = {
        "eager_epoch20": root / "desktop-context15-width64-layers2" / "idm.pt",
        "compiled_snapshot": run / "idm.pt",
    }
    results = {}
    for name, path in checkpoints.items():
        checkpoint = torch.load(io.BytesIO(path.read_bytes()), map_location="cpu", weights_only=True)
        assert checkpoint["table_sha256"] == report["table_sha256"]
        before, after = checkpoint["before"], checkpoint["after"]
        model = InverseDynamics(before, after, checkpoint["width"], checkpoint["layers"])
        model.load_state_dict(checkpoint["model"])
        model.eval()
        scores = {}
        for cohort, (episodes, added) in datasets.items():
            scores[cohort] = evaluate(model, episodes, added, before, after)
            score = scores[cohort]
            print(
                f"{name}, epoch {checkpoint['epoch']}, {cohort}: {score['all']['n']:,} labels, "
                f"top-1/3/5 {score['all']['acc']}, loss {score['loss']:.3f}",
                flush=True,
            )
        results[name] = {"epoch": checkpoint["epoch"], "scores": scores}
    rng = np.random.default_rng(31)
    changes = {}
    for cohort in datasets:
        before_counts = np.asarray(results["eager_epoch20"]["scores"][cohort]["episode_top1_counts"])
        after_counts = np.asarray(results["compiled_snapshot"]["scores"][cohort]["episode_top1_counts"])
        assert np.array_equal(before_counts[:, 1], after_counts[:, 1])
        indices = rng.integers(len(before_counts), size=(1500, len(before_counts)))
        difference = after_counts[:, 0] - before_counts[:, 0]
        samples = difference[indices].sum(axis=1) / before_counts[indices, 1].sum(axis=1)
        changes[cohort] = {
            "top1_change": float(difference.sum() / before_counts[:, 1].sum()),
            "episode_bootstrap_95": np.quantile(samples, [0.025, 0.975]).tolist(),
        }
    results["paired_top1_changes"] = changes
    snapshot_epoch = results["compiled_snapshot"]["epoch"]
    (output / f"checkpoint_diagnostics_epoch{snapshot_epoch}.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    run_diagnostics()
