"""Re-score saved diagnostic weights, stress input precision and audit label sampling."""
import json
from pathlib import Path

import numpy as np
import torch

from actions import ActionSpace, N_CLASSES
from diagnostics.accuracy import (FINGERPRINT, MASKS, ROOT, TABLE, build, collection_paths, load,
                                  score, split)
from rlgym.rocket_league.action_parsers import LookupTableAction


def restore(name):
    ck = torch.load(ROOT / "mix" / f"{name}.pt", map_location="cpu", weights_only=True)
    assert ck["kind"] == "body" and ck["hidden"] == "none" and ck["fingerprint"] == FINGERPRINT
    model = build(ck["width"])
    model.load_state_dict(ck["model"])
    return model.eval()


def audit(directory, space):
    meta, paths = collection_paths(directory)
    assert meta["nexto_to_bin"] == space.nexto_to_bin.tolist()
    rng = np.random.default_rng(meta["seed"])
    counts = np.zeros(N_CLASSES, dtype=np.int64)
    eligible = np.array([len(v) > 0 for v in space.substitutes])
    n_eligible = 0
    for path in paths:
        with np.load(path) as ep:
            assert np.all(np.diff(ep["ticks"]) == 8) and len(ep["states"]) == len(ep["labels"]) + 1
            proposals, labels = ep["proposals"], ep["labels"]
            n_eligible += int(eligible[proposals].sum())
            for proposed, y in zip(proposals, labels, strict=True):
                sampled = space.sample(proposed, meta["exploration_probability"], rng, counts)
                if not np.array_equal(sampled, y):
                    raise ValueError(f"Could not reproduce executed label in {path}")
                np.add.at(counts, y, 1)
    np.testing.assert_array_equal(counts, meta["bin_counts"])
    added = counts[space.added]
    return dict(labels=int(counts.sum()), eligible=n_eligible, swaps=int(added.sum()),
                covered=int((added > 0).sum()), added_min_median_max=np.percentile(added, [0, 50, 100]).tolist())


def unique(model):
    folder = Path("runs/unique-fit-holdout")
    meta = json.loads((folder / "evaluation.json").read_text())
    assert meta["table_sha256"] == FINGERPRINT
    hits, single = [], []
    for path in sorted(folder.glob("episode-*.npz")):
        x, y, _ = load([path])
        with np.load(path) as ep:
            records = ep["records"]
        ix = records[:, 0] * 2 + records[:, 1]
        hits.extend((model(x[ix]).argmax(1) == y[ix]).tolist())
        single.extend(records[:, 2].tolist())
    hits, single = np.array(hits), np.array(single, bool)
    return {key: [int(hits[which].sum()), int(which.sum())] for key, which in
            (("all", single | ~single), ("single", single), ("multiple", ~single))}


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    space = ActionSpace.load(Path("actions_279.csv"), Path("substitutions.json"), LookupTableAction.make_lookup_table())
    meta, train, valid = split()
    assert not set(train).intersection(valid)
    result = {"validation": [p.name for p in valid], "sampling": {}, "rounding": {}}
    directories = [ROOT / key for key in ("swap45", "swap20", "native")]
    directories += [Path("runs") / key for key in
                    ("coverage", "expanded-collection", "tenfold-collection", "balanced-collection")]
    for directory in directories:
        result["sampling"][directory.name] = audit(directory, space)
    result["unique_holdout"] = {name: unique(restore(name)) for name in ("low", "mixed")}
    model = restore("mixed")
    for key, grid in dict(clean=None, position_tenth=(.1, 0, 0, 0, 0), position_unit=(1, 0, 0, 0, 0),
                          velocity_unit=(0, 1, 0, 0, 0), boost_unit=(0, 0, 0, 0, 1),
                          combined=(1, 1, .001, .001, 1)).items():
        x, y, flags = load(valid, rounding=grid)
        z = torch.cat([model(block) for block in x.split(512)])
        metrics = score(z, y, flags, meta["nexto_to_bin"])
        row = metrics["all"]
        result["rounding"][key] = dict(grid=grid, exact=row["exact"][0], compatible=row["compatible"][0])
        if grid is None:
            saved = json.loads((ROOT / "mix/results.json").read_text())["mixed"]["scores"]
            for group in saved:
                for metric in ("compatible", "exact"):
                    np.testing.assert_allclose(metrics[group][metric], saved[group][metric], atol=1e-6)
            # Resampling whole episodes preserves both players and time correlations.
            per_episode = []
            for path in valid:
                xx, yy, ff = load([path])
                pred = model(xx).argmax(1).numpy()
                per_episode.append([len(yy), int((yy.numpy() == pred).sum()),
                                    int(MASKS[ff.numpy(), yy.numpy(), pred].sum())])
            samples = np.random.default_rng(11).integers(len(per_episode), size=(5000, len(per_episode)))
            boot = np.array(per_episode)[samples].sum(axis=1)
            result["episode_bootstrap_95pct_exact_compatible"] = np.percentile(
                boot[:, 1:] / boot[:, :1], [2.5, 97.5], axis=0).tolist()
    (ROOT / "checks.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
