"""Matched 279-way classifiers for isolating physics, hidden state and data effects.

Run from the repository root after diagnostics.observability. These diagnostic
models do not change the production IDM. Only the labels/loss use all-tick flags.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from actions import CONTROL_FIELDS, N_CLASSES, read_table, table_fingerprint
from diagnostics.observability import EXTRA
from idm import (InverseDynamics, action_equivalence_masks, collection, equivalence_loss,
                 make_windows, viewpoints)

ROOT = Path("runs/observability")
TABLE = read_table(Path("actions_279.csv"))[1]
MASKS = action_equivalence_masks(TABLE)
FINGERPRINT = table_fingerprint(TABLE)
FPS = 15
FEATURES = 41
CONTEXT = 2
WIDTH = 128
EVENT_FEATURES = EXTRA.index("handbrake_ramp")


def features(states, kind):
    """One 41-wide token per interval and player. All variants see the same snapshots."""
    a, b = states[:-1, :, 9:25], states[1:, :, 9:25]
    d = b - a
    if kind == "raw":
        return np.pad(np.concatenate([a, d], axis=-1), ((0, 0), (0, 0), (0, 9)))
    v = a[..., 3:6] * 2300
    w = a[..., 6:9] * 5.5
    f, u = a[..., 9:12], a[..., 12:15]
    dv, dw = d[..., 3:6] * 2300, d[..., 6:9] * 5.5
    dp = d[..., :3] * 4096 - v / FPS
    gravity = np.array([0, 0, -650 / FPS], dtype=np.float32)
    frame = np.stack((f, np.cross(u, f), u), axis=-2)

    def project(x):
        return np.einsum("...ij,...j->...i", frame, x) if kind == "body" else x

    # Expose both the total velocity change and the small non-gravity
    # acceleration in free flight. Position residual captures acceleration timing.
    return np.concatenate([
        project(v) / 1800, project(w) / 4, project(dv) / 70, project(dw),
        project(dp) / 3, project(dv - gravity) / 12,
        project(d[..., 9:12]) * 8, project(d[..., 12:15]) * 8,
        project(b[..., 6:9] * 5.5) / 4,
        a[..., 2:3] * 4096 / 100, f[..., 2:3], u[..., 2:3],
        a[..., 15:], d[..., 15:] * 45, a[..., 15:] == 0, b[..., 15:] == 0,
        np.linalg.norm(v, axis=-1, keepdims=True) / 1800,
        project(dp * FPS - dv * 0.5625) / 5,
        project(dv) / 8,
    ], axis=-1).clip(-4, 4).astype(np.float32)


def episode(path, kind, hidden, *, rounding=None):
    with np.load(path) as ep:
        raw, labels = ep["states"], ep["labels"]
        if rounding is not None:
            for start in (9, 25):
                for offset, size, grid in zip((0, 3, 6, 9, 15), (3, 3, 3, 6, 1), rounding, strict=True):
                    if grid > 0:
                        part = raw[:, start + offset:start + offset + size]
                        part[:] = (part / grid).round() * grid
        states = viewpoints(raw)
        ground = ep["grounded_throughout"] & (TABLE[labels, 5] == 0) if "grounded_throughout" in ep else None
        empty = ep["empty_boost_throughout"] if "empty_boost_throughout" in ep else None
        flags = (ground.astype(int) + 2 * empty) if ground is not None and empty is not None else None
        extra = np.zeros((*labels.shape, len(EXTRA) + EVENT_FEATURES), dtype=np.float32)
        if hidden != "none":
            sim = ep["extra"].clip(-3, 3)
            # No previous button values. No post-step actuator ramp/timer, torque
            # or last_controls. The optional endpoint arm adds contact/events.
            extra[..., :len(EXTRA)] = sim[:-1]
            if hidden == "events":
                extra[..., len(EXTRA):] = sim[1:, :, :EVENT_FEATURES]
    tokens = features(states, kind)
    assert tokens.shape == (*labels.shape, FEATURES)
    padded = np.pad(tokens, ((CONTEXT, CONTEXT), (0, 0), (0, 0)))
    parts = [padded[i:i + len(labels)] for i in range(2 * CONTEXT + 1)]
    x = np.concatenate([*parts, extra], axis=-1).reshape(labels.size, -1)
    return x, labels.ravel().astype(np.int64), flags.ravel() if flags is not None else None


def load(paths, kind="body", hidden="none", *, rounding=None):
    xs, ys, flags = zip(*(episode(path, kind, hidden, rounding=rounding) for path in paths))
    return (torch.from_numpy(np.concatenate(xs)), torch.from_numpy(np.concatenate(ys)),
            torch.from_numpy(np.concatenate(flags)) if all(f is not None for f in flags) else None)


def score(logits, y, flags, native):
    ids = logits.topk(5, dim=1).indices.numpy()
    y, flags = y.numpy(), flags.numpy()
    exact = ids == y[:, None]
    allowed = MASKS[flags[:, None], y[:, None], ids]
    ground = (flags & 1) != 0
    empty = (flags & 2) != 0
    original = np.isin(y, native)
    diff = TABLE[y] != TABLE[ids[:, 0]]
    diff[ground, 2:5] = False
    diff[empty, 6] = False
    assert np.array_equal(diff.any(1), ~allowed[:, 0])
    parts = dict(all=y >= 0, nexto=original, added=~original, ground=ground, other=~ground,
                 jump=TABLE[y, 5] > 0, fuel=~empty, empty=empty, ground_added=ground & ~original,
                 ground_nexto=ground & original, other_added=~ground & ~original, other_nexto=~ground & original)
    result = {}
    for key, ix in parts.items():
        if not ix.any():
            continue
        row = dict(n=int(ix.sum()), wrong=int(diff[ix].any(1).sum()))
        for field, hits in (("exact", exact), ("compatible", allowed)):
            row[field] = [float(hits[ix, :k].any(1).mean()) for k in (1, 3, 5)]
        for field, which in (("misses", ix), ("only", ix & (diff.sum(1) == 1))):
            row[field] = dict(zip(CONTROL_FIELDS, diff[which].sum(0).tolist()))
        result[key] = row
    return result


def build(width):
    inputs = FEATURES * (2 * CONTEXT + 1) + len(EXTRA) + EVENT_FEATURES
    return nn.Sequential(nn.Linear(inputs, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
                         nn.Linear(width, width), nn.SiLU(), nn.Linear(width, N_CLASSES))


def train(data, width, epochs, balance, grouped, seed, rounded_x=None):
    x, y, flags = data
    torch.manual_seed(seed)
    model = build(width)
    opt = torch.optim.AdamW(model.parameters(), lr=.002)
    weights = y.bincount(minlength=N_CLASSES).float().clamp(min=1).pow(-balance)
    if grouped and flags is None:
        raise ValueError("Both all-tick flags required for grouped training")
    mask = torch.from_numpy(MASKS)
    rng = torch.Generator().manual_seed(seed)
    augment_rng = torch.Generator().manual_seed(seed + 1)
    for _ in range(epochs):
        for i in torch.randperm(len(x), generator=rng).split(256):
            batch = x[i]
            if rounded_x is not None:
                use_rounded = torch.rand(len(i), generator=augment_rng) < .5
                batch[use_rounded] = rounded_x[i[use_rounded]]
            z = model(batch)
            if grouped:
                loss = equivalence_loss(z, y[i], mask[flags[i], y[i]], weights)
            else:
                loss = nn.functional.cross_entropy(z, y[i], weight=weights)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return model.eval()


@torch.inference_mode()
def reference(name, meta, paths):
    ck = torch.load(Path("runs") / name / "idm.pt", map_location="cpu", weights_only=True)
    assert ck["table_sha256"] == FINGERPRINT and ck["ticks_per_decision"] == 8
    model = InverseDynamics(ck["before"], ck["after"], ck.get("width", 64), ck.get("layers", 2))
    model.load_state_dict(ck["model"])
    model.eval()
    dataset = make_windows(paths, meta, ck["before"], ck["after"], TABLE, include_empty_boost=True)
    loader = torch.utils.data.DataLoader(dataset, batch_size=512)
    z, y, flags = zip(*[(model(s, p), y, g.long() + 2 * e.long()) for s, p, y, g, e in loader])
    return torch.cat(z), torch.cat(y), torch.cat(flags)


def collection_paths(directory):
    meta, paths = collection(directory)
    assert meta["table_sha256"] == FINGERPRINT and meta["ticks_per_decision"] == 8
    if "extra_fields" in meta:
        assert meta["extra_fields"] == list(EXTRA)
    return meta, paths


def split():
    meta, paths = collection_paths(ROOT / "swap45")
    order = np.random.default_rng(11).permutation(len(paths))
    valid = [paths[i] for i in order[:22]]
    training = [paths[i] for i in order[22:]]
    return meta, training, valid


def experiment(output, mode, seed):
    torch.set_num_threads(2)
    meta, training, valid = split()
    output.mkdir(parents=True, exist_ok=False)
    native = meta["nexto_to_bin"]
    scores = {}

    def save(name, details, z, y, flags):
        metrics = score(z, y, flags, native)
        scores[name] = dict(**details, scores=metrics)
        print(name, len(y), *(f"{key} {metrics[key]['exact'][0]:.2%}/{metrics[key]['compatible'][0]:.2%}"
                             for key in ("all", "ground", "other", "added") if key in metrics), flush=True)
        (output / "results.json").write_text(json.dumps(scores, indent=2) + "\n")

    def run(name, *, kind="body", hidden="none", width=WIDTH, balance=0, grouped=False,
            paths=training, epochs=15, extra_tests=False, augment=False):
        data = load(paths, kind, hidden)
        grid = (1, 0, 0, 0, 0)
        rounded_x = load(paths, kind, hidden, rounding=grid)[0] if augment else None
        model = train(data, width, epochs, balance, grouped, seed, rounded_x)
        details = dict(kind=kind, hidden=hidden, parameters=sum(p.numel() for p in model.parameters()),
                       width=width, epochs=epochs, balance=balance, grouped=grouped, seed=seed,
                       labels=len(data[0]), episodes=len(paths), augment=augment)
        torch.save(dict(model=model.state_dict(), **details, fingerprint=FINGERPRINT), output / f"{name}.pt")
        tests = {"": valid}
        if extra_tests:
            for category in ("native", "swap20"):
                tests["_" + category] = collection_paths(ROOT / category)[1]
            previous = Path("runs/empty-boost-probe/comparison.json")
            if previous.exists():
                tests["_previous"] = [previous.parent / item for item in
                                      json.loads(previous.read_text())["validation_episodes"]]
        with torch.inference_mode():
            for suffix, test_paths in tests.items():
                x, y, flags = load(test_paths, kind, hidden)
                z = torch.cat([model(batch) for batch in x.split(512)])
                save(name + suffix, details, z, y, flags)
            if mode == "precision":
                x, y, flags = load(valid, kind, hidden, rounding=grid)
                save(name + "_rounded", details, model(x), y, flags)

    if mode == "inputs":
        run("raw", kind="raw")
        run("scaled", kind="scaled")
        run("body", extra_tests=True)
        run("initial", hidden="initial")
        run("events", hidden="events")
        run("weighted", balance=.5)
        run("grouped", grouped=True)
        run("small", width=56)
        run("wide", width=256)
    elif mode == "precision":
        run("clean")
        run("augmented", augment=True)
    elif mode == "data":
        extra = collection_paths(Path("runs/balanced-collection"))[1]
        run("base", extra_tests=True)
        run("more", paths=training + extra[:180], extra_tests=True)
        run("long", epochs=45, extra_tests=True)
        run("all45", paths=training + extra, extra_tests=True)
    elif mode == "mix":
        # Reuse the original Mac training episodes, including its holdout exclusion.
        _, primary = collection_paths(Path("runs/coverage"))
        order = np.random.default_rng(11).permutation(len(primary))
        low = [primary[i] for i in order[round(.2 * len(primary)):]]
        for extra in ("expanded-collection", "tenfold-collection"):
            low.extend(collection_paths(Path("runs") / extra)[1])
        high = collection_paths(Path("runs/balanced-collection"))[1]
        run("low", paths=low, extra_tests=True)
        run("high", paths=high[:len(low)], extra_tests=True)
        run("mixed", paths=low + high, extra_tests=True)
    elif mode == "reference":
        for name in ("boost-probe-ground-and-empty", "tenfold-training"):
            for category, paths in [("swap45", valid)] + [
                (key, collection_paths(ROOT / key)[1]) for key in ("native", "swap20")
            ]:
                save(name + "_" + category, {}, *reference(name, meta, paths))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("inputs", "data", "reference", "mix", "precision"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", default=11, type=int)
    args = parser.parse_args()
    experiment(args.output, args.mode, args.seed)
