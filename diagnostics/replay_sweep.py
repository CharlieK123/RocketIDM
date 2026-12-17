"""Compare every bin in paired RocketSim branches at sampled 15 Hz decisions."""
import argparse
import json
from pathlib import Path
import random

import numpy as np
import torch

from actions import ActionSpace, N_CLASSES
from diagnostics.accuracy import FINGERPRINT, MASKS, ROOT, TABLE, build, load
from diagnostics.counterfactual_diagnostics import (arena_features, native_controls, near_tolerance,
                                                    numeric_tolerance, ordered_cars, replay)
from diagnostics.observability import RecordActor, rollout
from diagnostics.policy_ambiguity import distribution
from simulation import Nexto, RocketSimEngine, TICKS_PER_DECISION


def endpoints(anchor, scratch, controls, labels, player):
    # Reusing cars leaves wheel history behind. Recreate both cars on every
    # branch, copy all pad and ball states and screen against fresh deep clones.
    sources = [(c.team, c.get_config(), c.get_state()) for c in ordered_cars(anchor)]
    ball = anchor.ball.get_state()
    pads = [pad.get_state() for pad in anchor.get_boost_pads()]
    destinations = scratch.get_boost_pads()
    rows = []
    for alt in range(N_CLASSES):
        for car in scratch.get_cars():
            scratch.remove_car(car)
        cars = []
        for i, (team, config, state) in enumerate(sources):
            car = scratch.add_car(team, config)
            car.set_state(state)
            car.set_controls(controls[alt if i == player else labels[i]])
            cars.append(car)
        scratch.ball.set_state(ball)
        for target, source in zip(destinations, pads, strict=True):
            target.set_state(source)
        scratch.step(TICKS_PER_DECISION)
        rows.append(arena_features(scratch, cars))
    return np.stack(rows)


def summarize(rows):
    names = ("ground", "added", "exact", "compatible", "same_physics", "unique", "fits",
             "mode_correct", "mode_mass", "rule_mass", "no_fuel", "rule_failures", "prior_entropy")
    data = dict(zip(names, np.asarray(rows).T, strict=True))
    result = {}
    for name, ix in dict(all=data["fits"] > 0, ground=data["ground"] == 1, other=data["ground"] == 0,
                         nexto=data["added"] == 0, added=data["added"] == 1,
                         unique=data["unique"] == 1, multiple=data["unique"] == 0,
                         residual=data["compatible"] == 0).items():
        if ix.any():
            result[name] = dict(n=int(ix.sum()), **{k: float(v[ix].mean()) for k, v in data.items()},
                                median_fits=float(np.median(data["fits"][ix])))
    return result


@torch.inference_mode()
def sweep(args):
    out = args.output
    out.mkdir(exist_ok=False, parents=True)
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    assert ck["kind"] == "body" and ck["hidden"] == "none" and ck["fingerprint"] == FINGERPRINT
    model = build(ck["width"])
    model.load_state_dict(ck["model"])
    model.eval()
    bot = Nexto(args.nexto_dir)
    bot.actor = RecordActor(bot.actor)
    space = ActionSpace.load(Path("actions_279.csv"), Path("substitutions.json"), bot.table)
    controls = native_controls(TABLE)
    engine = RocketSimEngine(rlbot_delay=False)
    scratch = engine._arena.clone()
    counts = np.zeros(N_CLASSES, dtype=np.int64)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    picker = np.random.default_rng(args.seed + 100)
    records, rejected = [], dict(live=0, clone=0, alternative=0, repeated=0)
    # Capture full, pre-action snapshots without advancing the policy or action sampler.
    try:
        for i in range(args.episodes):
            anchors = {}
            phase = picker.integers(24)

            def capture(t, arena):
                if t % 24 == phase:
                    anchors[t] = arena.clone()

            initial_counts = counts.copy()
            data = rollout(engine, bot, space, args.explore, rng, counts, picker.integers(16), 0,
                           capture=capture)
            path = out / f"episode-{i:05}.npz"
            np.savez_compressed(path, **data)
            x, y, flags = load([path])
            pred = model(x).argmax(1).numpy().reshape(-1, 2)
            labels = data["labels"]
            np.testing.assert_array_equal(y.numpy(), labels.ravel())
            hist = np.zeros((len(labels), N_CLASSES), dtype=np.int64)
            np.add.at(hist, (np.arange(len(labels))[:, None], labels), 1)
            prob = distribution(np.asarray(data["proposal_probs"]), initial_counts + hist.cumsum(0) - hist,
                                space, args.explore)
            for t, anchor in anchors.items():
                reference = replay(anchor.clone(), labels[t:t + 1], TABLE)[0]
                if not np.all(np.abs(reference - data["states"][t + 1]) <= near_tolerance):
                    rejected["live"] += 2
                    continue
                if not np.all(np.abs(reference - replay(anchor.clone(), labels[t:t + 1], TABLE)[0])
                              <= numeric_tolerance):
                    rejected["repeated"] += 2
                    continue
                for p in range(2):
                    y_true, guess = labels[t, p], pred[t, p]
                    ends = endpoints(anchor, scratch, controls, labels[t], p)
                    fit = np.all(np.abs(ends - reference) <= numeric_tolerance, axis=1)
                    if not fit[y_true]:
                        rejected["clone"] += 1
                        continue
                    alt = labels[t:t + 1].copy()
                    alt[0, p] = guess if guess != y_true else picker.integers(N_CLASSES)
                    check = replay(anchor.clone(), alt, TABLE)[0]
                    if not np.all(np.abs(check - ends[alt[0, p]]) <= numeric_tolerance):
                        rejected["alternative"] += 1
                        continue
                    condition = int(flags[2*t + p])
                    group = MASKS[condition, y_true]
                    prior = prob[t, p]
                    post = fit * prior
                    post /= post.sum()
                    informed = group * prior
                    records.append([bool(condition & 1), y_true in space.added, y_true == guess,
                                    group[guess], fit[guess], int(fit.sum()) == 1, int(fit.sum()),
                                    post.argmax() == y_true, post.max(), informed.max() / informed.sum(),
                                    bool(condition & 2), np.any(group & ~fit),
                                    -np.sum(post * np.log(np.maximum(post, 1e-100)))])
            print(i + 1, len(records), "screened", rejected, flush=True)
            if records:
                report = dict(checkpoint=str(args.checkpoint), explore=args.explore, seed=args.seed,
                              episodes=i + 1, rejected=rejected, scores=summarize(records))
                (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    finally:
        engine.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nexto-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "mix/mixed.pt")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2011)
    parser.add_argument("--explore", type=float, default=.45)
    parser.add_argument("--episodes", type=int, default=24)
    sweep(parser.parse_args())
