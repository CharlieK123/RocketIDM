"""Measure IDM accuracy on held-out transitions with a single compatible action."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from multiprocessing import get_context
from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from actions import ActionSpace, N_CLASSES
from diagnostics.counterfactual_diagnostics import (
    arena_features, native_controls, near_tolerance, numeric_tolerance, ordered_cars, sample_episode,
)
from idm import InverseDynamics, Windows, viewpoints
from simulation import Nexto, RocketSimEngine, TICKS_PER_DECISION

AXIS_WEIGHTS = np.array([1, 1, 1, 1, 1, 4, 3, 2])


def branch(anchor, controls):
    arena = anchor.clone()
    cars = ordered_cars(arena)
    states = []
    for _ in range(TICKS_PER_DECISION):
        for car, action in zip(cars, controls, strict=True):
            car.set_controls(action)
        arena.step(1)
        states.append(arena_features(arena, cars))
    return np.stack(states)


def alternatives(anchor, reference, labels, player, controls, order):
    inputs = [controls[label] for label in labels]
    near_match = False
    endpoint_match = False
    checked = 0
    for alternate in order[labels[player]]:
        inputs[player] = controls[alternate]
        error = np.abs(branch(anchor, inputs) - reference)
        checked += 1
        near_match |= bool(np.all(error[-1] <= near_tolerance))
        if np.all(error[-1] <= numeric_tolerance):
            endpoint_match = True
            if np.all(error <= numeric_tolerance):
                return False, False, False, checked
    return not endpoint_match, not near_match, True, checked


def sample_holdout(args, indices):
    bot = Nexto(args.nexto_dir)
    space = ActionSpace.load(Path("actions_279.csv"), Path("substitutions.json"), bot.table)
    controls = native_controls(space.controls)
    order = []
    for label, row in enumerate(space.controls):
        distances = np.abs(space.controls - row) @ AXIS_WEIGHTS
        ranked = np.argsort(distances, kind="stable")
        order.append(ranked[ranked != label])
    engine = RocketSimEngine(rlbot_delay=False)
    try:
        output = []
        for episode in indices:
            seed = args.seed + episode
            random.seed(seed)
            torch.manual_seed(seed)
            rng, picker = np.random.default_rng(seed), np.random.default_rng(seed + 10_000)
            counts = np.zeros(N_CLASSES, dtype=np.int64)
            states, labels, anchors = sample_episode(
                engine, bot, space, args.explore, rng, counts, picker.integers(17),
            )
            decisions = sorted(picker.choice(list(anchors), min(len(anchors), args.anchors), replace=False))
            records = []
            rejected = 0
            for decision in decisions:
                anchor = anchors[decision]
                labels_at_t = labels[decision]
                baseline_controls = [controls[label] for label in labels_at_t]
                reference = branch(anchor, baseline_controls)
                repeated = branch(anchor, baseline_controls)
                if (not np.all(np.abs(reference[-1] - states[decision + 1]) <= near_tolerance)
                        or not np.all(np.abs(reference - repeated) <= numeric_tolerance)):
                    rejected += 1
                    continue
                for player, car in enumerate(ordered_cars(anchor)):
                    end, near, ticks, checked = alternatives(
                        anchor, reference, labels_at_t, player, controls, order,
                    )
                    records.append((decision, player, end, near, ticks, car.get_state().is_on_ground, checked))
            print(f"Episode {episode + 1}/{args.episodes} | {len(records)} screened | "
                  f"{sum(row[2] for row in records)} unique at 15 Hz", flush=True)
            output.append((episode, states, labels, np.asarray(records, dtype=np.int64).reshape(-1, 7), rejected))
        return space.fingerprint, space.added.tolist(), output
    finally:
        engine.close()


def train_eval(model_path, episodes, fingerprint, added):
    weights = torch.load(model_path, map_location="cpu", weights_only=True)
    if weights["table_sha256"] != fingerprint or weights["ticks_per_decision"] != TICKS_PER_DECISION:
        raise ValueError(f"Incompatible action table or tick rate in {model_path}")
    before, after = weights["before"], weights["after"]
    model = InverseDynamics(before, after, weights.get("width", 64), weights.get("layers", 2))
    model.load_state_dict(weights["model"])
    model.eval()
    groups = {name: [] for name in (
        "all", "unique_15hz", "ambiguous_15hz", "unique_15hz_near_tolerance",
        "unique_120hz", "ambiguous_120hz", "distinguished_by_intermediate_ticks",
        "unique_15hz_nexto_label", "unique_15hz_added_label",
    )}
    with torch.inference_mode():
        for _, states, labels, records, _ in episodes:
            if not len(records):
                continue
            dataset = Windows([(viewpoints(states), labels)], before, after)
            rows = Subset(dataset, (2 * records[:, 0] + records[:, 1]).tolist())
            states, padding, truth = next(iter(DataLoader(rows, batch_size=len(rows))))
            predictions = model(states, padding).topk(5, dim=-1).indices
            match = (predictions == truth[:, None]).numpy()
            hits = np.stack((match[:, 0], match[:, :3].any(axis=1), match.any(axis=1)), axis=1)
            end, near, ticks = records[:, 2:5].T.astype(bool)
            is_added = np.isin(truth.numpy(), added)
            selections = (
                np.ones(len(rows), dtype=bool), end, ~end, near, ticks, ~ticks, ticks & ~end,
                end & ~is_added, end & is_added,
            )
            for group, mask in zip(groups, selections, strict=True):
                groups[group].append(hits[mask])
    metrics = {}
    for group, values in groups.items():
        hits = np.concatenate(values)
        metrics[group] = {
            "samples": len(hits),
            "correct_top1_top3_top5": hits.sum(axis=0).tolist(),
            "accuracy_top1_top3_top5": hits.mean(axis=0).tolist() if len(hits) else None,
        }
    return {"parameters": sum(parameter.numel() for parameter in model.parameters()),
            "context_before": before, "context_after": after, "scores": metrics}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nexto-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, action="append", required=True)
    parser.add_argument("--episodes", type=int, default=24)
    parser.add_argument("--anchors", type=int, default=6)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=500)
    parser.add_argument("--explore", type=float, default=0.45)
    args = parser.parse_args()
    if min(args.episodes, args.anchors, args.workers) < 1 or not 0 <= args.explore <= 1:
        parser.error("Episode, anchor and worker counts must be positive and exploration must be in [0, 1]")
    for checkpoint in args.checkpoint:
        if not checkpoint.is_file():
            parser.error(f"Checkpoint missing at {checkpoint}")
    args.output.mkdir(parents=True, exist_ok=False)
    results = []
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
        jobs = [pool.submit(sample_holdout, args, range(i, args.episodes, args.workers))
                for i in range(min(args.episodes, args.workers))]
        for job in as_completed(jobs):
            results.append(job.result())
    fingerprint, added, _ = results[0]
    if any(saved[0] != fingerprint for saved in results):
        raise ValueError("Workers used different action tables")
    episodes = sorted(row for _, _, batch in results for row in batch)
    for i, states, labels, records, _ in episodes:
        np.savez_compressed(args.output / f"episode-{i:05}.npz", states=states, labels=labels, records=records)
    records = np.concatenate([row[3] for row in episodes])
    if not len(records):
        raise ValueError("No counterfactual transitions passed the replay checks")
    torch.set_num_threads(2)
    report = {
        "table_sha256": fingerprint,
        "holdout_episodes": args.episodes,
        "holdout_seed": args.seed,
        "exploration_probability": args.explore,
        "rejected_anchors": sum(row[4] for row in episodes),
        "record_columns": ["decision", "player", "unique_at_15hz", "unique_with_near_tolerance_at_15hz",
                           "unique_at_120hz", "grounded_at_start", "alternates_checked"],
        "checked_alternatives": int(records[:, 6].sum()),
        "models": {str(path): train_eval(path, episodes, fingerprint, added) for path in args.checkpoint},
    }
    (args.output / "evaluation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
