"""Replay alternate controls from exact RocketSim arena snapshots."""

from collections import Counter
from pathlib import Path
import argparse
import io
import json
import random

import numpy as np
import RocketSim as rs
import torch
from torch.utils.data import DataLoader

from actions import ActionSpace, CONTROL_FIELDS, N_CLASSES
from idm import InverseDynamics, Windows, viewpoints
from simulation import Nexto, RocketSimEngine, TICKS_PER_DECISION, pack_state, reset, step

out = Path("runs/diagnostics")
checkpoint_path = Path("runs/desktop-context15-width64-layers2-100ep-compiled/idm.pt")
numeric_tolerance = np.array(
    [0.002] * 3 + [0.01] * 3 + [0.0001] * 3
    + ([0.002] * 3 + [0.01] * 3 + [0.0001] * 3 + [0.00005] * 6 + [0.0001]) * 2
)
near_tolerance = np.array(
    [5] * 3 + [20] * 3 + [0.15] * 3
    + ([5] * 3 + [20] * 3 + [0.15] * 3 + [0.01745] * 6 + [1]) * 2
)


def ordered_cars(arena):
    return sorted(arena.get_cars(), key=lambda car: car.team)


def arena_features(arena, cars):
    ball = arena.ball.get_state()
    features = [ball.pos.as_numpy(), ball.vel.as_numpy(), ball.ang_vel.as_numpy()]
    for car in cars:
        state = car.get_state()
        features.extend((
            state.pos.as_numpy(), state.vel.as_numpy(), state.ang_vel.as_numpy(),
            car.get_forward_dir().as_numpy(), car.get_up_dir().as_numpy(), [state.boost],
        ))
    return np.concatenate(features, dtype=np.float32)


def native_controls(rows):
    output = []
    for row in rows:
        controls = rs.CarControls()
        for index, field in enumerate(CONTROL_FIELDS):
            setattr(controls, field, bool(row[index]) if index >= 5 else float(row[index]))
        output.append(controls)
    return output


def replay(arena, bins, table):
    cars = ordered_cars(arena)
    observations = []
    for actions in bins:
        controls = native_controls(table[actions])
        for _ in range(TICKS_PER_DECISION):
            for car, control in zip(cars, controls, strict=True):
                car.set_controls(control)
            arena.step(1)
        observations.append(arena_features(arena, cars))
    return np.asarray(observations)


@torch.inference_mode()
def predictions(model, features, labels, before, after):
    loader = DataLoader(Windows([(viewpoints(features), labels)], before, after), batch_size=256)
    predicted, confidence = [], []
    for states, padding, _ in loader:
        logits = model(states, padding)
        best = logits.max(dim=1)
        predicted.append(best.indices.numpy())
        confidence.append((best.values - logits.logsumexp(dim=1)).exp().numpy())
    return np.concatenate(predicted).reshape(-1, 2), np.concatenate(confidence).reshape(-1, 2)


def sample_episode(engine, bot, space, explore, rng, counts, phase):
    state = reset(engine)
    features = [pack_state(state)]
    labels, anchors = [], {}
    previous = np.zeros((2, 8), dtype=np.float32)
    for decision in range(300):
        if decision % 17 == phase:
            anchors[decision] = engine._arena.clone()
        proposal = bot.decide(state, previous, beta=0.65)
        label = space.sample(proposal, explore, rng, counts)
        controls = space.controls[label]
        state = step(engine, controls)
        features.append(pack_state(state))
        labels.append(label)
        np.add.at(counts, label, 1)
        previous = controls
        if state.goal_scored:
            break
    return np.asarray(features), np.asarray(labels), anchors


def audit_episode(model, space, features, labels, anchors, before, after):
    guesses, confidence = predictions(model, features, labels, before, after)
    for decision, anchor in anchors.items():
        if decision + after >= len(labels):
            continue
        bins = labels[decision:decision + after + 1]
        expected = features[decision + 1:decision + after + 2]
        recorded = replay(anchor.clone(), bins, space.controls)
        repeated = replay(anchor.clone(), bins, space.controls)
        if not np.all(np.abs(recorded - repeated) <= numeric_tolerance):
            raise RuntimeError("Repeated reference branches diverged")
        reference_error = np.abs(expected - recorded)
        reference_valid = np.all(reference_error <= near_tolerance, axis=1)
        for player, car in enumerate(ordered_cars(anchor)):
            truth, guess = bins[0, player], guesses[decision, player]
            result = {
                "truth": int(truth),
                "guess": int(guess),
                "confidence": float(confidence[decision, player]),
                "grounded": bool(car.get_state().is_on_ground),
                "reference_valid_1": bool(reference_valid[0]),
                "reference_valid_context": bool(reference_valid.all()),
                "reference_max_tolerance_ratio": float((reference_error / near_tolerance).max()),
            }
            if truth != guess and reference_valid[0]:
                alternative = bins.copy()
                alternative[0, player] = guess
                predicted = replay(anchor.clone(), alternative, space.controls)
                delta = np.abs(predicted - recorded)
                result.update({
                    "numerical_1": bool(np.all(delta[0] <= numeric_tolerance)),
                    "numerical_context": bool(np.all(delta <= numeric_tolerance)),
                    "near_1": bool(np.all(delta[0] <= near_tolerance)),
                    "near_context": bool(np.all(delta <= near_tolerance)),
                    "target_max_position_delta_1": float(delta[0, 9 + 16 * player:12 + 16 * player].max()),
                })
            yield result


def summarize(samples):
    wrong = [sample for sample in samples if sample["truth"] != sample["guess"]]
    valid_one = [sample for sample in wrong if sample["reference_valid_1"]]
    valid_context = [sample for sample in wrong if sample["reference_valid_context"]]
    return {
        "total": len(samples),
        "wrong": len(wrong),
        "wrong_valid_first_transition": len(valid_one),
        "wrong_valid_full_context": len(valid_context),
        "numerical_1": sum(sample["numerical_1"] for sample in valid_one),
        "numerical_context": sum(sample["numerical_context"] for sample in valid_context),
        "near_1": sum(sample["near_1"] for sample in valid_one),
        "near_context": sum(sample["near_context"] for sample in valid_context),
        "most_common_verified_errors": Counter(
            (sample["truth"], sample["guess"]) for sample in valid_context
        ).most_common(8),
        "most_common_numerical_aliases": Counter(
            (sample["truth"], sample["guess"]) for sample in valid_context if sample["numerical_context"]
        ).most_common(8),
    }


def run(episodes):
    checkpoint = torch.load(io.BytesIO(checkpoint_path.read_bytes()), map_location="cpu", weights_only=True)
    before, after = checkpoint["before"], checkpoint["after"]
    model = InverseDynamics(before, after, checkpoint["width"], checkpoint["layers"])
    model.load_state_dict(checkpoint["model"])
    model.eval()
    bot = Nexto(Path(".local/nexto"))
    space = ActionSpace.load(Path("actions_279.csv"), Path("substitutions.json"), bot.table)
    assert checkpoint["table_sha256"] == space.fingerprint
    engine = RocketSimEngine(rlbot_delay=False)
    results = {
        "epoch": checkpoint["epoch"],
        "episodes_per_cohort": episodes,
        "reference_screen": "Live trajectory and repeated cloned trajectory match within near tolerances",
        "numeric_tolerance_per_feature": numeric_tolerance.tolist(),
        "near_tolerance_per_feature": near_tolerance.tolist(),
        "cohorts": {},
    }
    try:
        for name, explore, seed in (("native", 0.0, 201), ("high_swap", 0.45, 203)):
            random.seed(seed)
            torch.manual_seed(seed)
            rng = np.random.default_rng(seed)
            phase_rng = np.random.default_rng(seed + 1)
            counts = np.zeros(N_CLASSES, dtype=np.int64)
            samples = []
            for _ in range(episodes):
                features, labels, anchors = sample_episode(
                    engine, bot, space, explore, rng, counts, phase_rng.integers(17)
                )
                samples.extend(audit_episode(model, space, features, labels, anchors, before, after))
            results["cohorts"][name] = {
                "all": summarize(samples),
                "grounded": summarize([sample for sample in samples if sample["grounded"]]),
                "airborne": summarize([sample for sample in samples if not sample["grounded"]]),
                "max_reference_tolerance_ratio": max(sample["reference_max_tolerance_ratio"] for sample in samples),
            }
            print(name, json.dumps(results["cohorts"][name]["all"]), flush=True)
    finally:
        engine.close()
    (out / "counterfactual_diagnostics.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=32)
    run(parser.parse_args().episodes)
