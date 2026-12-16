"""Measure IDM action accuracy by observed maneuver on held-out RocketSim matches."""

from dataclasses import dataclass
from itertools import count
from pathlib import Path
import json
import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from actions import ActionSpace, CONTROL_FIELDS, N_CLASSES
from idm import InverseDynamics, Windows, collection, viewpoints
from simulation import Nexto, RocketSimEngine, TICKS_PER_DECISION, pack_state, reset, step

OUTPUT = Path("runs/diagnostics")
CHECKPOINT = Path("runs/desktop-context15-width64-layers2-100ep-compiled/idm.pt")
SEEDS = (311, 313, 317, 319, 323, 331)
DECISIONS_PER_SECOND = 120 // TICKS_PER_DECISION
REGULATION = 5 * 60 * DECISIONS_PER_SECOND


@dataclass
class Segment:
    states: np.ndarray
    labels: np.ndarray
    block: str
    grounded: np.ndarray | None = None


def full_match(bot, space, seed):
    random.seed(seed)
    torch.manual_seed(seed)
    match = {"seed": seed, "blue": 0, "orange": 0, "decisions": 0}
    segments = []
    engine = RocketSimEngine(rlbot_delay=False)

    def grounded():
        return [engine._cars[key].get_state().is_on_ground for key in ("blue-0", "orange-0")]

    def segment(limit):
        state = reset(engine)
        states = [pack_state(state)]
        wheel_contact = [grounded()]
        labels = []
        previous = np.zeros((2, 8), dtype=np.float32)
        for _ in (range(limit) if limit is not None else count()):
            nexto = bot.decide(state, previous, beta=0.65)
            label = space.nexto_to_bin[nexto]
            previous = space.controls[label]
            state = step(engine, previous)
            states.append(pack_state(state))
            wheel_contact.append(grounded())
            labels.append(label)
            match["decisions"] += 1
            if state.goal_scored:
                side = "blue" if state.ball.position[1] > 0 else "orange"
                match[side] += 1
                break
        segments.append(Segment(np.asarray(states), np.asarray(labels), str(seed), np.asarray(wheel_contact)))

    try:
        while match["decisions"] < REGULATION:
            segment(REGULATION - match["decisions"])
        if match["blue"] == match["orange"]:
            segment(None)
    finally:
        engine.close()
    print(f"Match {seed}: blue {match['blue']}, orange {match['orange']}, {match['decisions']} decisions", flush=True)
    return segments, match


def read_collection(directory, fingerprint, names=None):
    metadata, paths = collection(directory)
    assert metadata["table_sha256"] == fingerprint
    if names is not None:
        paths = [directory / name for name in names]
    segments = []
    for path in paths:
        with np.load(path) as data:
            states, labels = data["states"], data["labels"]
        assert states.shape == (len(labels) + 1, 41) and labels.shape == (len(labels), 2)
        segments.append(Segment(states, labels, path.stem))
    return segments


def characterize(segment):
    states = segment.states
    cars = states[:, 9:].reshape(len(states), 2, 16)
    position, velocity, rotation, forward, up = (
        cars[..., a:b] for a, b in ((0, 3), (3, 6), (6, 9), (9, 12), (12, 15))
    )
    speed = np.linalg.norm(velocity[..., :2], axis=-1)
    mean_speed = (speed[:-1] + speed[1:]) / 2
    facing_motion = (velocity[..., :2] * forward[..., :2]).sum(axis=-1) / np.maximum(speed, 1)
    yaw_speed = (np.abs(rotation[:-1, :, 2]) + np.abs(rotation[1:, :, 2])) / 2
    angular = np.linalg.norm(rotation, axis=-1)
    angular_speed = (angular[:-1] + angular[1:]) / 2
    boost_draining = cars[:-1, :, 15] - cars[1:, :, 15] >= 1
    displacement = np.linalg.norm(states[:, :3] - states[0, :3], axis=-1)
    contact = np.flatnonzero(displacement > 5)
    kickoff_length = min(3 * DECISIONS_PER_SECOND, contact[0] if len(contact) else len(speed) - 1)
    kickoff = np.broadcast_to((np.arange(len(speed) - 1) < kickoff_length)[:, None], yaw_speed.shape)
    upright = up[..., 2] > 0.85
    low = (position[..., 2] < 42) & upright & (np.abs(velocity[..., 2]) < 200)
    near_floor = low[:-1] & low[1:]
    floor_motion = near_floor & ~kickoff & (mean_speed >= 500)
    straight = floor_motion & (yaw_speed < 0.35) & (facing_motion[:-1] > 0.9) & (facing_motion[1:] > 0.9)
    moderate = floor_motion & (yaw_speed >= 0.50) & (yaw_speed < 1.80)
    fast = floor_motion & (yaw_speed >= 1.80)
    clear_air = (
        (position[..., 2] > 160) & (position[..., 2] < 1850)
        & (np.abs(position[..., 0]) < 3900) & (np.abs(position[..., 1]) < 4800)
    )
    airborne = clear_air[:-1] & clear_air[1:] & ~kickoff
    masks = {
        "all": np.ones_like(kickoff),
        "kickoff": kickoff,
        "straight_no_boost_drain": straight & ~boost_draining,
        "straight_boost": straight & boost_draining,
        "moderate_turn_no_boost_drain": moderate & ~boost_draining,
        "moderate_turn_boost": moderate & boost_draining,
        "fast_ground_turn": fast,
        "fast_ground_turn_boost": fast & boost_draining,
        "fast_ground_turn_no_boost_drain": fast & ~boost_draining,
        "very_fast_ground_turn": floor_motion & (yaw_speed >= 2.4),
        "stable_aerial": airborne & (angular_speed < 1.0),
        "dynamic_aerial": airborne & (angular_speed >= 2.0),
        "very_dynamic_aerial": airborne & (angular_speed >= 3.0),
    }
    if segment.grounded is not None:
        true_ground = segment.grounded[:-1] & segment.grounded[1:]
        masks["floor_proxy_true_ground"] = near_floor & true_ground
        masks["floor_proxy_all"] = near_floor
        masks["air_proxy_true_air"] = airborne & ~segment.grounded[:-1] & ~segment.grounded[1:]
        masks["air_proxy_all"] = airborne
    return {key: value.ravel() for key, value in masks.items()}


def score(model, segments, before, after):
    data = Windows([(viewpoints(segment.states), segment.labels) for segment in segments], before, after)
    loader = DataLoader(data, batch_size=256)
    logits_match, confidence, guesses, truth = [], [], [], []
    with torch.inference_mode():
        for states, padding, target in loader:
            outputs = model(states.to("cuda"), padding.to("cuda"))
            ranked = outputs.topk(5, dim=1)
            logits_match.append((ranked.indices == target.to("cuda")[:, None]).cpu().numpy())
            confidence.append((ranked.values[:, 0] - outputs.logsumexp(dim=1)).exp().cpu().numpy())
            guesses.append(ranked.indices[:, 0].cpu().numpy())
            truth.append(target.numpy())
    targets = np.concatenate(truth)
    true_labels = np.concatenate([segment.labels.ravel() for segment in segments])
    np.testing.assert_array_equal(targets, true_labels)
    matches = np.concatenate(logits_match)
    hits = np.column_stack([matches[:, :k].any(axis=1) for k in (1, 3, 5)])
    tags = [characterize(segment) for segment in segments]
    masks = {key: np.concatenate([tag[key] for tag in tags]) for key in tags[0]}
    return targets, np.concatenate(guesses), hits, np.concatenate(confidence), masks


def summarize(segments, scored, controls, nexto_ids):
    labels, guesses, hits, confidence, masks = scored
    high_confidence = confidence >= 0.9
    nexto = np.isin(labels, nexto_ids)
    blocks = np.concatenate([np.repeat(segment.block, segment.labels.size) for segment in segments])
    _, block_number = np.unique(blocks, return_inverse=True)
    block_count = int(block_number.max()) + 1
    rng = np.random.default_rng(47)
    bootstrap = rng.integers(block_count, size=(1800, block_count))
    control_match = np.isclose(controls[labels], controls[guesses])
    summaries = {}

    def summarize_mask(mask):
        group = labels[mask]
        counts = np.bincount(group, minlength=N_CLASSES)
        correct = np.bincount(labels[mask & hits[:, 0]], minlength=N_CLASSES)
        other = np.bincount(labels[~mask], minlength=N_CLASSES)
        other_correct = np.bincount(labels[~mask & hits[:, 0]], minlength=N_CLASSES)
        shared = (counts >= 8) & (other >= 8)
        kept = mask & high_confidence
        effective = np.bincount(block_number[mask], minlength=block_count)
        per_block_correct = np.bincount(block_number[mask & hits[:, 0]], minlength=block_count)
        denom = effective[bootstrap].sum(axis=1)
        valid = denom > 0
        draw = per_block_correct[bootstrap].sum(axis=1)[valid] / denom[valid]
        return {
            "n": int(mask.sum()),
            "top_1_3_5": hits[mask].mean(axis=0).tolist(),
            "top1_ci_95": np.quantile(draw, [0.025, 0.975]).tolist(),
            "active_blocks": int((effective > 0).sum()),
            "confidence_90_count": int(kept.sum()),
            "confidence_90_accuracy": float(hits[kept, 0].mean()) if kept.any() else None,
            "most_common_bin_share": float(counts.max() / mask.sum()),
            "nexto_fraction": float(nexto[mask].mean()),
            "nexto_top1": float(hits[mask & nexto, 0].mean()) if (mask & nexto).any() else None,
            "added_top1": float(hits[mask & ~nexto, 0].mean()) if (mask & ~nexto).any() else None,
            "matched_bin_coverage": float(counts[shared].sum() / mask.sum()),
            "matched_bin_top1": float(correct[shared].sum() / counts[shared].sum()) if shared.any() else None,
            "matched_bin_reference_top1": float(np.average(
                other_correct[shared] / other[shared], weights=counts[shared],
            )) if shared.any() else None,
            "throttle_steer_jump_boost_handbrake_all_correct": float(
                control_match[mask][:, [0, 1, 5, 6, 7]].all(axis=1).mean()
            ),
            "per_control_accuracy": dict(zip(
                CONTROL_FIELDS, control_match[mask].mean(axis=0).tolist(), strict=True,
            )),
            "wrong_bin_correct_boost_fraction": float(
                control_match[mask & ~hits[:, 0], 6].mean()
            ) if (mask & ~hits[:, 0]).any() else None,
            "held_boost_input_fraction": float((controls[labels[mask], 6] == 1).mean()),
        }

    for key, mask in masks.items():
        if mask.any() and not key.startswith(("floor_proxy", "air_proxy")):
            summaries[key] = summarize_mask(mask)
    by_block = {}
    if block_count <= 6:
        for block in np.unique(blocks):
            by_block[block] = {}
            for key, mask in masks.items():
                selected = (blocks == block) & mask
                if selected.any():
                    by_block[block][key] = {
                        "n": int(selected.sum()),
                        "top1": float(hits[selected, 0].mean()),
                    }
    proxy_summary = {}
    for kind in ("floor", "air"):
        total_mask = masks.get(f"{kind}_proxy_all")
        if total_mask is not None:
            true_mask = masks[f"{kind}_proxy_true_ground" if kind == "floor" else f"{kind}_proxy_true_air"]
            proxy_summary[kind] = {"n": int(total_mask.sum()), "verified_fraction": float(true_mask.sum() / total_mask.sum())}
    return {"groups": summaries, "by_match": by_block, "proxy_verification": proxy_summary}


def main():
    model_data = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    assert model_data["epoch"] == 100 and model_data["ticks_per_decision"] == TICKS_PER_DECISION
    bot = Nexto(Path(".local/nexto"))
    space = ActionSpace.load(Path("actions_279.csv"), Path("substitutions.json"), bot.table)
    assert model_data["table_sha256"] == space.fingerprint
    np.testing.assert_array_equal(space.controls[space.nexto_to_bin], bot.table)

    match_segments, match_summaries = [], []
    for seed in SEEDS:
        segments, match = full_match(bot, space, seed)
        assert all(np.isin(segment.labels, space.nexto_to_bin).all() for segment in segments)
        match_segments.extend(segments)
        match_summaries.append(match)
    data = {
        "six_full_native_matches": match_segments,
        "fresh_native_holdout": read_collection(OUTPUT / "native-nexto", space.fingerprint),
        "fresh_high_swap_holdout": read_collection(OUTPUT / "high-swap", space.fingerprint),
    }
    assert all(np.isin(segment.labels, space.nexto_to_bin).all() for segment in data["fresh_native_holdout"])
    before, after = model_data["before"], model_data["after"]
    model = InverseDynamics(before, after, model_data["width"], model_data["layers"])
    model.load_state_dict(model_data["model"])
    model.to("cuda").eval()
    results = {}
    for name, segments in data.items():
        scored = score(model, segments, before, after)
        results[name] = summarize(segments, scored, space.controls, space.nexto_to_bin)
        print(f"{name}: {results[name]['groups']['all']['n']:,} labels", flush=True)
    by_match = results["six_full_native_matches"]["by_match"]
    for match in match_summaries:
        assert by_match[str(match["seed"])]["all"]["n"] == 2 * match["decisions"]
    report = {
        "checkpoint_epoch": model_data["epoch"],
        "match_summaries": match_summaries,
        "definitions": {
            "kickoff": "from reset until ball moves 5 uu, capped at 3 seconds",
            "ground": "upright, near the floor at both endpoints and moving at least 500 uu/s outside kickoff",
            "straight": "ground with yaw rate below 0.35 rad/s and velocity aligned with the car",
            "moderate_turn": "ground with yaw rate 0.50 to 1.80 rad/s",
            "fast_turn": "ground with yaw rate at least 1.80 rad/s",
            "boost": "boost tank falls at least 1 point over the transition",
            "aerial": "car center above 160 uu and clear of walls and ceiling at both endpoints",
            "stable_aerial": "aerial with angular speed below 1.0 rad/s",
            "dynamic_aerial": "aerial with angular speed at least 2.0 rad/s",
        },
        "results": results,
    }
    (OUTPUT / "trajectory_diagnostics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
