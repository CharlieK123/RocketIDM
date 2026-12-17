"""Fresh self-play for the action ambiguity and missing-state diagnostics.

Uses the production policy, sampler and simulation step. Extra fields are for
diagnostics only. No model input should contain the proposal or the last input.
"""
import argparse
import json
from pathlib import Path
import random

import numpy as np
import torch

from actions import ActionSpace, N_CLASSES
from simulation import AGENTS, Nexto, RocketSimEngine, TICKS_PER_DECISION, pack_state, reset, step

BETA = 0.65
EXTRA = (
    "ground", "front_left", "front_right", "back_left", "back_right",
    "jumped", "jumping", "double_jumped", "flipped", "flipping", "has_flip",
    "jump_time", "air_since_jump", "flip_time", "autoflip", "autoflip_timer",
    "demo_timer", "supersonic_time", "car_contact", "air_time", "world_contact",
    "contact_cooldown", "handbrake_ramp", "boost_time", "torque_x", "torque_y", "torque_z",
)


def extra_state(engine, state):
    result = []
    for player in AGENTS:
        car = state.cars[player]
        raw = engine._cars[player].get_state()
        result.append([
            raw.is_on_ground, *car.wheels_with_contact, car.has_jumped, car.is_jumping,
            car.has_double_jumped, car.has_flipped, car.is_flipping, car.has_flip,
            car.jump_time, car.air_time_since_jump, car.flip_time, car.is_autoflipping,
            car.autoflip_timer, car.demo_respawn_timer, car.supersonic_time, car.had_car_contact,
            raw.air_time, raw.has_world_contact, raw.car_contact_cooldown_timer,
            car.handbrake, car.boost_active_time, *car.flip_torque,
        ])
    return np.asarray(result, dtype=np.float32).reshape(2, len(EXTRA))


class RecordActor:
    """Keep the logits that actually generated the proposal, without resampling."""
    def __init__(self, actor):
        self.actor = actor

    def __call__(self, batch):
        self.batch = batch
        self.logits, weights = self.actor(batch)
        return self.logits, weights

    def probabilities(self):
        scale = np.log((1 + BETA) / (1 - BETA)) / np.log(3)
        return (self.logits.reshape(2, -1) * scale).softmax(dim=1).numpy()


def rollout(engine, bot, space, explore, rng, counts, phase, audit, *, capture=None, observe=None):
    state = reset(engine)
    states, extras, ticks = [pack_state(state)], [extra_state(engine, state)], [state.tick_count]
    observations = [observe(engine, state)] if observe is not None else []
    previous = np.zeros((2, 8), dtype=np.float32)
    labels, proposals, probs, ground, empty = [], [], [], [], []
    indices, batches = [], []
    for t in range(300):
        if capture is not None:
            capture(t, engine._arena)
        proposal = bot.decide(state, previous, BETA)
        probs.append(bot.actor.probabilities())
        # Keep a systematic sample of next-decision inputs for the policy diagnostic.
        if t > 0 and (t - 1) % 16 == phase:
            indices.append(t - 1)
            batches.append([x.numpy() for x in bot.actor.batch])
        label = space.sample(proposal, explore, rng, counts)
        previous = space.controls[label]
        contact, no_fuel = np.empty(2, bool), np.empty(2, bool)
        state = step(engine, previous, audit=t < audit, grounded_throughout=contact,
                     empty_boost_throughout=no_fuel)
        np.add.at(counts, label, 1)
        labels.append(label)
        proposals.append(proposal)
        ground.append(contact)
        empty.append(no_fuel)
        states.append(pack_state(state))
        if observe is not None:
            observations.append(observe(engine, state))
        extras.append(extra_state(engine, state))
        ticks.append(state.tick_count)
        if state.goal_scored:
            break
    data = dict(states=states, extra=extras, ticks=ticks, labels=np.asarray(labels, np.int16),
                proposals=np.asarray(proposals, np.int16), proposal_probs=probs,
                grounded_throughout=ground, empty_boost_throughout=empty, sampled_t=indices)
    for key, values in zip(("q", "kv", "mask"), zip(*batches)):
        data[key] = np.stack(values)
    if observe is not None:
        data["observations"] = np.stack(observations)
    return data


def collect(bot, engine, space, directory, explore, seed, episodes, *, observe=None):
    directory.mkdir(exist_ok=False, parents=True)
    random.seed(seed)
    torch.manual_seed(seed)
    rng, picker = np.random.default_rng(seed), np.random.default_rng(seed + 1000)
    counts = np.zeros(N_CLASSES, np.int64)
    for i in range(episodes):
        data = rollout(engine, bot, space, explore, rng, counts, picker.integers(16),
                       128 if i == 0 else 0, observe=observe)
        np.savez_compressed(directory / f"episode-{i:05}.npz", **data)
        if i == 0 or (i + 1) % 8 == 0:
            print(directory, i + 1, "episodes,", counts.sum(), "labels", flush=True)
    metadata = dict(
        episodes=episodes, seed=seed, nexto_beta=BETA, exploration_probability=explore,
        nexto_to_bin=space.nexto_to_bin.tolist(), added_ids=space.added.tolist(),
        table_sha256=space.fingerprint, ticks_per_decision=TICKS_PER_DECISION,
        records_ground_contact=True, records_empty_boost=True, extra_fields=EXTRA,
        labels=int(counts.sum()), bin_counts=counts.tolist(),
    )
    (directory / "collection.json").write_text(json.dumps(metadata, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nexto-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    bot = Nexto(args.nexto_dir)
    bot.actor = RecordActor(bot.actor)
    space = ActionSpace.load(Path("actions_279.csv"), Path("substitutions.json"), bot.table)
    engine = RocketSimEngine(rlbot_delay=False)
    try:
        for name, rate, seed, episodes in (("swap45", .45, 1701, 112), ("swap20", .20, 1702, 24),
                                           ("native", 0, 1703, 24)):
            collect(bot, engine, space, args.output / name, rate, seed, episodes)
    finally:
        engine.close()


if __name__ == "__main__":
    main()
