"""Headless 1v1 rollouts with eight physics ticks per Nexto decision."""

import sys
from pathlib import Path

import numpy as np
import torch
from rlgym.rocket_league.api import GameState
from rlgym.rocket_league.sim import RocketSimEngine
from rlgym.rocket_league.state_mutators import FixedTeamSizeMutator, KickoffMutator

from actions import CONTROL_FIELDS

TICKS_PER_DECISION = 8
AGENTS = ("blue-0", "orange-0")


class Nexto:
    def __init__(self, package: Path):
        package = package.resolve()
        required = ("agent.py", "encoder.py", "nexto_obs.py", "nexto-model.pt")
        if package.name != "nexto" or any(not (package / name).is_file() for name in required):
            raise ValueError("--nexto-dir must be the nexto package with its RLGym v2 adapter and checkpoint")
        sys.path.insert(0, str(package.parent))
        from nexto.agent import Agent
        from nexto.encoder import encode_state_v2
        from nexto.nexto_obs import NextoObsBuilder

        self.actor = Agent().actor.eval()
        self.table = np.asarray(Agent.make_lookup_table(), dtype=np.float32)
        self.encode = encode_state_v2
        self.observations = NextoObsBuilder(tick_skip=TICKS_PER_DECISION)

    @torch.inference_mode()
    def decide(self, state: GameState, previous_controls: np.ndarray, beta: float) -> np.ndarray:
        observations = self.observations.batched_build_obs(self.encode(state)[None])
        self.observations.add_actions(observations, previous_controls)
        batch = tuple(
            torch.from_numpy(np.concatenate(inputs, axis=0)).float()
            for inputs in zip(*observations, strict=True)
        )
        logits, _ = self.actor(batch)
        logits = logits.reshape(len(AGENTS), len(self.table))
        if beta == 1:
            return logits.argmax(dim=-1).numpy()
        temperature_scale = np.log((1 + beta) / (1 - beta)) / np.log(3)
        return torch.distributions.Categorical(logits=logits * temperature_scale).sample().numpy()


def reset(engine: RocketSimEngine) -> GameState:
    state = engine.create_base_state()
    FixedTeamSizeMutator(1, 1).apply(state, {})
    KickoffMutator().apply(state, {})
    state = engine.set_state(state, {})
    if tuple(state.cars) != AGENTS:
        raise RuntimeError(f"Unexpected car order {tuple(state.cars)}")
    return state


def step(engine: RocketSimEngine, controls: np.ndarray, audit: bool = False,
         grounded_throughout: np.ndarray | None = None,
         empty_boost_throughout: np.ndarray | None = None) -> GameState:
    """Apply controls immediately and hold them through the whole interval."""
    start_tick = engine.state.tick_count
    if audit or grounded_throughout is not None or empty_boost_throughout is not None:
        cars = tuple(engine._cars[agent] for agent in AGENTS)
        initial = [car.get_state() for car in cars]
        if grounded_throughout is not None:
            grounded_throughout[:] = [state.is_on_ground for state in initial]
        if empty_boost_throughout is not None:
            empty_boost_throughout[:] = [state.boost <= 0 for state in initial]
        inputs = dict(zip(AGENTS, controls[:, None, :], strict=True))
        for _ in range(TICKS_PER_DECISION):
            state = engine.step(inputs, {})
            car_states = [car.get_state() for car in cars]
            if grounded_throughout is not None:
                grounded_throughout &= [car_state.is_on_ground for car_state in car_states]
            if empty_boost_throughout is not None:
                empty_boost_throughout &= [car_state.boost <= 0 for car_state in car_states]
            if audit:
                applied = np.asarray([
                    [getattr(car_state.last_controls, field) for field in CONTROL_FIELDS]
                    for car_state in car_states
                ], dtype=np.float32)
                np.testing.assert_array_equal(applied, controls)
    else:
        repeated = np.repeat(controls[:, None, :], TICKS_PER_DECISION, axis=1)
        state = engine.step(dict(zip(AGENTS, repeated, strict=True)), {})

    if state.tick_count != start_tick + TICKS_PER_DECISION:
        raise RuntimeError(f"Expected {TICKS_PER_DECISION} ticks after {start_tick}, got {state.tick_count}")
    return state


def pack_state(state: GameState) -> np.ndarray:
    """Ball position/velocity/angular velocity, then blue and orange car physics."""
    ball = state.ball
    features = [ball.position, ball.linear_velocity, ball.angular_velocity]
    for agent in AGENTS:
        car = state.cars[agent]
        physics = car.physics
        features.extend((
            physics.position, physics.linear_velocity, physics.angular_velocity,
            physics.forward, physics.up, [car.boost_amount],
        ))
    return np.concatenate(features, dtype=np.float32)
