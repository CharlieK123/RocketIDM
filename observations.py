"""Object observations in the Rocket_BC 92-field format."""

import numpy as np
import torch
from rlgym.rocket_league.common_values import BOOST_LOCATIONS

STATE_DIM = 92
OBJ_LENGTHS = (18, 18, 9, 7, 170)
POS_DIV = (4096.0, 6000.0, 2044.0)
CAR_VEL_DIV = 23000.0
BALL_VEL_DIV = 60000.0
POS_SCALE = 5120.0
VEL_SCALE = 23000.0

# Match Rocket_BC's pad order and XY coordinates. Index 27's y is
# 3310 in RocketSim and 3308 in the replay loader.
PAD_XYZ = np.array(BOOST_LOCATIONS, dtype=np.float32)
IS_BIG = PAD_XYZ[:, 2] > 72
PAD_XYZ[27, 1] = 3308
PAD_XYZ[:, 2] = 0
PAD_REVERSE = np.argmin(np.linalg.norm(PAD_XYZ[:, None] + PAD_XYZ[None, :], axis=-1), axis=1)


def build_obs(state):
    """Return self, opponent, ball, environment and pad features."""
    if state.shape[-1] != STATE_DIM:
        raise ValueError(f"Expected {STATE_DIM} features, got {state.shape[-1]}")
    position, velocity, spin = state[..., 9:12], state[..., 12:15], state[..., 15:18]
    forward, right, up = state[..., 18:21], state[..., 21:24], state[..., 24:27]
    world_to_local = torch.stack((forward, right, up), dim=-2)

    def local(vector):
        return torch.einsum("...ij,...j->...i", world_to_local, vector)

    pos_div = state.new_tensor(POS_DIV)
    origin = position * pos_div
    origin_velocity = velocity * CAR_VEL_DIV
    own = torch.cat((position, local(velocity), local(spin), forward, up,
                     state[..., 27:28], state[..., 88:90]), dim=-1)
    opponent = torch.cat((
        local(state[..., 28:31] * pos_div - origin) / POS_SCALE,
        local(state[..., 31:34] * CAR_VEL_DIV - origin_velocity) / VEL_SCALE,
        local(state[..., 34:37]), local(state[..., 37:40]), local(state[..., 43:46]),
        state[..., 46:47], state[..., 90:92],
    ), dim=-1)
    ball = torch.cat((
        local(state[..., :3] * pos_div - origin) / POS_SCALE,
        local(state[..., 3:6] * BALL_VEL_DIV - origin_velocity) / VEL_SCALE,
        local(state[..., 6:9]),
    ), dim=-1)
    recharge = state[..., 54:88]
    pad_positions = state.new_tensor(PAD_XYZ) - origin.unsqueeze(-2)
    pad_positions = torch.einsum("...ij,...pj->...pi", world_to_local, pad_positions) / POS_SCALE
    pads = torch.cat((state.new_tensor(IS_BIG).expand_as(recharge).unsqueeze(-1),
                      recharge.unsqueeze(-1), pad_positions), dim=-1)
    return own, opponent, ball, state[..., 47:54], pads.flatten(-2)


def simulation_observer():
    """Return a snapshot callback for the 92 fields during Nexto rollouts."""
    ball_has_been_hit = False
    side = np.array([-1, -1, 1], dtype=np.float32)
    ball_scale = [*POS_DIV, *([BALL_VEL_DIV / 10] * 3), 6, 6, 6]
    car_scale = [*POS_DIV, *([CAR_VEL_DIV / 10] * 3), 5.5, 5.5, 5.5, *([1] * 9), 100]

    def observe(engine, state):
        nonlocal ball_has_been_hit
        if state.tick_count == 0:
            ball_has_been_hit = False
        else:
            ball_has_been_hit |= any(car.get_state().ball_hit_info.is_valid
                                     for car in engine._cars.values())
        ball = np.concatenate((state.ball.position, state.ball.linear_velocity,
                               state.ball.angular_velocity)) / ball_scale
        cars, flags = [], []
        for car in state.cars.values():
            p = car.physics
            cars.append(np.concatenate((p.position, p.linear_velocity, p.angular_velocity,
                                        p.forward, p.right, p.up, [car.boost_amount])) / car_scale)
            # Use mechanical availability without the last-jump-button field.
            flags.append([car.on_ground, not car.on_ground and car.has_flip])
        recharge = state.boost_pad_timers / np.where(IS_BIG, 10, 4)
        blue_goal = state.goal_scored and state.ball.position[1] > 0
        orange_goal = state.goal_scored and state.ball.position[1] < 0
        # Independent kickoff episodes use the first 20 seconds of a 0-0 game.
        env = [(300 - state.tick_count / 120) / 300, 0, ball_has_been_hit,
               blue_goal / 10, orange_goal / 10, (int(blue_goal) - int(orange_goal)) / 10,
               not ball_has_been_hit]
        blue = np.concatenate((ball, *cars, env, recharge, *flags))
        orange_env = [*env[:3], env[4], env[3], -env[5], env[6]]
        car_sign = np.concatenate((np.tile(side, 6), [1]))
        orange = np.concatenate((ball * np.tile(side, 3), cars[1] * car_sign, cars[0] * car_sign,
                                 orange_env, recharge[PAD_REVERSE], flags[1], flags[0]))
        return np.clip(np.stack((blue, orange)), -1, 1).astype(np.float32)

    return observe
