"""IDM-native physics feature engineering from replay-available states[T+1, 41].

Every feature is derived strictly from the 41-dim replay physics state
(ball pos/vel/ang_vel, blue car 16, orange car 16) with zero simulator-only
hidden state. All cross-frame vector differences are computed in world frame
first and then projected into the target car's body frame at interval start t.
"""

from __future__ import annotations

import numpy as np

from idm import viewpoints

FPS = 15.0
DT = 1.0 / FPS
GRAVITY = np.array([0.0, 0.0, -650.0 * DT], dtype=np.float32)

# Rocket League standard Soccar arena bounds (uu)
ARENA_X = 4096.0
ARENA_Y = 5120.0
ARENA_Z = 2044.0
CORNER_SUM = 8064.0  # |x| + |y| ~= 8064 along 45-deg corner walls

FEATURE_BLOCKS = (
    "base_body",
    "base_body_no_dp",
    "rot_ang",
    "slip_speed",
    "arena_prox",
    "interactions",
    "air_unclipped",
    "contact_gated",
)
BLOCK_DIMS = {
    "base_body": 41,
    "base_body_no_dp": 35,
    "rot_ang": 18,
    "slip_speed": 14,
    "arena_prox": 14,
    "interactions": 20,
    "air_unclipped": 15,
    "contact_gated": 8,
}

PRESETS = {
    "body": ("base_body",),
    "body_rot": ("base_body", "rot_ang"),
    "body_slip": ("base_body", "slip_speed"),
    "body_arena": ("base_body", "arena_prox"),
    "body_inter": ("base_body", "interactions"),
    "native_v1": ("base_body", "rot_ang", "slip_speed", "arena_prox", "interactions"),
    "body_slip_arena": ("base_body", "slip_speed", "arena_prox"),
    "native_v2": ("base_body", "slip_speed", "arena_prox", "air_unclipped", "contact_gated"),
    "native_v2_replay": ("base_body_no_dp", "slip_speed", "arena_prox", "air_unclipped", "contact_gated"),
}


def feature_dim(preset: str = "native_v1") -> int:
    blocks = PRESETS[preset]
    return sum(BLOCK_DIMS[b] for b in blocks)


def _rotation_frame(f: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Orthonormal basis [forward, right, up] as rows (..., 3, 3)."""
    f_norm = f / np.maximum(np.linalg.norm(f, axis=-1, keepdims=True), 1e-6)
    u_norm = u / np.maximum(np.linalg.norm(u, axis=-1, keepdims=True), 1e-6)
    r = np.cross(u_norm, f_norm)
    r_norm = r / np.maximum(np.linalg.norm(r, axis=-1, keepdims=True), 1e-6)
    u_orth = np.cross(f_norm, r_norm)
    return np.stack((f_norm, r_norm, u_orth), axis=-2)


def _axis_angle_from_rel_rot(r_rel: np.ndarray) -> np.ndarray:
    """Exact rotation vector (axis * angle) from relative rotation matrix (..., 3, 3)."""
    # skew-symmetric part: (R - R^T) / 2 -> vee = [R32-R23, R13-R31, R21-R12] / 2
    # Note: R_rel = R_t @ R_{t+1}^T maps local_{t+1} vectors into local_t.
    # For a small rotation by theta around axis k in frame t:
    # R_{t+1}^T = exp([k*theta]_x) R_t^T => R_rel = R_t exp([k*theta]_x) R_t^T = exp([k_local*theta]_x).
    vee = 0.5 * np.stack(
        (
            r_rel[..., 2, 1] - r_rel[..., 1, 2],
            r_rel[..., 0, 2] - r_rel[..., 2, 0],
            r_rel[..., 1, 0] - r_rel[..., 0, 1],
        ),
        axis=-1,
    )
    sin_theta = np.linalg.norm(vee, axis=-1, keepdims=True)
    trace = r_rel[..., 0, 0] + r_rel[..., 1, 1] + r_rel[..., 2, 2]
    cos_theta = np.clip((trace - 1.0) * 0.5, -1.0, 1.0)[..., None]
    theta = np.arctan2(sin_theta, cos_theta)
    # Safe scale theta / sin(theta) -> 1 as sin(theta) -> 0
    scale = np.where(sin_theta > 1e-5, theta / np.maximum(sin_theta, 1e-5), 1.0)
    return vee * scale


def extract_features(raw_states: np.ndarray, preset: str = "native_v1") -> np.ndarray:
    """Compute per-interval IDM-native features of shape [T, 2, D] from raw_states[T+1, 41].

    Args:
        raw_states: float32 array of shape [T+1, 41] in physical world coordinates.
        preset: one of PRESETS keys ("body" = 41-dim baseline, "native_v1" = 107-dim full).
    """
    blocks = PRESETS[preset]
    vp = viewpoints(raw_states)  # [T+1, 2, 41] canonicalized per player (blue, orange rotated 180 deg)

    # Canonical target car [9:25], opponent [25:41], ball [0:9]
    a = vp[:-1, :, 9:25]
    b = vp[1:, :, 9:25]
    d = b - a

    # Physical-unit target car vectors in canonical world frame
    p_a = a[..., 0:3] * 4096.0
    p_b = b[..., 0:3] * 4096.0
    v_a = a[..., 3:6] * 2300.0
    v_b = b[..., 3:6] * 2300.0
    w_a = a[..., 6:9] * 5.5
    w_b = b[..., 6:9] * 5.5
    f_a, u_a = a[..., 9:12], a[..., 12:15]
    f_b, u_b = b[..., 9:12], b[..., 12:15]

    dv = v_b - v_a
    dw = w_b - w_a
    dp = (p_b - p_a) - v_a * DT

    # Match diagnostics/accuracy.py exact frame definition for base_body
    frame_raw = np.stack((f_a, np.cross(u_a, f_a), u_a), axis=-2)
    frame_a = _rotation_frame(f_a, u_a)
    frame_b = _rotation_frame(f_b, u_b)

    def proj_raw(x: np.ndarray) -> np.ndarray:
        return np.einsum("...ij,...j->...i", frame_raw, x)

    def proj_a(x: np.ndarray) -> np.ndarray:
        return np.einsum("...ij,...j->...i", frame_a, x)

    def proj_b(x: np.ndarray) -> np.ndarray:
        return np.einsum("...ij,...j->...i", frame_b, x)

    out_parts: list[np.ndarray] = []

    if "base_body" in blocks:
        base = np.concatenate(
            [
                proj_raw(v_a) / 1800.0,
                proj_raw(w_a) / 4.0,
                proj_raw(dv) / 70.0,
                proj_raw(dw),
                proj_raw(dp) / 3.0,
                proj_raw(dv - GRAVITY) / 12.0,
                proj_raw(d[..., 9:12]) * 8.0,
                proj_raw(d[..., 12:15]) * 8.0,
                proj_raw(w_b) / 4.0,
                a[..., 2:3] * 4096.0 / 100.0,
                f_a[..., 2:3],
                u_a[..., 2:3],
                a[..., 15:],
                d[..., 15:] * 45.0,
                (a[..., 15:] == 0).astype(np.float32),
                (b[..., 15:] == 0).astype(np.float32),
                np.linalg.norm(v_a, axis=-1, keepdims=True) / 1800.0,
                proj_raw(dp * FPS - dv * 0.5625) / 5.0,
                proj_raw(dv) / 8.0,
            ],
            axis=-1,
        ).clip(-4.0, 4.0)
        assert base.shape[-1] == BLOCK_DIMS["base_body"]
        out_parts.append(base)

    if "base_body_no_dp" in blocks:
        # Exact base_body minus the 6 sub-unit position-residual channels
        # (dp/3 and (dp*15 - 0.5625*dv)/5) that explode under float16/1uu quantization.
        base_nodp = np.concatenate(
            [
                proj_raw(v_a) / 1800.0,
                proj_raw(w_a) / 4.0,
                proj_raw(dv) / 70.0,
                proj_raw(dw),
                proj_raw(dv - GRAVITY) / 12.0,
                proj_raw(d[..., 9:12]) * 8.0,
                proj_raw(d[..., 12:15]) * 8.0,
                proj_raw(w_b) / 4.0,
                a[..., 2:3] * 4096.0 / 100.0,
                f_a[..., 2:3],
                u_a[..., 2:3],
                a[..., 15:],
                d[..., 15:] * 45.0,
                (a[..., 15:] == 0).astype(np.float32),
                (b[..., 15:] == 0).astype(np.float32),
                np.linalg.norm(v_a, axis=-1, keepdims=True) / 1800.0,
                proj_raw(dv) / 8.0,
            ],
            axis=-1,
        ).clip(-4.0, 4.0)
        assert base_nodp.shape[-1] == BLOCK_DIMS["base_body_no_dp"]
        out_parts.append(base_nodp)

    if "rot_ang" in blocks:
        # Relative rotation matrix in body frame t: R_rel = R_a @ R_b^T
        r_rel = np.einsum("...ij,...kj->...ik", frame_a, frame_b)
        rot_vec = _axis_angle_from_rel_rot(r_rel)  # radians in body frame t
        w_a_body = proj_a(w_a)
        rot_resid = rot_vec - w_a_body * DT

        w_a_mag = np.linalg.norm(w_a, axis=-1, keepdims=True) / 5.5
        w_b_mag = np.linalg.norm(w_b, axis=-1, keepdims=True) / 5.5
        dw_mag = np.linalg.norm(dw, axis=-1, keepdims=True) / 3.0

        # Cross-interval angular & linear acceleration changes (world-subtracted first, then rotated into frame t)
        T = len(dv)
        dw_prev = np.zeros_like(dw)
        dw_next = np.zeros_like(dw)
        dv_prev = np.zeros_like(dv)
        if T > 1:
            dw_prev[1:] = dw[1:] - dw[:-1]
            dw_next[:-1] = dw[1:] - dw[:-1]
            dv_prev[1:] = dv[1:] - dv[:-1]

        rot_ang = np.concatenate(
            [
                rot_vec / (5.5 * DT),           # 3: exact 3D body-frame rotation delta
                rot_resid / (2.0 * DT),         # 3: rotation timing residual vs constant ang_vel
                w_a_mag,                        # 1
                w_b_mag,                        # 1
                dw_mag,                         # 1
                proj_a(dw_prev) / 2.0,          # 3: backward angular jerk
                proj_a(dw_next) / 2.0,          # 3: forward angular jerk
                proj_a(dv_prev) / 50.0,         # 3: backward linear jerk
            ],
            axis=-1,
        ).clip(-4.0, 4.0)
        assert rot_ang.shape[-1] == BLOCK_DIMS["rot_ang"]
        out_parts.append(rot_ang)

    if "slip_speed" in blocks:
        v_a_body = proj_a(v_a)
        v_b_body_b = proj_b(v_b)  # v_{t+1} in frame_{t+1}: captures lateral slip decay / handbrake
        spd_a = np.linalg.norm(v_a, axis=-1, keepdims=True)
        spd_b = np.linalg.norm(v_b, axis=-1, keepdims=True)
        spd_xy = np.linalg.norm(v_a[..., :2], axis=-1, keepdims=True)

        slip_a = np.arctan2(v_a_body[..., 1:2], np.abs(v_a_body[..., 0:1]) + 10.0)
        slip_b = np.arctan2(v_b_body_b[..., 1:2], np.abs(v_b_body_b[..., 0:1]) + 10.0)
        d_slip = slip_b - slip_a
        lat_ratio_a = v_a_body[..., 1:2] / (spd_a + 50.0)
        lat_ratio_b = v_b_body_b[..., 1:2] / (spd_b + 50.0)

        d_spd = (spd_b - spd_a) / 100.0
        supersonic_cue = np.clip((spd_a - 2200.0) / 100.0, -1.0, 1.0)
        low_spd_cue = np.exp(-spd_a / 150.0)
        rev_cue = np.tanh(v_a_body[..., 0:1] / 100.0)

        slip_speed = np.concatenate(
            [
                v_b_body_b / 1800.0,            # 3
                slip_a / np.pi,                 # 1
                slip_b / np.pi,                 # 1
                d_slip / 0.5,                   # 1
                lat_ratio_a,                    # 1
                lat_ratio_b,                    # 1
                spd_xy / 2300.0,                # 1
                spd_b / 2300.0,                 # 1
                d_spd,                          # 1
                supersonic_cue,                 # 1
                low_spd_cue,                    # 1
                rev_cue,                        # 1
            ],
            axis=-1,
        ).clip(-4.0, 4.0)
        assert slip_speed.shape[-1] == BLOCK_DIMS["slip_speed"]
        out_parts.append(slip_speed)

    if "arena_prox" in blocks:
        x_a, y_a, z_a = p_a[..., 0:1], p_a[..., 1:2], p_a[..., 2:3]
        d_floor = np.maximum(z_a, 0.0)
        d_ceil = np.maximum(ARENA_Z - z_a, 0.0)
        d_side = np.maximum(ARENA_X - np.abs(x_a), 0.0)
        d_back = np.maximum(ARENA_Y - np.abs(y_a), 0.0)
        d_corner = np.maximum((CORNER_SUM - (np.abs(x_a) + np.abs(y_a))) / np.sqrt(2.0), 0.0)
        d_min = np.minimum.reduce([d_floor, d_ceil, d_side, d_back, d_corner])

        align_side = u_a[..., 0:1] * np.sign(x_a)
        align_back = u_a[..., 1:2] * np.sign(y_a)
        dz = (p_b[..., 2:3] - p_a[..., 2:3]) / 30.0

        arena_prox = np.concatenate(
            [
                np.minimum(d_floor / 200.0, 4.0),   # 1
                np.exp(-d_floor / 30.0),            # 1
                np.minimum(d_ceil / 200.0, 4.0),    # 1
                np.exp(-d_ceil / 50.0),             # 1
                np.minimum(d_side / 200.0, 4.0),    # 1
                np.exp(-d_side / 50.0),             # 1
                np.minimum(d_back / 200.0, 4.0),    # 1
                np.exp(-d_back / 50.0),             # 1
                np.minimum(d_min / 200.0, 4.0),     # 1
                np.exp(-d_min / 40.0),              # 1
                u_a[..., 2:3],                      # 1
                align_side,                         # 1
                align_back,                         # 1
                dz,                                 # 1
            ],
            axis=-1,
        ).clip(-4.0, 4.0)
        assert arena_prox.shape[-1] == BLOCK_DIMS["arena_prox"]
        out_parts.append(arena_prox)

    if "interactions" in blocks:
        # Ball in canonical world frame
        ball_a, ball_b = vp[:-1, :, 0:9], vp[1:, :, 0:9]
        bp_a = ball_a[..., 0:3] * 4096.0
        bp_b = ball_b[..., 0:3] * 4096.0
        bv_a = ball_a[..., 3:6] * 6000.0
        bv_b = ball_b[..., 3:6] * 6000.0
        rel_bp_a = bp_a - p_a
        rel_bp_b = bp_b - p_b
        d_ball_a = np.linalg.norm(rel_bp_a, axis=-1, keepdims=True)
        d_ball_b = np.linalg.norm(rel_bp_b, axis=-1, keepdims=True)
        rel_bv_a = bv_a - v_a
        ball_dv_ng = (bv_b - bv_a) - GRAVITY
        ball_dv_mag = np.linalg.norm(ball_dv_ng, axis=-1, keepdims=True)

        # Opponent car in canonical world frame
        opp_a, opp_b = vp[:-1, :, 25:41], vp[1:, :, 25:41]
        op_a = opp_a[..., 0:3] * 4096.0
        op_b = opp_b[..., 0:3] * 4096.0
        ov_a = opp_a[..., 3:6] * 2300.0
        ov_b = opp_b[..., 3:6] * 2300.0
        rel_op_a = op_a - p_a
        rel_op_b = op_b - p_b
        d_opp_a = np.linalg.norm(rel_op_a, axis=-1, keepdims=True)
        d_opp_b = np.linalg.norm(rel_op_b, axis=-1, keepdims=True)
        opp_dv_mag = np.linalg.norm((ov_b - ov_a) - GRAVITY, axis=-1, keepdims=True)
        opp_closing = (d_opp_a - d_opp_b) / 200.0

        interactions = np.concatenate(
            [
                proj_a(rel_bp_a) / 1500.0,              # 3: relative ball pos in car frame
                np.log1p(d_ball_a / 200.0),             # 1: log ball distance
                np.exp(-d_ball_a / 180.0),              # 1: near-ball at t
                proj_a(rel_bv_a) / 2000.0,              # 3: relative ball vel in car frame
                proj_a(ball_dv_ng) / 500.0,             # 3: ball impulse vector in car frame
                ball_dv_mag / 500.0,                    # 1: ball impulse magnitude
                np.exp(-d_ball_b / 180.0),              # 1: near-ball at t+1
                proj_a(rel_op_a) / 1500.0,              # 3: relative opponent pos in car frame
                np.exp(-d_opp_a / 200.0),               # 1: near-opponent at t
                np.exp(-d_opp_b / 200.0),               # 1: near-opponent at t+1
                opp_dv_mag / 300.0,                     # 1: opponent accel spike
                opp_closing,                            # 1: opponent closing rate
            ],
            axis=-1,
        ).clip(-4.0, 4.0)
        assert interactions.shape[-1] == BLOCK_DIMS["interactions"]
        out_parts.append(interactions)

    if "air_unclipped" in blocks:
        # High-dynamic-range airborne, jump, flip, and exact 3D rotation cues
        # that avoid base_body's ±4 clipping on jumps (>292 uu/s), dodges (~500 uu/s,
        # >5.5 rad/s), and aerial heights (>400 uu).
        r_rel = np.einsum("...ij,...kj->...ik", frame_a, frame_b)
        rot_vec = _axis_angle_from_rel_rot(r_rel)
        w_a_body = proj_a(w_a)
        rot_resid = rot_vec - w_a_body * DT
        dv_ng = dv - GRAVITY
        air_unclipped = np.concatenate(
            [
                proj_a(dv_ng) / 400.0,               # 3: unclipped jump/flip/boost/collision impulse
                proj_a(dw) / 6.0,                    # 3: unclipped angular impulse (flips up to ~11 rad/s)
                rot_vec / (5.5 * DT),                # 3: exact 3D body-frame axis-angle rotation delta
                rot_resid / (5.5 * DT),              # 3: rotation timing residual vs constant ang_vel
                proj_b(w_b) / 5.5,                   # 3: end-of-interval spin in new body frame
            ],
            axis=-1,
        ).clip(-4.0, 4.0)
        assert air_unclipped.shape[-1] == BLOCK_DIMS["air_unclipped"]
        out_parts.append(air_unclipped)

    if "contact_gated" in blocks:
        # Contact-gated collision indicators: ~0 when far away (prevents policy
        # memorization of ball/opponent coordinates), sharp ONLY during actual
        # ball touches or car bumps.
        ball_a, ball_b = vp[:-1, :, 0:9], vp[1:, :, 0:9]
        bp_a, bp_b = ball_a[..., 0:3] * 4096.0, ball_b[..., 0:3] * 4096.0
        bv_a, bv_b = ball_a[..., 3:6] * 6000.0, ball_b[..., 3:6] * 6000.0
        d_ball_min = np.minimum(
            np.linalg.norm(bp_a - p_a, axis=-1, keepdims=True),
            np.linalg.norm(bp_b - p_b, axis=-1, keepdims=True),
        )
        near_ball = np.exp(-np.maximum(d_ball_min - 140.0, 0.0) / 80.0)
        ball_dv_ng = (bv_b - bv_a) - GRAVITY
        ball_dv_mag = np.linalg.norm(ball_dv_ng, axis=-1, keepdims=True)

        opp_a, opp_b = vp[:-1, :, 25:41], vp[1:, :, 25:41]
        op_a, op_b = opp_a[..., 0:3] * 4096.0, opp_b[..., 0:3] * 4096.0
        ov_a, ov_b = opp_a[..., 3:6] * 2300.0, opp_b[..., 3:6] * 2300.0
        d_opp_min = np.minimum(
            np.linalg.norm(op_a - p_a, axis=-1, keepdims=True),
            np.linalg.norm(op_b - p_b, axis=-1, keepdims=True),
        )
        near_opp = np.exp(-np.maximum(d_opp_min - 150.0, 0.0) / 90.0)
        opp_dv_mag = np.linalg.norm((ov_b - ov_a) - GRAVITY, axis=-1, keepdims=True)

        contact_gated = np.concatenate(
            [
                near_ball,                                      # 1: proximity gate to ball
                near_ball * (proj_a(ball_dv_ng) / 500.0),       # 3: gated ball impulse in car frame
                near_ball * (ball_dv_mag / 500.0),              # 1: gated ball impulse magnitude
                near_opp,                                       # 1: proximity gate to opponent
                near_opp * (opp_dv_mag / 400.0),                # 1: gated opponent bump impulse
                near_opp * (np.linalg.norm(dv - GRAVITY, axis=-1, keepdims=True) / 400.0),  # 1: gated self bump
            ],
            axis=-1,
        ).clip(-4.0, 4.0)
        assert contact_gated.shape[-1] == BLOCK_DIMS["contact_gated"]
        out_parts.append(contact_gated)

    return np.concatenate(out_parts, axis=-1).astype(np.float32)


def round_states_for_bc_test(raw_states: np.ndarray, mode: str = "unit_pos") -> np.ndarray:
    """Apply BC-shard / Backblaze precision stress rounding to raw_states[T+1, 41].

    Modes:
      - 'unit_pos': round car & ball positions to whole game units (1.0 uu).
      - 'float16': cast full state array to float16 and back.
      - 'unit_pos_f16': both whole-unit position quantization and float16 cast.
      - 'b2_carball_f16': exact Backblaze sprocket-carball on-disk float16 schema:
          pos in raw uu -> f16, vel*10 -> f16 / 10, ang_vel*1000 -> f16 / 1000,
          fwd/up -> f16, boost quantized to 0..255 byte -> f16.
    """
    out = raw_states.astype(np.float32, copy=True)
    if mode == "b2_carball_f16":
        # Ball: pos [0:3], vel [3:6], ang_vel [6:9]
        out[:, 0:3] = out[:, 0:3].astype(np.float16).astype(np.float32)
        out[:, 3:6] = np.clip(out[:, 3:6] * 10.0, -65500.0, 65500.0).astype(np.float16).astype(np.float32) / 10.0
        out[:, 6:9] = np.clip(out[:, 6:9] * 1000.0, -65500.0, 65500.0).astype(np.float16).astype(np.float32) / 1000.0
        # Cars (blue [9:25], orange [25:41])
        for start in (9, 25):
            out[:, start : start + 3] = out[:, start : start + 3].astype(np.float16).astype(np.float32)
            out[:, start + 3 : start + 6] = (
                np.clip(out[:, start + 3 : start + 6] * 10.0, -65500.0, 65500.0).astype(np.float16).astype(np.float32)
                / 10.0
            )
            out[:, start + 6 : start + 9] = (
                np.clip(out[:, start + 6 : start + 9] * 1000.0, -65500.0, 65500.0).astype(np.float16).astype(np.float32)
                / 1000.0
            )
            out[:, start + 9 : start + 15] = out[:, start + 9 : start + 15].astype(np.float16).astype(np.float32)
            boost_byte = np.clip(np.round(out[:, start + 15] * 2.55), 0.0, 255.0).astype(np.float16).astype(np.float32)
            out[:, start + 15] = boost_byte / 2.55
        return out
    if mode in ("unit_pos", "unit_pos_f16"):
        for start in (0, 9, 25):
            out[:, start : start + 3] = np.round(out[:, start : start + 3])
    if mode in ("float16", "unit_pos_f16"):
        out = out.astype(np.float16).astype(np.float32)
    return out
