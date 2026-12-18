"""Offline counterexamples for the RocketIDM BC audit. Run from the repo root.

python -m diagnostics.bc_readiness_probe
Requires RocketSim, torch, numpy, rlgym and zstandard. No checkpoint or B2 access.
Printed results are synthetic checks, never estimates of human accuracy.
"""
import random
from pathlib import Path

import numpy as np
import torch
import RocketSim as rs

from production_b2 import b2_collect as base
from production_b2 import b2_human_eval as human
from production_b2.b2_collect_human_style import record_human_style_episode
from production_b2.b2_features import _detect_car_rb_updates_and_dt, extract_b2_features, shard_to_b2_inputs
from production_b2.b2_finetune_human import _patch_legacy_b2_episode
from production_b2.drift_sim_b2 import RS_COAST, RS_TABLE, TABLE, init_arena_from_state
from production_b2.kickoff_ballhit_test import sim_shot_approach
from production_b2.seq_idm import SeqIDM
from simulation import AGENTS, RocketSimEngine, pack_state, reset


def parity():
    """Encode existing simulator episodes under the stated exporter hypothesis."""
    rng = np.random.default_rng(42)
    reflection = np.diag([1., 1., -1.])
    turn = np.array([-1, -1, 1] * 3 + ([-1, -1, 1] * 5 + [1]) * 2, dtype=np.float32)
    count = 0
    active = np.zeros(106, bool)
    for path in sorted(Path("runs/bc-obs-rollouts").glob("episode*.npz")):
        with np.load(path) as ep:
            st = ep["states"].astype(np.float32)
        n = len(st)
        for off in (9, 25):
            ix = rng.choice(np.arange(1, n), size=n // 5, replace=False)
            st[ix, off:off+15] = st[ix-1, off:off+15]
        actors = rng.integers(0, 2, (n, 2, 5), dtype=np.uint8)
        hit = rng.integers(0, 2, n, dtype=np.int8)
        dt = (rng.choice([0, 4, 6, 7, 8, 9, 10, 11, 12, 18, 25], n) / 120).astype("f2").astype("f4")
        ref = extract_b2_features(st, actors, hit, dt, quantize_b2=True)
        assert np.isfinite(ref).all()
        count += 2 * (n - 1)
        active |= (ref != 0).any((0, 1))
        for reverse, team in enumerate(("blue", "orange")):
            raw = np.zeros((n, 70), np.float16)
            scale = np.repeat([1, 10, 1000], 3).astype(np.float32)
            raw[:, :9] = st[:, :9] * scale
            raw[:, 9], raw[:, 69] = hit, dt
            for i, offset in enumerate((10, 36)):
                p = i ^ reverse
                car = st[:, 9+16*p:25+16*p]
                block = raw[:, offset:offset+26]
                block[:, :9] = car[:, :9] * scale
                f, u = car[:, 9:12], car[:, 12:15]
                basis = np.stack([f, np.cross(u, f), u], 1)
                block[:, 9:18] = (reflection @ basis @ reflection).reshape(n, 9)
                block[:, 18] = np.rint(car[:, 15] * np.float32(2.55))
                block[:, 19:22] = 2 * rng.integers(0, 31, (n, 3)) + actors[:, p, :3]
                block[:, 22], block[:, 24] = actors[:, p, 3], actors[:, p, 4]
            decoded = shard_to_b2_inputs(raw, team)
            np.testing.assert_array_equal(extract_b2_features(*decoded), ref)
        other = np.ascontiguousarray(st[:, np.r_[0:9, 25:41, 9:25]] * turn)
        inverted = extract_b2_features(other, actors[:, ::-1], 1-hit, dt, quantize_b2=True)
        np.testing.assert_array_equal(inverted[:, ::-1], ref)
    if count:
        print("round trip player decisions", count, "channels exercised", active.sum())
        raw[5, 69] = np.nan
        bad = extract_b2_features(*shard_to_b2_inputs(raw, team))
        print("NaN dt at index 5 affected", np.isnan(bad).any((1, 2)).sum(), "of", len(bad))
    else:
        print("Skipping parity, runs/bc-obs-rollouts episodes absent")


def clocks():
    """Use distinguishable positions as markers of the true RB snapshot tick."""
    rng = np.random.default_rng(20261218)
    ticks = np.arange(301) * 8
    results = {"following": [], "preceding": []}
    for _ in range(500):
        nt = rng.choice(base.NATIVE_STEP_CHOICES, 1200, p=base.NATIVE_STEP_PROBS).cumsum()
        rows = np.r_[0, nt[nt < 2400], 2400]
        streams = []
        for _ in range(2):
            init = rng.integers(4, 11)
            gaps = rng.choice(base.CAR_RB_CHOICES, 300, p=base.CAR_RB_PROBS)
            streams.append(np.r_[0, init, init + gaps.cumsum()])
        for mode in results:
            ix = (np.searchsorted(rows, ticks) if mode == "following"
                  else np.searchsorted(rows, ticks, side="right") - 1)
            sampled = rows[ix]
            rb = np.stack([s[np.searchsorted(s, sampled, side="right") - 1] for s in streams], -1)
            x = np.repeat(rb[..., None], 3, -1).astype(np.float32)
            z = np.zeros_like(x[:-1])
            updated, dt = _detect_car_rb_updates_and_dt(
                x[:-1], x[1:], z, z, z, z, z, z, np.diff(sampled) / 120
            )
            true = np.diff(rb, axis=0)
            np.testing.assert_array_equal(true > 0, updated)
            overlap = (np.minimum(ticks[1:, None], rb[1:]) -
                       np.maximum(ticks[:-1, None], rb[:-1])).clip(0, 8)
            results[mode].append(np.stack([true, (dt * 120).round(), overlap], -1))
    for mode, entries in results.items():
        a = np.stack(entries)
        true, est, overlap = a[a[..., 0] > 0].T
        print(mode, "updates", len(true), "of", a[..., 0].size, "exact", (true == est).mean(),
              "MAE", abs(true - est).mean(), "p90", np.percentile(abs(true - est), 90),
              "no overlap", (overlap == 0).mean())


class Hops:
    """Two frames of vertical jump every 30 decisions. No Nexto weights needed."""
    controls = TABLE

    def __init__(self):
        self.t = 0

    def decide(self, *args, **kwargs):
        self.t += 1
        return np.full(2, 158 if (self.t - 1) % 30 in (10, 11) else 1)

    def sample(self, proposed, *args, **kwargs):
        return proposed


def jump_lags(eng):
    reset(eng)
    ctrl = np.zeros((2, 8), np.float32)
    for i in range(80):
        ctrl[:, 5] = float(8 <= i < 24 or 72 <= i < 80)
        eng.step(dict(zip(AGENTS, ctrl[:, None, :], strict=True)), {})
        if i in (71, 72, 79):
            cs = eng._cars[AGENTS[0]].get_state()
            flags, _ = base.extract_actor_flags(eng, ctrl, 0)
            print("tick index", i, "vz", cs.vel.z, "double", cs.has_double_jumped,
                  "actor", flags[0, 2], "air time", cs.air_time_since_jump)

    rng = np.random.default_rng(42)
    for mode in ("base", "human-style"):
        counts = np.zeros(279)
        lags = []
        candidates = 0
        for _ in range(20):
            bot = Hops()
            if mode == "base":
                ep = base.rollout_b2_episode(eng, bot, bot, 0, 0, 0, rng, counts)
                st, acts, _, dt = _patch_legacy_b2_episode(ep)
            else:
                ep = record_human_style_episode(eng, bot, bot, 300, 0, rng, counts)
                st, acts, dt = ep["b2_states"], ep["b2_actors"], ep["b2_dt"]
            for p, off in enumerate((9, 25)):
                pos = st[:, off:off + 3]
                vz = st[:, off + 5]
                dv = np.diff(vz)
                moving = np.linalg.norm(np.diff(pos, axis=0), axis=1) > 0.1
                ok = moving & (dt[1:] > 0.04) & (dt[1:] < 0.10)
                floor = (pos[:-1, 2] < 25) & (st[:-1, off + 14] > 0.9)
                impulses = floor & ok & (dv > 200) & (dv < 420)
                candidates += int(impulses.sum())
                ix = np.flatnonzero(impulses & (abs(vz[:-1]) < 25) & (vz[1:] > 200))
                ix = ix[(ix >= 2) & (ix + 2 < len(st) - 1)]
                active = acts[:, p, 0].astype(bool)
                rise = np.r_[False, ~active[:-1] & active[1:]]
                lags.append(rise[ix[:, None] + np.arange(-1, 3)])
        a = np.concatenate(lags)
        print(mode, "presses", int(counts[158] / 2), "impulses", candidates,
              "filtered", len(a), "rise lags -1/0/1/2", a.sum(0))


def touch_clock(eng):
    ctrl = np.zeros((2, 8), np.float32)
    inputs = dict(zip(AGENTS, ctrl[:, None, :], strict=True))
    for episode in range(2):
        reset(eng)
        team = 0
        cars = [eng._cars[key] for key in AGENTS]
        for hitter in (1, 0):
            for i, car in enumerate(cars):
                state = car.get_state()
                state.pos = rs.Vec(0, 0 if i == hitter else 3000, 100)
                state.vel = rs.Vec(500, 0, 0)
                car.set_state(state)
            ball = eng._arena.ball.get_state()
            ball.pos = rs.Vec(0, 0, 100)
            ball.vel = rs.Vec(0, 0, 0)
            eng._arena.ball.set_state(ball)
            for j in range(12):
                state = eng.step(inputs, {})
                _, team = base.extract_actor_flags(eng, ctrl, team)
                if j == 0 and hitter == 0:
                    hits = [c.get_state().ball_hit_info.tick_count_when_hit for c in cars]
                    print("episode", episode, "gym", state.tick_count, "arena", eng._arena.tick_count,
                          "blue/orange ticks", hits, "expected blue=0, got", team)


def simulator(eng):
    s = pack_state(reset(eng))
    anchor = eng._arena.clone()
    flags = np.zeros((2, 5))
    s[9:25] = [0, -3000, 17, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 33]
    s[25:41] = [0, 3000, 17, 0, 0, 0, 0, 0, 0, 0, -1, 0, 0, 0, 1, 33]

    def fresh():
        ar = anchor.clone()
        return ar, sorted(ar.get_cars(), key=lambda c: int(c.team))

    ar, cars = fresh()
    for _ in range(2):
        init_arena_from_state(ar, cars, s, flags)
        prev = cars[0].get_state().last_controls.jump
        cars[0].set_controls(RS_TABLE[158])
        ar.step(8)
        print("same visible anchor", "previous jump", prev, "vz", cars[0].get_state().vel.z)

    def sweep(order, isolated):
        ar, cars = fresh()
        vz = np.zeros(len(TABLE))
        for i in order:
            if isolated:
                ar, cars = fresh()
            human.set_arena_fast(ar, cars, s, flags)
            cars[0].set_controls(RS_TABLE[i])
            cars[1].set_controls(RS_COAST)
            ar.step(8)
            vz[i] = cars[0].get_state().vel.z
        return vz

    for isolated in (False, True):
        fwd = sweep(range(279), isolated)
        rev = sweep(reversed(range(279)), isolated)
        print("isolated", isolated, "jump bins lifting car", (fwd[TABLE[:, 5] > 0] > 100).sum(),
              "order changes >100 uu/s", (abs(fwd - rev) > 100).sum())

    def drive(throttle, steer, duration, jump=-1):
        ar, cars = fresh()
        init_arena_from_state(ar, cars, s, flags)
        cmd = rs.CarControls()
        cmd.throttle = throttle
        for t in range(8):
            cmd.steer = steer if t < duration else 0
            cmd.jump = t == jump
            cars[0].set_controls(cmd)
            ar.step(8)
        return cars[0].get_state().pos.as_numpy().copy()

    s[13] = 1300
    for a, b in [((1, .1, 8), (1, 0, 8)), ((1, .3, 1), (1, 0, 8)),
                 ((.4, 0, 8), (0, 0, 8)), ((1, 0, 8, 4), (1, 0, 8, 5))]:
        print("8-step xyz difference", a, b, drive(*a) - drive(*b))

    ar, cars = fresh()
    s[13] = 0
    s[:6] = [0, 0, 485, 0, 0, -500]
    s[9:12] = [0, -205, 17]
    touches = []
    ar.set_ball_touch_callback(lambda **kw: touches.append(kw["car"].id))
    out = sim_shot_approach(ar, cars, s[None], flags[None], np.full(14, 1 / 15),
                            [RS_COAST] * 14, [RS_COAST] * 14, 0, 8, np.zeros(3), 1.0)
    print("floor bounce", out, "touch callbacks", touches)

    s[9:15] = [0, -2000, 17, 0, 1200, 0]
    for steer in (.14, 0., .3):
        for ball_x in (3000, -155):
            s[:9] = [ball_x, -1220, 93, 0, 0, 0, 0, 0, 0]
            ar, cars = fresh()
            init_arena_from_state(ar, cars, s, flags)
            hits = []
            start_tick = ar.tick_count
            ar.set_ball_touch_callback(lambda **kw: hits.append(kw["arena"].tick_count - start_tick))
            cmd = rs.CarControls()
            cmd.throttle, cmd.steer = 1., steer
            cars[0].set_controls(cmd)
            ar.step(64)
            if ball_x == 3000:
                free_x = cars[0].get_state().pos.x
            else:
                ar.step(32)
                print("steer", steer, "unobstructed x at 64 ticks", free_x,
                      "grazing shot touch tick", hits[:1])


@torch.inference_mode()
def seams():
    torch.manual_seed(17)
    torch.set_num_threads(2)
    m = SeqIDM().eval()
    for length in (513, 960, 979):
        x = torch.randn(length, 106)
        full = m(x[None])[0]
        for overlap in (32, 100):
            tiled = m.predict_sequence(x, overlap=overlap)
            print("random model length", length, "margin", overlap,
                  "max logit delta", (full - tiled).abs().max().item(),
                  "argmax changes", (full.argmax(-1) != tiled.argmax(-1)).sum().item())


if __name__ == "__main__":
    random.seed(42)
    parity()
    clocks()
    seams()
    engine = RocketSimEngine(rlbot_delay=False)
    try:
        touch_clock(engine)
        simulator(engine)
        jump_lags(engine)
    finally:
        engine.close()
