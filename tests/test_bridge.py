#!/usr/bin/env python3
"""Pure Python 3 stdlib (ctypes) tests & benchmark for rl_physics_bridge.

Also validates numpy zero-copy fast paths when numpy is installed (e.g. in Colab).
"""

from __future__ import annotations

import ctypes
import math
import os
import struct
import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PYTHON_DIR = REPO_ROOT / "python"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

from rl_physics_bridge import (  # noqa: E402
    BOT_DIAMOND,
    HAS_NUMPY,
    MODE_FREEPLAY,
    MODE_SOCCAR,
    RLBallState,
    RLBatchConfig,
    RLBatchEnv,
    RLCarInput,
    RLCarState,
    RLNNPolicy,
    RLPhysicsWorld,
    RL_ACT_CHANNELS,
    RL_ACT_LOGITS_DIM,
    RL_ACT_LOGITS_DIM_V2,
    RL_OBS_DIM,
    RL_OBS_DIM_V2,
    RL_OBS_DIM_V3,
    find_library_path,
    load_library,
)
from train_v5_foresight import (  # noqa: E402
    RLNN_ACT_RELU,
    RLNN_MAGIC,
    RLNN_VERSION_V2,
    mirror_obs88_and_idx,
    pack_rlnn_v3,
)

CAR_RESTING_Z = 17.01
BALL_RADIUS = 92.75
ALL_PADS_MASK = (1 << 34) - 1


def _quat_mul(
    a: tuple[float, float, float, float], b: tuple[float, float, float, float]
) -> tuple[float, float, float, float]:
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )


def _quat_from_axis_angle(
    axis: tuple[float, float, float], angle: float
) -> tuple[float, float, float, float]:
    h = 0.5 * angle
    s = math.sin(h)
    return (axis[0] * s, axis[1] * s, axis[2] * s, math.cos(h))


def euler_to_quat(pitch: float, yaw: float, roll: float) -> tuple[float, float, float, float]:
    """Match rl::Quat::FromEuler(pitch, yaw, roll) in src/math/quat.hpp."""
    qy = _quat_from_axis_angle((0.0, 0.0, 1.0), yaw)
    qp = _quat_from_axis_angle((0.0, -1.0, 0.0), pitch)
    qr = _quat_from_axis_angle((1.0, 0.0, 0.0), roll)
    return _quat_mul(_quat_mul(qy, qp), qr)


def test_single_world_determinism_and_kickoff() -> None:
    with RLPhysicsWorld(1, MODE_SOCCAR) as w1, RLPhysicsWorld(1, MODE_SOCCAR) as w2:
        assert w1.num_cars() == 2
        w1.reset_kickoff(1, 4)
        w2.reset_kickoff(1, 4)

        assert w1.tick_count() == 0
        assert w1.get_boost_pads_mask() == ALL_PADS_MASK
        assert w1.state_hash() == w2.state_hash()

        blue_in = RLCarInput(throttle=1.0, steer=0.25, boost=1)
        orange_in = RLCarInput(throttle=1.0, steer=-0.30)

        for _ in range(240):
            w1.set_input(0, blue_in)
            w1.set_input(1, orange_in)
            w2.set_input(0, blue_in)
            w2.set_input(1, orange_in)
            w1.step()
            w2.step()

        assert w1.tick_count() == 240
        assert w1.state_hash() == w2.state_hash()

        # Consume large boost pad 0 (-3072, -4096), verify mask changes, then reset_kickoff restores it
        cs = w1.get_car(0)
        cs.pos[0] = -3072.0
        cs.pos[1] = -4096.0
        cs.pos[2] = CAR_RESTING_Z
        cs.boost = 10.0
        w1.set_car(0, cs)
        w1.step_n(2)
        assert (w1.get_boost_pads_mask() & 1) == 0

        w1.reset_kickoff(1, 0)
        assert w1.tick_count() == 0
        assert w1.get_boost_pads_mask() == ALL_PADS_MASK


def test_physics_mechanics_smoke() -> None:
    with RLPhysicsWorld(1, MODE_FREEPLAY) as w:
        # 1. Flip torque & Z-damping
        cs = w.get_car(0)
        cs.pos[:] = [0.0, 0.0, 600.0]
        cs.vel[:] = [800.0, 0.0, 0.0]
        cs.ang_vel[:] = [0.0, 0.0, 0.0]
        cs.orient[:] = [0.0, 0.0, 0.0, 1.0]
        cs.on_ground = 0
        cs.has_jumped = 1
        cs.has_double_jumped = 0
        cs.has_flipped = 0
        cs.air_time_since_jump = 0.1
        w.set_car(0, cs)

        w.set_input(0, RLCarInput(pitch=-1.0, jump=1))
        w.step_n(30)  # 0.25s
        cs = w.get_car(0)
        assert cs.has_flipped == 1
        assert cs.vel[0] > 1100.0, f"expected flip speed > 1100, got {cs.vel[0]}"
        assert cs.vel[2] > -120.0, f"expected Z-damping vel_z > -120, got {cs.vel[2]}"

        # 2. Wavedash
        w.reset(1, MODE_FREEPLAY)
        cs = w.get_car(0)
        cs.pos[:] = [0.0, -2000.0, 28.0]
        cs.vel[:] = [600.0, 0.0, -60.0]
        cs.orient[:] = list(euler_to_quat(0.15, 0.0, 0.0))
        cs.on_ground = 0
        cs.has_jumped = 1
        cs.has_double_jumped = 0
        cs.has_flipped = 0
        cs.air_time_since_jump = 0.2
        w.set_car(0, cs)

        w.set_input(0, RLCarInput(throttle=1.0, pitch=-1.0, jump=1))
        w.step_n(1)
        w.set_input(0, RLCarInput(throttle=1.0, pitch=0.0, jump=0))
        w.step_n(30)
        cs = w.get_car(0)
        assert cs.vel[0] > 950.0, f"expected wavedash vel_x > 950, got {cs.vel[0]}"
        assert cs.on_ground == 1

        # 3. Boost acceleration & consumption (use Soccar where boost is finite)
        w.reset(1, MODE_SOCCAR)
        cs = w.get_car(0)
        start_boost = cs.boost
        w.set_input(0, RLCarInput(throttle=1.0, boost=1))
        w.step_n(30)  # 0.25s
        cs = w.get_car(0)
        speed = math.hypot(cs.vel[0], cs.vel[1])
        assert cs.boost < start_boost - 5.0, f"expected boost drop, got {cs.boost} from {start_boost}"
        assert speed > 400.0, f"expected speed > 400, got {speed}"
        w.reset(1, MODE_FREEPLAY)

        # 4. Car-ball extra impulse
        w.reset(1, MODE_FREEPLAY)
        cs = w.get_car(0)
        cs.pos[:] = [-220.0, 0.0, CAR_RESTING_Z]
        cs.vel[:] = [1500.0, 0.0, 0.0]
        cs.orient[:] = [0.0, 0.0, 0.0, 1.0]
        cs.on_ground = 1
        w.set_car(0, cs)

        bs = w.get_ball()
        bs.pos[:] = [0.0, 0.0, BALL_RADIUS]
        bs.vel[:] = [0.0, 0.0, 0.0]
        w.set_ball(bs)

        w.set_input(0, RLCarInput(throttle=1.0))
        touched = False
        max_impulse = 0.0
        for _ in range(30):
            w.step()
            ev = w.get_events()
            if ev.num_ball_touches > 0:
                touched = True
                max_impulse = ev.max_ball_impulse
                assert ev.last_touch_car_id == 0
                assert ev.last_touch_team == 0
                break
        assert touched, "Car did not touch ball"
        assert max_impulse > 1000.0, f"Expected extra impulse > 1000, got {max_impulse}"
        bs = w.get_ball()
        assert bs.vel[0] > 1500.0, f"Expected ball speed > 1500, got {bs.vel[0]}"

        # 5. Analog powerslide rise (5/s) & fall (2/s)
        w.reset(1, MODE_FREEPLAY)
        w.set_input(0, RLCarInput(throttle=1.0, steer=1.0, handbrake=1))
        w.step_n(12)  # 0.1s -> ~0.5
        cs = w.get_car(0)
        assert abs(cs.handbrake_val - 0.5) < 0.05, f"got {cs.handbrake_val}"

        w.set_input(0, RLCarInput(throttle=1.0, handbrake=0))
        w.step_n(12)  # 0.1s -> ~0.3
        cs = w.get_car(0)
        assert abs(cs.handbrake_val - 0.3) < 0.05, f"got {cs.handbrake_val}"


def test_obs_symmetry() -> None:
    with RLPhysicsWorld(1, MODE_SOCCAR) as w:
        qb = euler_to_quat(0.15, 0.7, -0.25)
        # R_z(pi) = (0, 0, 1, 0): (0,0,1,0) * (x,y,z,w) = (-y, x, w, -z)
        qo = (-qb[1], qb[0], qb[3], -qb[2])

        blue = w.get_car(0)
        blue.pos[:] = [-800.0, -1500.0, 220.0]
        blue.vel[:] = [450.0, 900.0, 120.0]
        blue.ang_vel[:] = [0.8, -1.4, 2.1]
        blue.orient[:] = list(qb)
        blue.boost = 64.0
        blue.team = 0
        blue.on_ground = 0
        blue.has_jumped = 1
        blue.air_time_since_jump = 0.5

        orange = w.get_car(1)
        orange.pos[:] = [800.0, 1500.0, 220.0]
        orange.vel[:] = [-450.0, -900.0, 120.0]
        orange.ang_vel[:] = [-0.8, 1.4, 2.1]
        orange.orient[:] = list(qo)
        orange.boost = 64.0
        orange.team = 1
        orange.on_ground = 0
        orange.has_jumped = 1
        orange.air_time_since_jump = 0.5

        ball = w.get_ball()
        ball.pos[:] = [0.0, 0.0, BALL_RADIUS]
        ball.vel[:] = [0.0, 0.0, 0.0]
        w.set_ball(ball)
        w.set_car(0, blue)
        w.set_car(1, orange)

        obs_b = w.build_obs(0)
        obs_o = w.build_obs(1)
        assert len(obs_b) == RL_OBS_DIM and len(obs_o) == RL_OBS_DIM
        for i in range(RL_OBS_DIM):
            assert abs(float(obs_b[i]) - float(obs_o[i])) < 1e-5, (
                f"obs mismatch at idx {i}: {obs_b[i]} vs {obs_o[i]}"
            )


def test_batch_stepping_and_autoreset() -> None:
    cfg = RLBatchConfig(
        num_envs=2,
        team_size=1,
        tick_skip=8,
        max_episode_ticks=10,
        seed=42,
    )
    with RLBatchEnv(cfg) as env:
        obs = env.reset()
        assert len(obs) == 2 and len(obs[0]) == 2 and len(obs[0][0]) == RL_OBS_DIM

        acts = [
            [[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0] * RL_ACT_CHANNELS]
            for _ in range(2)
        ]
        obs1, rew1, done1, info1 = env.step(acts)
        assert list(done1) == [0, 0]
        obs2, rew2, done2, info2 = env.step(acts)
        assert list(done2) == [2, 2], f"Expected timeout done=2, got {list(done2)}"
        # Auto-reset puts ball back at center and restores all 6 large boost pads
        for e in range(2):
            assert abs(float(obs2[e][0][0])) < 1e-5
            assert abs(float(obs2[e][0][1])) < 1e-5
            for p in range(46, 52):
                assert abs(float(obs2[e][0][p]) - 1.0) < 1e-6

    # Goal + auto-reset test using StraightCenter kickoff seed
    chosen_seed = None
    for s in range(50):
        with RLBatchEnv(
            num_envs=1, team_size=1, tick_skip=8, max_episode_ticks=2400, seed=s
        ) as probe:
            o = probe.reset()
            if abs(float(o[0][0][9])) < 1e-4 and float(o[0][0][10]) < -0.8:
                chosen_seed = s
                break
    assert chosen_seed is not None, "Failed to find StraightCenter kickoff seed"

    with RLBatchEnv(
        num_envs=1, team_size=1, tick_skip=8, max_episode_ticks=2400, seed=chosen_seed
    ) as genv:
        genv.reset()
        acts = [
            [
                [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ]
        ]
        scored = False
        for _ in range(300):
            obs, rew, done, info = genv.step(acts)
            if int(done[0]) == 1:
                scored = True
                assert abs(float(info[0][0]) - 1.0) < 1e-6
                assert abs(float(info[0][1])) < 1e-6
                assert float(rew[0][0]) > 9.0
                assert float(rew[0][1]) < -9.0
                # Auto-reset back to center
                assert abs(float(obs[0][0][0])) < 1e-5
                assert abs(float(obs[0][0][1])) < 1e-5
                break
        assert scored, "Blue did not score on StraightCenter kickoff"


def test_rlnn_policy_roundtrip() -> None:
    in_dim, hid_dim, out_dim = RL_OBS_DIM, 16, RL_ACT_LOGITS_DIM
    w0 = [0.03 * ((i % 11) - 5) for i in range(hid_dim * in_dim)]
    b0 = [0.05 * (o % 4) for o in range(hid_dim)]
    w1 = [0.04 * ((i % 7) - 3) for i in range(out_dim * hid_dim)]
    b1 = [0.0] * out_dim
    # Force deterministic argmax outputs
    b1[2] = 5.0   # throttle = +1
    b1[4] = 5.0   # steer = 0
    b1[6] = 5.0   # pitch = -1
    b1[16] = 5.0  # jump = 1
    b1[17] = 5.0  # boost = 0
    b1[20] = 5.0  # handbrake = 1

    blob = bytearray()
    blob.extend(struct.pack("<6I", 0x4E4E4C52, 1, RL_OBS_DIM, RL_ACT_LOGITS_DIM, 2, 1))
    blob.extend(struct.pack("<2I", in_dim, hid_dim))
    blob.extend(struct.pack(f"<{len(w0)}f", *w0))
    blob.extend(struct.pack(f"<{len(b0)}f", *b0))
    blob.extend(struct.pack("<2I", hid_dim, out_dim))
    blob.extend(struct.pack(f"<{len(w1)}f", *w1))
    blob.extend(struct.pack(f"<{len(b1)}f", *b1))

    obs = [0.02 * ((i % 5) - 2) for i in range(RL_OBS_DIM)]
    hid = [
        max(0.0, b0[o] + sum(w0[o * in_dim + i] * obs[i] for i in range(in_dim)))
        for o in range(hid_dim)
    ]
    ref_logits = [
        b1[o] + sum(w1[o * hid_dim + i] * hid[i] for i in range(hid_dim))
        for o in range(out_dim)
    ]

    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tf:
        tf.write(blob)
        tmp_path = Path(tf.name)
    try:
        with RLNNPolicy(tmp_path) as pol:
            got_logits = pol.forward_logits(obs)
            max_diff = max(abs(a - float(b)) for a, b in zip(ref_logits, got_logits))
            assert max_diff < 1e-5, f"max_diff={max_diff}"
            ci = pol.eval_input(obs)
            assert abs(ci.throttle - 1.0) < 1e-6
            assert abs(ci.steer - 0.0) < 1e-6
            assert abs(ci.pitch - (-1.0)) < 1e-6
            assert ci.jump == 1 and ci.boost == 0 and ci.handbrake == 1
    finally:
        tmp_path.unlink(missing_ok=True)


def test_numpy_fast_path_if_available() -> None:
    if not HAS_NUMPY:
        return
    import numpy as np  # type: ignore

    with RLBatchEnv(
        num_envs=4, team_size=1, tick_skip=8, max_episode_ticks=3600, seed=123
    ) as env:
        obs = env.reset()
        assert isinstance(obs, np.ndarray)
        assert obs.dtype == np.float32 and obs.shape == (4, 2, RL_OBS_DIM)
        acts = np.zeros((4, 2, RL_ACT_CHANNELS), dtype=np.float32)
        acts[:, :, 0] = 1.0
        nobs, rew, done, info = env.step(acts, copy=False)
        assert isinstance(nobs, np.ndarray) and nobs.flags["C_CONTIGUOUS"]
        assert rew.dtype == np.float32 and rew.shape == (4, 2)
        assert done.dtype == np.uint8 and done.shape == (4,)
        assert info.dtype == np.float32 and info.shape == (4, 4)


def test_obs64_and_obs88_symmetry_and_lr_mirror() -> None:
    # 1. build_obs64 & build_obs88 consistency + Blue<->Orange R_z(pi) symmetry
    prev_act = [0.5, -0.25, 0.75, -0.5, 0.25, 1.0, 0.0, 1.0]
    opp_prev_blue = [-200.0, -450.0, 60.0]
    opp_prev_orange = [200.0, 450.0, 60.0]

    qb = euler_to_quat(0.18, 0.65, -0.32)
    qo = (-qb[1], qb[0], qb[3], -qb[2])  # R_z(pi) * qb

    with RLPhysicsWorld(1, MODE_SOCCAR) as w, RLPhysicsWorld(1, MODE_SOCCAR) as w_mir:
        for world, pad_pos in ((w, [-3072.0, -4096.0, CAR_RESTING_Z]), (w_mir, [3072.0, 4096.0, CAR_RESTING_Z])):
            c0 = world.get_car(0)
            c0.pos[:] = pad_pos
            c0.boost = 0.0
            world.set_car(0, c0)
            world.step_n(1)

        def setup_car(car: RLCarState, pos: list[float], vel: list[float], ang: list[float], q: tuple[float, float, float, float], team: int) -> RLCarState:
            car.pos[:] = pos
            car.vel[:] = vel
            car.ang_vel[:] = ang
            car.orient[:] = list(q)
            car.boost = 52.0
            car.team = team
            car.on_ground = 0
            car.has_jumped = 1
            car.air_time_since_jump = 0.45
            return car

        b_pos, b_vel, b_ang = [-750.0, -1400.0, 240.0], [520.0, 880.0, 160.0], [0.7, -1.2, 1.9]
        o_pos, o_vel, o_ang = [750.0, 1400.0, 240.0], [-520.0, -880.0, 160.0], [-0.7, 1.2, 1.9]

        w.set_car(0, setup_car(w.get_car(0), b_pos, b_vel, b_ang, qb, 0))
        w.set_car(1, setup_car(w.get_car(1), o_pos, o_vel, o_ang, qo, 1))
        w_mir.set_car(0, setup_car(w_mir.get_car(0), b_pos, b_vel, b_ang, qb, 0))
        w_mir.set_car(1, setup_car(w_mir.get_car(1), o_pos, o_vel, o_ang, qo, 1))

        ball = w.get_ball()
        ball.pos[:] = [320.0, 2800.0, 450.0]
        ball.vel[:] = [-150.0, 1950.0, 280.0]
        w.set_ball(ball)

        ball_m = w_mir.get_ball()
        ball_m.pos[:] = [-320.0, -2800.0, 450.0]
        ball_m.vel[:] = [150.0, -1950.0, 280.0]
        w_mir.set_ball(ball_m)

        obs52 = [float(v) for v in w.build_obs(0)]
        obs64 = [float(v) for v in w.build_obs64(0, prev_act)]
        obs88_b = [float(v) for v in w.build_obs88(0, prev_act, opp_prev_blue)]
        obs88_o = [float(v) for v in w_mir.build_obs88(1, prev_act, opp_prev_orange)]
        obs88_none = [float(v) for v in w.build_obs88(0, prev_act, None)]

        assert len(obs64) == RL_OBS_DIM_V2
        assert len(obs88_b) == RL_OBS_DIM_V3
        for i in range(RL_OBS_DIM):
            assert abs(obs64[i] - obs52[i]) < 1e-6
        for i in range(RL_OBS_DIM_V2):
            assert abs(obs88_b[i] - obs64[i]) < 1e-6
        for i in range(RL_OBS_DIM_V3):
            assert math.isfinite(obs88_b[i])
            assert abs(obs88_b[i] - obs88_o[i]) < 1e-5, f"R_z(pi) mismatch at {i}: {obs88_b[i]} vs {obs88_o[i]}"
        assert obs88_none[84:87] == [0.0, 0.0, 0.0]
        assert any(abs(v) > 0.05 for v in obs88_b[84:87])

    # 2. Left<->Right mirror flip_cols + pad swap check against train_v5_foresight.mirror_obs88_and_idx
    p, yaw, roll = 0.22, 0.85, -0.35
    q_orig = euler_to_quat(p, yaw, roll)
    q_lr = euler_to_quat(p, math.pi - yaw, -roll)
    opp_p, opp_yaw, opp_roll = -0.15, -1.1, 0.25
    oq_orig = euler_to_quat(opp_p, opp_yaw, opp_roll)
    oq_lr = euler_to_quat(opp_p, math.pi - opp_yaw, -opp_roll)

    act_orig = [0.75, -0.5, 0.25, 0.5, -0.75, 1.0, 0.0, 1.0]
    act_lr = [0.75, 0.5, 0.25, -0.5, 0.75, 1.0, 0.0, 1.0]
    ov_orig = [300.0, -400.0, 150.0]
    ov_lr = [-300.0, -400.0, 150.0]

    with RLPhysicsWorld(1, MODE_SOCCAR) as wa, RLPhysicsWorld(1, MODE_SOCCAR) as wb:
        # Consume left large pad (-3072, -4096) in wa and right large pad (+3072, -4096) in wb
        for world, px in ((wa, -3072.0), (wb, 3072.0)):
            c0 = world.get_car(0)
            c0.pos[:] = [px, -4096.0, CAR_RESTING_Z]
            c0.boost = 0.0
            world.set_car(0, c0)
            world.step_n(1)

        def set_asym(world: RLPhysicsWorld, sx: float, cq: tuple[float, float, float, float], oq: tuple[float, float, float, float]) -> None:
            c0 = world.get_car(0)
            c0.pos[:] = [sx * -1100.0, -1800.0, 320.0]
            c0.vel[:] = [sx * 640.0, 920.0, 140.0]
            c0.ang_vel[:] = [0.6, sx * -1.1, sx * 1.7]
            c0.orient[:] = list(cq)
            c0.boost = 44.0
            c0.on_ground = 0
            c0.has_jumped = 1
            c0.air_time_since_jump = 0.35
            world.set_car(0, c0)

            c1 = world.get_car(1)
            c1.pos[:] = [sx * 950.0, 1600.0, 180.0]
            c1.vel[:] = [sx * -410.0, -720.0, 90.0]
            c1.ang_vel[:] = [-0.4, sx * 0.9, sx * -1.2]
            c1.orient[:] = list(oq)
            c1.boost = 77.0
            world.set_car(1, c1)

            bs = world.get_ball()
            bs.pos[:] = [sx * 480.0, 900.0, 380.0]
            bs.vel[:] = [sx * 510.0, 1300.0, 220.0]
            world.set_ball(bs)

        set_asym(wa, 1.0, q_orig, oq_orig)
        set_asym(wb, -1.0, q_lr, oq_lr)

        obs_a = [float(v) for v in wa.build_obs88(0, act_orig, ov_orig)]
        obs_b = [float(v) for v in wb.build_obs88(0, act_lr, ov_lr)]
        mirrored_a, mir_idx = mirror_obs88_and_idx(obs_a, 1)
        assert isinstance(mir_idx, int) and 0 <= mir_idx < RL_ACT_LOGITS_DIM_V2
        for i in range(RL_OBS_DIM_V3):
            assert abs(float(mirrored_a[i]) - obs_b[i]) < 1e-5, (
                f"L/R mirror mismatch at idx {i}: {mirrored_a[i]} vs {obs_b[i]}"
            )


def test_rlnn_v3_warmstart_parity_and_bounds() -> None:
    width = 256
    # Deterministic small v2 weights (64 -> 256x3 + LN -> 90) and warm-started v3 (88 -> 256x3 + LN -> 90)
    w1_v2 = [0.02 * (((o * 64 + i) % 9) - 4) for o in range(width) for i in range(RL_OBS_DIM_V2)]
    b1 = [0.01 * ((o % 5) - 2) for o in range(width)]
    ln1_w = [1.0 + 0.01 * (o % 7) for o in range(width)]
    ln1_b = [-0.02 + 0.005 * (o % 9) for o in range(width)]

    hid_w = [0.015 * (((o * width + i) % 11) - 5) for o in range(width) for i in range(width)]
    hid_b = [0.01 * ((o % 7) - 3) for o in range(width)]
    ln_w = [0.95 + 0.01 * (o % 5) for o in range(width)]
    ln_b = [0.01 * ((o % 3) - 1) for o in range(width)]

    out_w = [0.02 * (((o * width + i) % 13) - 6) for o in range(RL_ACT_LOGITS_DIM_V2) for i in range(width)]
    out_b = [0.02 * ((o % 11) - 5) for o in range(RL_ACT_LOGITS_DIM_V2)]

    v2_blob = bytearray()
    v2_blob.extend(struct.pack("<6I", RLNN_MAGIC, RLNN_VERSION_V2, RL_OBS_DIM_V2, RL_ACT_LOGITS_DIM_V2, 4, RLNN_ACT_RELU))
    for in_d, out_d, w, b, lw, lb in (
        (RL_OBS_DIM_V2, width, w1_v2, b1, ln1_w, ln1_b),
        (width, width, hid_w, hid_b, ln_w, ln_b),
        (width, width, hid_w, hid_b, ln_w, ln_b),
    ):
        v2_blob.extend(struct.pack("<2I", in_d, out_d))
        v2_blob.extend(struct.pack(f"<{len(w)}f", *w))
        v2_blob.extend(struct.pack(f"<{len(b)}f", *b))
        v2_blob.extend(struct.pack(f"<{len(lw)}f", *lw))
        v2_blob.extend(struct.pack(f"<{len(lb)}f", *lb))
    v2_blob.extend(struct.pack("<2I", width, RL_ACT_LOGITS_DIM_V2))
    v2_blob.extend(struct.pack(f"<{len(out_w)}f", *out_w))
    v2_blob.extend(struct.pack(f"<{len(out_b)}f", *out_b))

    w1_v3: list[float] = []
    for o in range(width):
        row = w1_v2[o * RL_OBS_DIM_V2 : (o + 1) * RL_OBS_DIM_V2]
        w1_v3.extend(row)
        w1_v3.extend([0.0] * (RL_OBS_DIM_V3 - RL_OBS_DIM_V2))

    v3_blob = pack_rlnn_v3(
        [
            (RL_OBS_DIM_V3, width, w1_v3, b1, ln1_w, ln1_b),
            (width, width, hid_w, hid_b, ln_w, ln_b),
            (width, width, hid_w, hid_b, ln_w, ln_b),
        ],
        (width, RL_ACT_LOGITS_DIM_V2, out_w, out_b),
    )

    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as f2, tempfile.NamedTemporaryFile(
        suffix=".bin", delete=False
    ) as f3:
        f2.write(v2_blob)
        f3.write(v3_blob)
        p2, p3 = Path(f2.name), Path(f3.name)

    lib = load_library()
    obs88 = [0.05 * ((i % 9) - 4) for i in range(RL_OBS_DIM_V2)] + [
        1.5 if (i % 2 == 0) else -1.5 for i in range(RL_OBS_DIM_V3 - RL_OBS_DIM_V2)
    ]
    obs64 = obs88[:RL_OBS_DIM_V2]
    try:
        with RLNNPolicy(p2) as pol2, RLNNPolicy(p3) as pol3:
            c_obs88 = (ctypes.c_float * RL_OBS_DIM_V3)(*obs88)
            c_obs64 = (ctypes.c_float * RL_OBS_DIM_V2)(*obs64)
            log2 = (ctypes.c_float * RL_ACT_LOGITS_DIM_V2)()
            log3 = (ctypes.c_float * RL_ACT_LOGITS_DIM_V2)()
            assert lib.rl_nn_forward_logits(pol2._require_handle(), c_obs64, log2) == 0
            assert lib.rl_nn_forward_logits(pol3._require_handle(), c_obs88, log3) == 0
            max_diff = max(abs(float(log2[i]) - float(log3[i])) for i in range(RL_ACT_LOGITS_DIM_V2))
            assert max_diff < 1e-5, f"warmstart logits max_diff={max_diff}"

            ci2 = pol2.eval_input_v2(obs64, temperature=0.0, rng_state=7)
            ci3 = pol3.eval_input_v3(obs88, temperature=0.0, rng_state=7)
            assert abs(ci2.throttle - ci3.throttle) < 1e-6
            assert abs(ci2.steer - ci3.steer) < 1e-6
            assert ci2.jump == ci3.jump and ci2.boost == ci3.boost

            # Cross-version rejection
            rejected_v2_on_v3 = False
            try:
                pol3.eval_input_v2(obs64)
            except (ValueError, RuntimeError):
                rejected_v2_on_v3 = True
            assert rejected_v2_on_v3, "eval_input_v2 must reject v3 handle"

            rejected_v3_on_v2 = False
            try:
                pol2.eval_input_v3(obs88)
            except (ValueError, RuntimeError):
                rejected_v3_on_v2 = True
            assert rejected_v3_on_v2, "eval_input_v3 must reject v2 handle"
    finally:
        p2.unlink(missing_ok=True)
        p3.unlink(missing_ok=True)


def test_v5_batch_smoke_and_multithread_determinism() -> None:
    lib = load_library()
    num_envs = 12
    cars_per_env = 2
    cfg = RLBatchConfig(
        num_envs=num_envs,
        team_size=1,
        tick_skip=4,
        max_episode_ticks=24,
        seed=909,
    )

    def run_trace(threads: str) -> tuple[list[float], list[float], list[int], list[float], list[float], list[int]]:
        prev = os.environ.get("RL_BATCH_THREADS")
        os.environ["RL_BATCH_THREADS"] = threads
        try:
            b_sp = lib.rl_batch_create(ctypes.byref(cfg))
            b_scr = lib.rl_batch_create(ctypes.byref(cfg))
            assert b_sp and b_scr
            try:
                obs = (ctypes.c_float * (num_envs * cars_per_env * RL_OBS_DIM_V3))()
                acts_sp = (ctypes.c_float * (num_envs * cars_per_env * RL_ACT_CHANNELS))()
                acts_s0 = (ctypes.c_float * (num_envs * RL_ACT_CHANNELS))()
                rew = (ctypes.c_float * (num_envs * cars_per_env))()
                done = (ctypes.c_uint8 * num_envs)()
                info = (ctypes.c_float * (num_envs * 4))()
                for e in range(num_envs):
                    acts_sp[(e * 2 + 0) * RL_ACT_CHANNELS + 0] = 1.0
                    acts_sp[(e * 2 + 1) * RL_ACT_CHANNELS + 0] = 1.0
                    acts_sp[(e * 2 + 1) * RL_ACT_CHANNELS + 6] = 1.0
                    acts_s0[e * RL_ACT_CHANNELS + 0] = 1.0

                assert lib.rl_batch_reset_v5(b_sp, obs) == 0
                sp_o = [float(v) for v in obs]
                sp_r: list[float] = []
                sp_d: list[int] = []
                for _ in range(10):
                    assert lib.rl_batch_step_v5(b_sp, acts_sp, obs, rew, done, info) == 0
                    sp_o.extend(float(v) for v in obs)
                    sp_r.extend(float(v) for v in rew)
                    sp_d.extend(int(v) for v in done)

                assert lib.rl_batch_reset_v5(b_scr, obs) == 0
                scr_o = [float(v) for v in obs]
                scr_r: list[float] = []
                scr_d: list[int] = []
                for _ in range(10):
                    assert lib.rl_batch_step_scripted_v5(b_scr, acts_s0, BOT_DIAMOND, obs, rew, done, info) == 0
                    scr_o.extend(float(v) for v in obs)
                    scr_r.extend(float(v) for v in rew)
                    scr_d.extend(int(v) for v in done)
                return sp_o, sp_r, sp_d, scr_o, scr_r, scr_d
            finally:
                lib.rl_batch_destroy(b_sp)
                lib.rl_batch_destroy(b_scr)
        finally:
            if prev is None:
                os.environ.pop("RL_BATCH_THREADS", None)
            else:
                os.environ["RL_BATCH_THREADS"] = prev

    t1 = run_trace("1")
    t4 = run_trace("4")
    assert all(math.isfinite(v) for v in t1[0])
    assert all(math.isfinite(v) for v in t1[3])
    assert t1 == t4, "V5 batch outputs differ between RL_BATCH_THREADS=1 and 4"


def run_benchmark() -> tuple[float, float]:
    num_envs = 64
    tick_skip = 8
    steps = 200
    with RLBatchEnv(
        num_envs=num_envs,
        team_size=1,
        tick_skip=tick_skip,
        max_episode_ticks=3600,
        seed=99,
    ) as env:
        env.reset_into()
        if HAS_NUMPY:
            import numpy as np  # type: ignore

            acts = np.zeros((num_envs, 2, RL_ACT_CHANNELS), dtype=np.float32)
            acts[:, :, 0] = 1.0
            acts[:, :, 6] = 1.0
        else:
            acts = env.act_buf
            for e in range(num_envs):
                for c in range(2):
                    base = (e * 2 + c) * RL_ACT_CHANNELS
                    acts[base + 0] = 1.0
                    acts[base + 6] = 1.0

        t0 = time.perf_counter()
        for _ in range(steps):
            env.step_into(acts, include_info=False)
        dt = max(1e-9, time.perf_counter() - t0)

    env_steps = num_envs * steps
    physics_ticks = env_steps * tick_skip
    env_sps = env_steps / dt
    tick_sps = physics_ticks / dt
    return env_sps, tick_sps


def main() -> int:
    lib_path = find_library_path()
    print(f"[test_bridge.py] library={lib_path} HAS_NUMPY={HAS_NUMPY}")

    tests = [
        ("single_world_determinism_and_kickoff", test_single_world_determinism_and_kickoff),
        ("physics_mechanics_smoke", test_physics_mechanics_smoke),
        ("obs_symmetry", test_obs_symmetry),
        ("obs64_and_obs88_symmetry_and_lr_mirror", test_obs64_and_obs88_symmetry_and_lr_mirror),
        ("batch_stepping_and_autoreset", test_batch_stepping_and_autoreset),
        ("rlnn_policy_roundtrip", test_rlnn_policy_roundtrip),
        ("rlnn_v3_warmstart_parity_and_bounds", test_rlnn_v3_warmstart_parity_and_bounds),
        ("v5_batch_smoke_and_multithread_determinism", test_v5_batch_smoke_and_multithread_determinism),
        ("numpy_fast_path_if_available", test_numpy_fast_path_if_available),
    ]
    for name, fn in tests:
        t0 = time.perf_counter()
        fn()
        print(f"  [PASS] {name} ({(time.perf_counter() - t0) * 1e3:.1f} ms)")

    env_sps, tick_sps = run_benchmark()
    print(
        f"  [BENCH] 64x1v1 tick_skip=8: {env_sps:,.1f} env_steps/s | "
        f"{tick_sps:,.1f} physics_ticks/s"
    )
    print("[test_bridge.py] ALL PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
