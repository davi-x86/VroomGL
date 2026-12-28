#!/usr/bin/env python3
"""Pure-stdlib headless 1v1 match evaluator for C++ RLNN v1 policy binaries.

Evaluates a trained RLNN binary (e.g. artifacts/rl_policy.bin) directly through
librl_physics_c.so using C++ NNPolicy::Evaluate (greedy argmax), comparing it
against a fresh random-weight RLNN baseline, an optional older RLNN binary,
and in mirror self-play.
"""

from __future__ import annotations

import argparse
import math
import random
import struct
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, Optional, Sequence

_PY_DIR = Path(__file__).resolve().parent
if str(_PY_DIR) not in sys.path:
    sys.path.insert(0, str(_PY_DIR))

from rl_physics_bridge import (  # noqa: E402
    MODE_SOCCAR,
    RLCarInput,
    RLNNPolicy,
    RLPhysicsWorld,
    RL_ACT_LOGITS_DIM,
    RL_OBS_DIM,
)

RLNN_MAGIC = 0x4E4E4C52
RLNN_VERSION = 1
RLNN_ACT_RELU = 1


def make_random_rlnn_file(path: Path, seed: int = 12345) -> Path:
    """Create a deterministic untrained 52->128->128->21 RLNN v1 binary (pure stdlib)."""
    rng = random.Random(seed)
    dims = [(RL_OBS_DIM, 128), (128, 128), (128, RL_ACT_LOGITS_DIM)]
    buf = bytearray()
    buf.extend(
        struct.pack(
            "<6I",
            RLNN_MAGIC,
            RLNN_VERSION,
            RL_OBS_DIM,
            RL_ACT_LOGITS_DIM,
            len(dims),
            RLNN_ACT_RELU,
        )
    )
    for layer_idx, (in_d, out_d) in enumerate(dims):
        scale = (0.01 if layer_idx == len(dims) - 1 else math.sqrt(2.0 / in_d))
        weights = [rng.gauss(0.0, scale) for _ in range(in_d * out_d)]
        biases = [0.0] * out_d
        buf.extend(struct.pack("<2I", in_d, out_d))
        buf.extend(struct.pack(f"<{len(weights)}f", *weights))
        buf.extend(struct.pack(f"<{len(biases)}f", *biases))
    path.write_bytes(bytes(buf))
    return path


def run_head_to_head(
    blue_bin: Path,
    orange_bin: Optional[Path],
    *,
    num_episodes: int = 20,
    max_ticks: int = 3600,
    decision_skip: int = 8,
    lib_path: Optional[Path] = None,
    seed: int = 999,
) -> Dict[str, float]:
    """Run headless 1v1 episodes using C++ RLNNPolicy::eval_input (greedy argmax).

    If orange_bin is None, Orange plays uniform random discrete actions.
    """
    rng = random.Random(seed)
    goals_blue = 0
    goals_orange = 0
    timeouts = 0
    blue_touches = 0
    orange_touches = 0
    demos = 0
    boost_pickups = 0
    ball_speed_sum = 0.0
    ball_speed_samples = 0
    max_ball_speed = 0.0
    total_ticks = 0
    infer_calls = 0
    infer_time_sec = 0.0

    blue_pol = RLNNPolicy(blue_bin, lib_path=lib_path)
    orange_pol = RLNNPolicy(orange_bin, lib_path=lib_path) if orange_bin is not None else None
    try:
        with RLPhysicsWorld(1, MODE_SOCCAR, lib_path=lib_path) as world:
            for ep in range(num_episodes):
                world.reset_kickoff(1, ep % 5)
                blue_in = RLCarInput()
                orange_in = RLCarInput()

                for tick in range(max_ticks):
                    if tick % decision_skip == 0:
                        obs_b = world.build_obs(0)
                        t0 = time.perf_counter()
                        blue_in = blue_pol.eval_input(obs_b)
                        infer_time_sec += time.perf_counter() - t0
                        infer_calls += 1

                        if orange_pol is not None:
                            obs_o = world.build_obs(1)
                            orange_in = orange_pol.eval_input(obs_o)
                        else:
                            orange_in = RLCarInput(
                                throttle=rng.choice((-1.0, 0.0, 1.0)),
                                steer=rng.choice((-1.0, 0.0, 1.0)),
                                pitch=rng.choice((-1.0, 0.0, 1.0)),
                                yaw=rng.choice((-1.0, 0.0, 1.0)),
                                roll=rng.choice((-1.0, 0.0, 1.0)),
                                jump=rng.randint(0, 1),
                                boost=rng.randint(0, 1),
                                handbrake=rng.randint(0, 1),
                            )

                    world.set_input(0, blue_in)
                    world.set_input(1, orange_in)
                    world.step()
                    total_ticks += 1

                    ev = world.get_events()
                    if ev.num_ball_touches > 0:
                        if ev.num_ball_touches >= 2:
                            # Simultaneous kickoff pinch/50-50: split evenly
                            half = int(ev.num_ball_touches) // 2
                            blue_touches += half
                            orange_touches += int(ev.num_ball_touches) - half
                        elif ev.last_touch_team == 0:
                            blue_touches += 1
                        else:
                            orange_touches += 1
                    demos += int(ev.num_demos)
                    boost_pickups += int(ev.num_boost_pickups)

                    if tick % decision_skip == 0:
                        ball = world.get_ball()
                        spd = math.sqrt(
                            ball.vel[0] * ball.vel[0]
                            + ball.vel[1] * ball.vel[1]
                            + ball.vel[2] * ball.vel[2]
                        )
                        ball_speed_sum += spd
                        ball_speed_samples += 1
                        if spd > max_ball_speed:
                            max_ball_speed = spd

                    if ev.goal_scored:
                        if ev.scoring_team == 0:
                            goals_blue += 1
                        else:
                            goals_orange += 1
                        break
                else:
                    timeouts += 1
    finally:
        blue_pol.close()
        if orange_pol is not None:
            orange_pol.close()

    decided = goals_blue + goals_orange
    winrate = (goals_blue / decided) if decided > 0 else 0.5
    avg_ball_speed = ball_speed_sum / max(1, ball_speed_samples)
    avg_infer_us = (infer_time_sec / max(1, infer_calls)) * 1e6

    return {
        "episodes": float(num_episodes),
        "goals_blue": float(goals_blue),
        "goals_orange": float(goals_orange),
        "timeouts": float(timeouts),
        "winrate": winrate,
        "blue_touches": float(blue_touches),
        "orange_touches": float(orange_touches),
        "touches_per_ep": (blue_touches + orange_touches) / max(1, num_episodes),
        "blue_touches_per_ep": blue_touches / max(1, num_episodes),
        "avg_ball_speed": avg_ball_speed,
        "max_ball_speed": max_ball_speed,
        "boost_pickups": float(boost_pickups),
        "demos": float(demos),
        "avg_ep_seconds": (total_ticks / 120.0) / max(1, num_episodes),
        "avg_infer_us": avg_infer_us,
    }


def _fmt_summary(label: str, stats: Dict[str, float]) -> str:
    return (
        f"[{label}] eps={int(stats['episodes'])} "
        f"| goals(B/O)={int(stats['goals_blue'])}/{int(stats['goals_orange'])} "
        f"(timeouts={int(stats['timeouts'])}, WR={stats['winrate']*100:.1f}%) "
        f"| touches(B/O)={int(stats['blue_touches'])}/{int(stats['orange_touches'])} "
        f"({stats['blue_touches_per_ep']:.1f} B/ep) "
        f"| ball_spd avg={stats['avg_ball_speed']:.0f} max={stats['max_ball_speed']:.0f} uu/s "
        f"| boost={int(stats['boost_pickups'])} demos={int(stats['demos'])} "
        f"| avg_ep={stats['avg_ep_seconds']:.1f}s | C++ infer={stats['avg_infer_us']:.1f}us"
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Headless C++ RLNN v1 match evaluator (pure stdlib)."
    )
    parser.add_argument(
        "--policy",
        type=Path,
        default=Path("artifacts/rl_policy.bin"),
        help="Primary RLNN v1 policy binary to evaluate (Blue)",
    )
    parser.add_argument(
        "--opponent",
        type=Path,
        default=None,
        help="Optional comparison RLNN v1 policy binary (Orange)",
    )
    parser.add_argument("--episodes", type=int, default=20, help="Episodes per matchup")
    parser.add_argument("--max-ticks", type=int, default=3600, help="Max 120Hz ticks per episode")
    parser.add_argument("--decision-skip", type=int, default=8, help="Ticks between policy evals")
    parser.add_argument("--lib", type=Path, default=None, help="Path to librl_physics_c.so")
    args = parser.parse_args(argv)

    if not args.policy.is_file():
        print(f"[eval_policy] ERROR: policy not found: {args.policy}", file=sys.stderr)
        return 1

    print(
        f"[eval_policy] Evaluating {args.policy} ({args.policy.stat().st_size} bytes), "
        f"episodes={args.episodes}, max_ticks={args.max_ticks}, skip={args.decision_skip}"
    )

    # 1. vs random stochastic actions
    st_rand_act = run_head_to_head(
        args.policy,
        None,
        num_episodes=args.episodes,
        max_ticks=args.max_ticks,
        decision_skip=args.decision_skip,
        lib_path=args.lib,
    )
    print(_fmt_summary("vs RandomActions", st_rand_act))

    # 2. vs random-weight untrained RLNN binary
    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tf:
        rand_bin = Path(tf.name)
    try:
        make_random_rlnn_file(rand_bin, seed=12345)
        st_rand_nn = run_head_to_head(
            args.policy,
            rand_bin,
            num_episodes=args.episodes,
            max_ticks=args.max_ticks,
            decision_skip=args.decision_skip,
            lib_path=args.lib,
        )
        print(_fmt_summary("vs UntrainedNN  ", st_rand_nn))
    finally:
        rand_bin.unlink(missing_ok=True)

    # 3. vs mirror self-play
    st_mirror = run_head_to_head(
        args.policy,
        args.policy,
        num_episodes=args.episodes,
        max_ticks=args.max_ticks,
        decision_skip=args.decision_skip,
        lib_path=args.lib,
    )
    print(_fmt_summary("Mirror Self-Play", st_mirror))

    # 4. Optional comparison vs previous/baseline RLNN binary
    if args.opponent is not None and args.opponent.is_file():
        st_opp = run_head_to_head(
            args.policy,
            args.opponent,
            num_episodes=args.episodes,
            max_ticks=args.max_ticks,
            decision_skip=args.decision_skip,
            lib_path=args.lib,
        )
        print(_fmt_summary(f"vs {args.opponent.name}", st_opp))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
