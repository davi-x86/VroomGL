#!/usr/bin/env python3
"""Regression test for Gate 2 empirical finding: SanitizeQuat float overflow."""

from __future__ import annotations

import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PYTHON_DIR = REPO_ROOT / "python"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

from rl_physics_bridge import MODE_SOCCAR, RLBallState, RLCarState, RLPhysicsWorld


def test_sanitize_quat_large_finite_components() -> None:
    """Large finite quaternion components (e.g. 1e20) must not overflow LengthSq() into (0,0,0,0)."""
    with RLPhysicsWorld(1, MODE_SOCCAR) as w:
        for val in (1e20, -1e20, 1e35, -1e35):
            cs = w.get_car(0)
            cs.orient[:] = [val, val, val, val]
            w.set_car(0, cs)
            got_car = w.get_car(0)
            car_qnorm = math.sqrt(sum(got_car.orient[i] ** 2 for i in range(4)))
            assert abs(car_qnorm - 1.0) < 1e-4, (
                f"Car orient not unit after set_car({val}): "
                f"orient={list(got_car.orient)}, norm={car_qnorm}"
            )

            obs = w.build_obs(0)
            fwd_norm = math.sqrt(obs[15] ** 2 + obs[16] ** 2 + obs[17] ** 2)
            up_norm = math.sqrt(obs[18] ** 2 + obs[19] ** 2 + obs[20] ** 2)
            assert abs(fwd_norm - 1.0) < 1e-4, f"Car forward obs not unit: norm={fwd_norm}"
            assert abs(up_norm - 1.0) < 1e-4, f"Car up obs not unit: norm={up_norm}"

            bs = RLBallState()
            bs.pos[:] = [0.0, 0.0, 92.75]
            bs.orient[:] = [val, 0.0, 0.0, 0.0]
            w.set_ball(bs)
            got_ball = w.get_ball()
            ball_qnorm = math.sqrt(sum(got_ball.orient[i] ** 2 for i in range(4)))
            assert abs(ball_qnorm - 1.0) < 1e-4, (
                f"Ball orient not unit after set_ball({val}): "
                f"orient={list(got_ball.orient)}, norm={ball_qnorm}"
            )


if __name__ == "__main__":
    test_sanitize_quat_large_finite_components()
    print("[test_bridge_regression.py] ALL PASSED")
