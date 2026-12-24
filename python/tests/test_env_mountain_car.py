from __future__ import annotations

import math

import pytest

from rl.core.rng import Rng
from rl.envs.mountain_car import MountainCar


def test_one_step_matches_the_equations() -> None:
    env = MountainCar()
    x, v = env.reset(Rng(0))
    assert -0.6 <= x < -0.4 and v == 0.0
    out = env.step([2.0])
    want = 0.001 - 0.0025 * math.cos(3 * x)
    assert out.obs == pytest.approx([x + want, want])
    assert out.reward == -1.0 and not out.over
    assert env.pose() == out.obs


def test_full_throttle_is_too_weak_but_rocking_reaches_the_goal() -> None:
    env = MountainCar()
    env.reset(Rng(1))
    outs = [env.step([2.0]) for _ in range(200)]
    assert outs[-1].truncated and not any(o.terminated for o in outs)

    env.reset(Rng(1))
    out = env.step([2.0])
    while not out.over:  # push in the direction of motion, which always adds energy
        out = env.step([2.0 if env.v >= 0 else 0.0])
    assert out.terminated and not out.truncated and env.t < 160


def test_left_wall_stops_the_car() -> None:
    env = MountainCar()
    env.x, env.v = -1.19, -0.05
    assert env.step([0.0]).obs == [-1.2, 0.0]
