from __future__ import annotations

import pytest

from rl.core.rng import Rng
from rl.envs.narrow_gap import NarrowGap


def test_moves_without_noise() -> None:
    env = NarrowGap(noise=0.0, pit_cost=20.0)
    env.reset_to(2.0, 2.0)
    for action, want in [(0, [2.0, 3.0]), (1, [3.0, 3.0]), (2, [3.0, 2.0]), (3, [2.0, 2.0])]:
        out = env.step([float(action)], Rng(0))
        assert env.pose() == pytest.approx(want)
        assert out.obs == env.observe(*want) and out.reward == -1.0 and not out.over


def test_straight_route_is_open_and_pits_end_the_episode() -> None:
    env = NarrowGap(noise=0.0, pit_cost=20.0)
    env.reset_to(*env.START)
    steps = 1
    while not env.step([1.0], Rng(0)).over:
        steps += 1
    assert steps == 8 and not env.in_pit(*env.pose())
    env.reset_to(3.0, 5.6)
    out = env.step([1.0], Rng(0))
    assert out.terminated and out.reward == -21.0


def test_time_limit_walls_and_noise() -> None:
    env = NarrowGap(noise=0.0, pit_cost=20.0, max_steps=3)
    env.reset_to(0.2, 0.5)
    outs = [env.step([3.0], Rng(0)) for _ in range(3)]
    assert outs[-1].truncated and not outs[-1].terminated and env.pose() == [0.0, 0.5]

    env, rng = NarrowGap(noise=0.3, pit_cost=20.0), Rng(4)
    moved = []
    for _ in range(4000):
        env.reset_to(2.0, 3.5)
        env.step([1.0], rng)
        moved.append(env.x - 3.0)
    mean = sum(moved) / len(moved)
    assert abs(mean) < 0.02
    assert (sum(m * m for m in moved) / len(moved)) ** 0.5 == pytest.approx(0.3, rel=0.05)


def test_random_starts_avoid_the_pits() -> None:
    env, rng = NarrowGap(noise=0.3, pit_cost=20.0), Rng(0)
    for _ in range(300):
        env.reset(rng)
        assert not env.in_pit(env.x, env.y)
