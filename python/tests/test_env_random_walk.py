from __future__ import annotations

import pytest

from rl.core.rng import Rng
from rl.envs.random_walk import RandomWalk


def test_true_values_solve_the_bellman_equation() -> None:
    walk = RandomWalk(19)
    v = walk.true_values()
    assert v[0] == v[20] == 0.0
    for s in range(1, 20):
        left = -1.0 if s == 1 else v[s - 1]
        right = 1.0 if s == 19 else v[s + 1]
        assert v[s] == pytest.approx((left + right) / 2)


def test_episode_moves_one_state_at_a_time_and_pays_at_the_exit() -> None:
    walk, rng = RandomWalk(5), Rng(0)
    exits = []
    for _ in range(400):
        states, rewards = walk.episode(rng)
        assert states[0] == 3 and len(states) == len(rewards) + 1
        assert all(abs(a - b) == 1 for a, b in zip(states, states[1:], strict=False))
        assert all(r == 0.0 for r in rewards[:-1])
        assert rewards[-1] == (-1.0 if states[-1] == 0 else 1.0)
        exits.append(rewards[-1])
    assert abs(sum(exits) / 400) < 0.15
