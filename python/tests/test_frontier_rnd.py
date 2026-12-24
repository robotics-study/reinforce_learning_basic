from __future__ import annotations

import numpy as np
import pytest
from conftest import Train

from rl.core.rng import Rng
from rl.envs.rooms import CHANNELS, Rooms
from rl.frontier.rnd import Bonus, ReturnScale


def transitions(env: Rooms, cell: int, channels: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """Standing still in `cell` while the television goes through `channels`."""
    move = [0.0, 0.0, 0.0, 1.0]
    x = [env.observe(cell, c) + move for c in channels]
    nxt = [env.observe(cell, c) for c in channels[1:] + channels[:1]]
    return np.array(x), np.array(nxt)


def test_return_scale_matches_numpy() -> None:
    scale = ReturnScale(0.5)
    scale.update([1.0, 2.0])
    got = scale.update([4.0])
    assert np.isclose(got, np.std([1.0, 2.5, 5.25]))


def test_count_bonus() -> None:
    env = Rooms(10, False)
    bonus = Bonus("count", env, 4, 4, 0.01, Rng(0))
    bonus.counts[25] = 3.0
    x, nxt = transitions(env, 20, [-1, -1])
    assert bonus.rewards(x, nxt, [25, 26]) == [0.5, 1.0]


def test_rnd_forgets_the_television_and_forward_prediction_does_not() -> None:
    env = Rooms(10, True)
    cell = env.world.cells.index("T")
    rng = Rng(0)
    left = {}
    for kind in ("rnd", "forward"):
        bonus = Bonus(kind, env, 32, 16, 0.003, rng)
        x, nxt = transitions(env, cell, [rng.integer(CHANNELS) for _ in range(200)])
        before = np.mean(bonus.rewards(x, nxt, [cell] * 200))
        for _ in range(500):
            x, nxt = transitions(env, cell, [rng.integer(CHANNELS) for _ in range(64)])
            bonus.learn(x, nxt)
        x, nxt = transitions(env, cell, [rng.integer(CHANNELS) for _ in range(2000)])
        left[kind] = np.mean(bonus.rewards(x, nxt, [cell] * 2000))
        assert left[kind] < before
    # The best forecast of a uniform one-hot channel still has squared error 1 - 1/8.
    floor = (1.0 - 1.0 / CHANNELS) / env.obs_dim
    assert left["rnd"] < 0.01 * floor
    assert floor * 0.95 < left["forward"] < floor * 1.2


def test_rnd_bonus_stays_high_for_unseen_cells() -> None:
    env = Rooms(10, False)
    bonus = Bonus("rnd", env, 32, 16, 0.003, Rng(0))
    near, far = [20, 21, 22, 39, 40], [203, 204, 205]
    seen = np.array([env.observe(s) for s in near])
    for _ in range(300):
        bonus.learn(seen, seen)
    new = np.array([env.observe(s) for s in far])
    assert min(bonus.rewards(new, new, far)) > 20 * max(bonus.rewards(seen, seen, near))


def test_only_the_bonus_finds_the_reward(train: Train) -> None:
    with_bonus = train("rnd", seed=1, bonus="rnd", iters=140)
    assert with_bonus[-1].metrics["success"] > 0.9
    # 38 moves lead to the goal, so the path holds at least 39 cells.
    assert 39 <= len(with_bonus[-1].arrays["path"]) < 60
    without = train("rnd", seed=1, bonus="none", iters=140)
    assert max(f.metrics["success"] for f in without) == 0.0
    assert without[-1].metrics["coverage"] < 0.7


@pytest.mark.parametrize("bonus", ["count", "forward", "rnd"])
def test_switches_run(train: Train, bonus: str) -> None:
    frames = train("rnd", iters=3, bonus=bonus, noisy_tv=True, episodic=True)
    assert frames[-1].metrics["bonus"] > 0.0
