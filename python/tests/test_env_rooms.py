from __future__ import annotations

from rl.core.rng import Rng
from rl.envs.rooms import CHANNELS, Rooms

UP, RIGHT, DOWN, LEFT = 0, 1, 2, 3
TO_GOAL = [DOWN] * 2 + [RIGHT] * 14 + [DOWN] * 6 + [LEFT] * 14 + [DOWN] * 2


def test_the_only_reward_is_38_moves_away() -> None:
    env, rng = Rooms(100, False), Rng(0)
    env.reset(rng)
    steps = [env.step(a, rng) for a in TO_GOAL]
    assert len(steps) == 38
    assert [s.reward for s in steps] == [0.0] * 37 + [1.0]
    assert steps[-1].terminated and not any(s.over for s in steps[:-1])


def test_time_limit_truncates_without_terminating() -> None:
    env, rng = Rooms(3, False), Rng(0)
    env.reset(rng)
    last = [env.step(UP, rng) for _ in range(3)][-1]
    assert last.truncated and not last.terminated


def test_television_shows_random_channels_only_in_its_corner() -> None:
    env, rng = Rooms(1000, True), Rng(0)
    assert sum(env.reset(rng)[-CHANNELS:]) == 0.0
    for _ in range(3):
        out = env.step(DOWN, rng)
    channels = set()
    for _ in range(100):
        out = env.step(LEFT, rng)  # pushes against the wall and stays
        screen = out.obs[-CHANNELS:]
        assert sum(screen) == 1.0 and sum(out.obs) == 3.0
        channels.add(screen.index(1.0))
    assert len(channels) == CHANNELS
