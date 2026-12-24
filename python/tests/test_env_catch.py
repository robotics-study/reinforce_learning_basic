from __future__ import annotations

import numpy as np

from rl.core.rng import Rng
from rl.envs.catch import Catch


def landing_column(env: Catch) -> int:
    col, drift = env.col, env.drift
    for _ in range(env.ROWS - 1 - env.row):
        if not 0 <= col + drift < env.COLS:
            drift = -drift
        col += drift
    return col


def play(aim: bool, episodes: int = 20) -> float:
    env, total = Catch(), 0.0
    for seed in range(episodes):
        env.reset(Rng(seed))
        over = False
        while not over:
            # Nobody can know the drift from the first image, so wait for the second.
            move = int(np.sign(landing_column(env) - env.paddle)) if aim and env.row > 0 else 0
            out = env.step([1.0 + move])
            total += out.reward
            over = out.over
            assert not out.terminated
    return total / episodes


def test_image_shows_ball_and_paddle() -> None:
    env = Catch()
    image = np.array(env.reset(Rng(0))).reshape(env.ROWS, env.COLS)
    assert image[0, env.col] == 1.0 and image[-1, 2] == 1.0 and image.sum() == 2.0


def test_ball_bounces_and_lands() -> None:
    env = Catch()
    env.reset(Rng(0))
    env.col, env.drift = 3, 1
    seen = []
    for _ in range(5):
        out = env.step([1.0])
        seen.append(env.col)
    assert seen == [4, 3, 2, 1, 0]
    assert out.reward == -1.0  # the paddle stayed in the middle
    env.step([0.0])
    assert env.row == 0 and env.paddle == 1


def test_every_ball_can_be_caught() -> None:
    assert play(aim=True) == 5.0
    assert play(aim=False) < 0.0


def test_episode_length() -> None:
    env = Catch(balls=2)
    env.reset(Rng(1))
    flags = [env.step([1.0]).truncated for _ in range(11)]
    assert flags == [False] * 10 + [True]
