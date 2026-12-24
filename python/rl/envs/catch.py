"""Catch falling balls with a paddle, observed as a tiny black and white image.

One ball falls at a time, one row per step, drifting left, right or not at all and
bouncing off the walls. A single image does not show the drift, so an agent must remember
the previous one. After a ball lands the next one starts at a random column.
"""

from __future__ import annotations

from rl.core.rng import Rng
from rl.envs.control import Step


class Catch:
    ROWS = 6
    COLS = 5
    obs_dim = ROWS * COLS
    n_actions = 3  # left, stay, right
    act_dim = 0

    def __init__(self, balls: int = 5) -> None:
        self.max_steps = balls * self.ROWS - 1  # the last ball lands on the last step
        self.row = 0
        self.col = 0
        self.drift = 0
        self.paddle = 0
        self.t = 0

    def _drop(self, rng: Rng) -> None:
        self.row = 0
        self.col = rng.integer(self.COLS)
        self.drift = rng.integer(3) - 1

    def pose(self) -> list[float]:
        """The image, row by row: 1 at the ball and at the paddle in the bottom row."""
        image = [0.0] * self.obs_dim
        image[self.row * self.COLS + self.col] = 1.0
        image[(self.ROWS - 1) * self.COLS + self.paddle] = 1.0
        return image

    def reset(self, rng: Rng) -> list[float]:
        self.rng = rng  # later balls are random too
        self.paddle = self.COLS // 2
        self.t = 0
        self._drop(rng)
        return self.pose()

    def step(self, action: list[float]) -> Step:
        self.t += 1
        self.paddle = min(self.COLS - 1, max(0, self.paddle + int(action[0]) - 1))
        reward = 0.0
        if self.row == self.ROWS - 1:
            self._drop(self.rng)
        else:
            self.row += 1
            if not 0 <= self.col + self.drift < self.COLS:
                self.drift = -self.drift
            self.col += self.drift
            if self.row == self.ROWS - 1:
                reward = 1.0 if self.col == self.paddle else -1.0
        return Step(self.pose(), reward, False, self.t >= self.max_steps)
