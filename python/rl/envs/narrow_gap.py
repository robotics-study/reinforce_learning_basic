"""A point robot crosses a floor with a narrow gap between two pits.

The straight route through the gap is short, but every move is disturbed by gaussian noise
and sometimes ends in a pit. The route around the pits is longer and safe. The return of a
fixed policy is therefore random, often with two separate peaks.
"""

from __future__ import annotations

from rl.core.rng import Rng
from rl.envs.control import Step


class NarrowGap:
    obs_dim = 2
    n_actions = 4  # up, right, down, left
    act_dim = 0
    WIDTH = 10.0
    HEIGHT = 8.0
    START = (1.0, 4.0)
    GOAL = (9.0, 4.0)
    GOAL_RADIUS = 0.8
    PITS = ((3.5, 2.0, 6.5, 3.0), (3.5, 5.0, 6.5, 6.0))  # x0, y0, x1, y1
    STRIDE = 1.0
    MOVES = ((0.0, 1.0), (1.0, 0.0), (0.0, -1.0), (-1.0, 0.0))

    def __init__(self, noise: float, pit_cost: float, max_steps: int = 50) -> None:
        self.noise = noise  # standard deviation of the disturbance per axis and step (m)
        self.pit_cost = pit_cost
        self.max_steps = max_steps
        self.x, self.y = self.START
        self.t = 0

    @staticmethod
    def observe(x: float, y: float) -> list[float]:
        return [x - 5.0, y - 4.0]

    def in_pit(self, x: float, y: float) -> bool:
        return any(x0 <= x <= x1 and y0 <= y <= y1 for x0, y0, x1, y1 in self.PITS)

    def reset(self, rng: Rng) -> list[float]:
        """Start anywhere outside the pits, so that every region is visited."""
        while True:
            self.x = rng.uniform(0.0, self.WIDTH)
            self.y = rng.uniform(0.0, self.HEIGHT)
            if not self.in_pit(self.x, self.y):
                break
        self.t = 0
        return self.observe(self.x, self.y)

    def reset_to(self, x: float, y: float) -> list[float]:
        self.x, self.y, self.t = x, y, 0
        return self.observe(x, y)

    def step(self, action: list[float], rng: Rng) -> Step:
        dx, dy = self.MOVES[int(action[0])]
        x = self.x + self.STRIDE * dx + rng.gaussian(0.0, self.noise)
        y = self.y + self.STRIDE * dy + rng.gaussian(0.0, self.noise)
        self.x = min(self.WIDTH, max(0.0, x))
        self.y = min(self.HEIGHT, max(0.0, y))
        self.t += 1
        fell = self.in_pit(self.x, self.y)
        gx, gy = self.GOAL[0] - self.x, self.GOAL[1] - self.y
        over = fell or gx * gx + gy * gy < self.GOAL_RADIUS * self.GOAL_RADIUS
        reward = -1.0 - (self.pit_cost if fell else 0.0)
        truncated = not over and self.t >= self.max_steps
        return Step(self.observe(self.x, self.y), reward, over, truncated)

    def pose(self) -> list[float]:
        return [self.x, self.y]
