"""A corridor with a round pillar in the middle: passing it on either side is equally good."""

from __future__ import annotations

import math

from rl.envs.control import Step


class Pillar:
    """A disc robot drives from the left end of a 10 m x 6 m floor to the right end.

    The action is a velocity command in [-1, 1]^2. The observation is the position scaled to
    [-1, 1]. The task is symmetric about the line y = 3 that runs through start, pillar and goal.
    """

    obs_dim = 2
    n_actions = 0
    act_dim = 2
    LENGTH = 10.0
    WIDTH = 6.0
    RADIUS = 0.3
    START = (2.2, 3.0)
    GOAL = (9.0, 3.0)
    GOAL_RADIUS = 0.6
    OBSTACLE = (5.0, 3.0, 1.2)
    SPEED = 0.4  # metres covered per step at full command

    def __init__(self, max_steps: int = 60) -> None:
        self.max_steps = max_steps
        self.x, self.y = self.START
        self.t = 0

    def _obs(self) -> list[float]:
        return [self.x / 5 - 1, self.y / 3 - 1]

    def reset_to(self, x: float, y: float) -> list[float]:
        self.x, self.y, self.t = x, y, 0
        return self._obs()

    def step(self, action: list[float]) -> Step:
        self.x += self.SPEED * min(1.0, max(-1.0, action[0]))
        self.y += self.SPEED * min(1.0, max(-1.0, action[1]))
        self.t += 1
        ox, oy, rad = self.OBSTACLE
        r = self.RADIUS
        inside = r <= self.x <= self.LENGTH - r and r <= self.y <= self.WIDTH - r
        dx, dy = ox - self.x, oy - self.y
        hit = not inside or dx * dx + dy * dy < (rad + r) * (rad + r)
        gx, gy = self.GOAL[0] - self.x, self.GOAL[1] - self.y
        reached = not hit and math.sqrt(gx * gx + gy * gy) < self.GOAL_RADIUS
        over = hit or reached
        return Step(self._obs(), float(reached), over, not over and self.t >= self.max_steps)

    def pose(self) -> list[float]:
        return [self.x, self.y]
