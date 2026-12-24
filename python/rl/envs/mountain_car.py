"""Mountain car (Moore, 1990), with the constants of Sutton & Barto, example 10.1.

The engine is weaker than gravity, so the car has to back up the opposite slope first.
Every step costs 1 until the car passes the right end of the track.
"""

from __future__ import annotations

import math

from rl.core.rng import Rng
from rl.envs.control import Step


class MountainCar:
    obs_dim = 2
    n_actions = 3  # full throttle reverse, coast, full throttle forward
    act_dim = 0
    X_MIN = -1.2
    X_GOAL = 0.5
    V_MAX = 0.07

    def __init__(self, max_steps: int = 200) -> None:
        self.max_steps = max_steps
        self.x = -0.5
        self.v = 0.0
        self.t = 0

    def reset(self, rng: Rng) -> list[float]:
        self.x = rng.uniform(-0.6, -0.4)
        self.v = 0.0
        self.t = 0
        return [self.x, self.v]

    def step(self, action: list[float]) -> Step:
        v = self.v + 0.001 * (action[0] - 1.0) - 0.0025 * math.cos(3.0 * self.x)
        self.v = min(self.V_MAX, max(-self.V_MAX, v))
        self.x += self.v
        if self.x < self.X_MIN:  # inelastic wall on the left
            self.x, self.v = self.X_MIN, 0.0
        self.t += 1
        reached = self.x >= self.X_GOAL
        return Step([self.x, self.v], -1.0, reached, not reached and self.t >= self.max_steps)

    def pose(self) -> list[float]:
        return [self.x, self.v]
