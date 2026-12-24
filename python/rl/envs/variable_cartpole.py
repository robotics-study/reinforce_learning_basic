"""Cart-pole whose physical constants can be changed between episodes.

The model is the one of rl.envs.control.CartPole with three constants made adjustable. It
stands for the real robot whose pole, motor, and communication delay we do not know exactly.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from rl.core.rng import Rng
from rl.envs.control import CartPole, Step


@dataclass(frozen=True)
class Physics:
    length: float = 0.5  # half length of the pole (m)
    force: float = 10.0  # push of the motor (N)
    delay: int = 0  # steps between choosing an action and feeling it


class VariableCartPole:
    obs_dim = 4
    n_actions = 2

    def __init__(self, max_steps: int = 200) -> None:
        self.max_steps = max_steps
        self.physics = Physics()
        self.s = [0.0, 0.0, 0.0, 0.0]
        self.t = 0
        self._queue: list[float] = []

    def reset(self, rng: Rng, physics: Physics) -> list[float]:
        self.physics = physics
        self.s = [rng.uniform(-0.05, 0.05) for _ in range(4)]
        self.t = 0
        self._queue = [0.0] * physics.delay  # the motor is idle until the first command lands
        return list(self.s)

    def step(self, action: int) -> Step:
        self._queue.append(self.physics.force if action == 1 else -self.physics.force)
        push = self._queue.pop(0)
        x, v, th, w = self.s
        half = self.physics.length
        c, s = math.cos(th), math.sin(th)
        # cart 1.0 kg, pole 0.1 kg, Euler step 0.02 s
        tmp = (push + 0.1 * half * w * w * s) / 1.1
        th_acc = (9.8 * s - c * tmp) / (half * (4.0 / 3.0 - 0.1 * c * c / 1.1))
        x_acc = tmp - 0.1 * half * th_acc * c / 1.1
        self.s = [x + 0.02 * v, v + 0.02 * x_acc, th + 0.02 * w, w + 0.02 * th_acc]
        self.t += 1
        fell = abs(self.s[0]) > CartPole.X_LIMIT or abs(self.s[2]) > CartPole.THETA_LIMIT
        return Step(list(self.s), 1.0, fell, not fell and self.t >= self.max_steps)
