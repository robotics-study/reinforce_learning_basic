"""Continuous-state tasks: cart-pole, pendulum, and point-robot navigation.

`step` returns `terminated` and `truncated` separately. A time limit only truncates the
episode, so the value of the last state must still be bootstrapped (Pardo et al., 2018).
Continuous actions are normalized to [-1, 1]; each task scales them to its own units.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

from rl.core.rng import Rng


@dataclass(frozen=True)
class Step:
    obs: list[float]
    reward: float
    terminated: bool
    truncated: bool

    @property
    def over(self) -> bool:
        return self.terminated or self.truncated


class ControlEnv(Protocol):
    obs_dim: int
    n_actions: int  # number of discrete actions, 0 when the action is continuous
    act_dim: int  # continuous action size, 0 when the action is discrete

    def reset(self, rng: Rng) -> list[float]: ...
    def step(self, action: list[float]) -> Step: ...
    def pose(self) -> list[float]: ...


class CartPole:
    """Barto, Sutton & Anderson (1983): balance a pole by pushing the cart left or right."""

    obs_dim = 4
    n_actions = 2
    act_dim = 0
    X_LIMIT = 2.4
    THETA_LIMIT = 12 * 2 * math.pi / 360

    def __init__(self, max_steps: int = 200) -> None:
        self.max_steps = max_steps
        self.s = [0.0, 0.0, 0.0, 0.0]
        self.t = 0

    def reset(self, rng: Rng) -> list[float]:
        self.s = [rng.uniform(-0.05, 0.05) for _ in range(4)]
        self.t = 0
        return list(self.s)

    def step(self, action: list[float]) -> Step:
        x, v, th, w = self.s
        force = 10.0 if action[0] > 0.5 else -10.0
        c, s = math.cos(th), math.sin(th)
        # cart 1.0 kg, pole 0.1 kg with half length 0.5 m, Euler step 0.02 s
        tmp = (force + 0.05 * w * w * s) / 1.1
        th_acc = (9.8 * s - c * tmp) / (0.5 * (4.0 / 3.0 - 0.1 * c * c / 1.1))
        x_acc = tmp - 0.05 * th_acc * c / 1.1
        self.s = [x + 0.02 * v, v + 0.02 * x_acc, th + 0.02 * w, w + 0.02 * th_acc]
        self.t += 1
        fell = abs(self.s[0]) > self.X_LIMIT or abs(self.s[2]) > self.THETA_LIMIT
        return Step(list(self.s), 1.0, fell, not fell and self.t >= self.max_steps)

    def pose(self) -> list[float]:
        return [self.s[0], self.s[2]]


class Pendulum:
    """Swing up and hold a torque-limited pendulum; angle 0 is upright."""

    obs_dim = 3
    n_actions = 0
    act_dim = 1
    MAX_TORQUE = 2.0

    def __init__(self, max_steps: int = 200) -> None:
        self.max_steps = max_steps
        self.th = 0.0
        self.w = 0.0
        self.u = 0.0
        self.t = 0

    def _obs(self) -> list[float]:
        return [math.cos(self.th), math.sin(self.th), self.w / 8.0]

    def reset(self, rng: Rng) -> list[float]:
        self.th = rng.uniform(-math.pi, math.pi)
        self.w = rng.uniform(-1.0, 1.0)
        self.u = 0.0
        self.t = 0
        return self._obs()

    def step(self, action: list[float]) -> Step:
        self.u = self.MAX_TORQUE * min(1.0, max(-1.0, action[0]))
        turn = self.th / (2 * math.pi) + 0.5
        err = (turn - math.floor(turn)) * 2 * math.pi - math.pi
        cost = err * err + 0.1 * self.w * self.w + 0.001 * self.u * self.u
        # mass 1 kg, length 1 m, g = 10 m/s^2, step 0.05 s
        w = self.w + (15.0 * math.sin(self.th) + 3.0 * self.u) * 0.05
        self.w = min(8.0, max(-8.0, w))
        self.th += self.w * 0.05
        self.t += 1
        return Step(self._obs(), -cost / 10.0, False, self.t >= self.max_steps)

    def pose(self) -> list[float]:
        return [self.th, self.u]


class PointNav:
    """A disc robot drives to a goal between round obstacles on a 10 m x 10 m floor.

    The action is a velocity command. The first observation entries are the position and
    the vector to the goal, followed by the vector to each obstacle, all divided by 5 m.
    """

    n_actions = 0
    act_dim = 2
    SIZE = 10.0
    RADIUS = 0.3
    GOAL = (8.5, 8.5)
    GOAL_RADIUS = 0.6
    OBSTACLES = ((4.0, 6.5, 1.2), (6.5, 3.5, 1.3), (3.0, 2.8, 0.9))
    obs_dim = 4 + 2 * len(OBSTACLES)

    def __init__(self, max_steps: int = 80, speed: float = 0.4) -> None:
        self.max_steps = max_steps
        self.speed = speed  # metres covered per step at full command
        self.x = 1.0
        self.y = 1.0
        self.t = 0

    def _obs(self) -> list[float]:
        out = [self.x / 5 - 1, self.y / 5 - 1]
        out += [(self.GOAL[0] - self.x) / 5, (self.GOAL[1] - self.y) / 5]
        for ox, oy, _ in self.OBSTACLES:
            out += [(ox - self.x) / 5, (oy - self.y) / 5]
        return out

    def _collides(self, x: float, y: float) -> bool:
        r = self.RADIUS
        if not (r <= x <= self.SIZE - r and r <= y <= self.SIZE - r):
            return True
        return any(
            (ox - x) * (ox - x) + (oy - y) * (oy - y) < (rad + r) * (rad + r)
            for ox, oy, rad in self.OBSTACLES
        )

    def _goal_distance(self) -> float:
        dx, dy = self.GOAL[0] - self.x, self.GOAL[1] - self.y
        return math.sqrt(dx * dx + dy * dy)

    def reset(self, rng: Rng) -> list[float]:
        """Start anywhere free in the lower left part of the floor."""
        while True:
            self.x = rng.uniform(0.5, 5.0)
            self.y = rng.uniform(0.5, 5.0)
            if not self._collides(self.x, self.y):
                break
        self.t = 0
        return self._obs()

    def reset_to(self, x: float, y: float) -> list[float]:
        self.x, self.y, self.t = x, y, 0
        return self._obs()

    def step(self, action: list[float]) -> Step:
        before = self._goal_distance()
        self.x += self.speed * min(1.0, max(-1.0, action[0]))
        self.y += self.speed * min(1.0, max(-1.0, action[1]))
        self.t += 1
        hit = self._collides(self.x, self.y)
        dist = self._goal_distance()
        reached = not hit and dist < self.GOAL_RADIUS
        reward = 0.2 * (before - dist) - 0.01
        if hit:
            reward -= 1.0
        if reached:
            reward += 1.0
        over = hit or reached
        return Step(self._obs(), reward, over, not over and self.t >= self.max_steps)

    def pose(self) -> list[float]:
        return [self.x, self.y]
