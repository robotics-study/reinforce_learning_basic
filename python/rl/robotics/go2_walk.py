"""Augmented Random Search (Mania, Guy & Recht, 2018) teaching a Unitree Go2 to walk.

The policy is a single matrix for the two left legs. The right legs use the same matrix on
the mirrored observation, so the gait cannot favour one side. Each update tries random
changes of the matrix in both directions, keeps the directions that produced the best
rollouts, and moves the matrix toward the better side of each. No gradient of the policy or
of the simulator is used.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from rl.core.frame import Frame, RunContext
from rl.core.rng import Rng
from rl.envs.go2 import LEFT, N_JOINTS, RIGHT, SIDE, Go2


class Normalizer:
    """Running mean and variance of the observations (Welford)."""

    def __init__(self, n: int) -> None:
        self.count = 0
        self.mean = np.zeros(n)
        self.squares = np.zeros(n)

    def add(self, x: np.ndarray) -> None:
        self.count += 1
        delta = x - self.mean
        self.mean += delta / self.count
        self.squares += delta * (x - self.mean)

    def snapshot(self) -> tuple[np.ndarray, np.ndarray]:
        std = np.sqrt(self.squares / max(self.count, 1))
        mean, scale = self.mean.copy(), np.maximum(std, 0.02)
        mean[-1], scale[-1] = 0.0, 1.0  # the last input is the constant 1
        return mean, scale


def run(ctx: RunContext) -> Iterator[Frame]:
    p, rng = ctx.params, ctx.rng()
    env = Go2(p.f("command"), p.b("gait"), p.s("reward"), p.b("joints"))
    theta = np.zeros((len(LEFT), env.obs_dim))
    seen = Normalizer(env.obs_dim)
    sigma, horizon = p.f("sigma"), p.i("horizon")

    def act(weights: np.ndarray, x: np.ndarray, mirrored: np.ndarray) -> np.ndarray:
        action = np.zeros(N_JOINTS)
        action[LEFT] = weights @ ((x - mean) / scale)
        action[RIGHT] = SIDE * (weights @ ((mirrored - mean) / scale))
        return action

    def rollout(
        weights: np.ndarray, start: Rng, record: list[float] | None = None
    ) -> tuple[float, int]:
        obs, total = env.reset(start), 0.0
        for t in range(horizon):
            x = np.array(obs)
            mirrored = env.mirror(x)
            if record is None:
                # Both views, so that the statistics are symmetric too.
                seen.add(x)
                seen.add(mirrored)
            else:
                record += env.pose()
            obs, reward, fell = env.step(act(weights, x, mirrored).tolist())
            total += reward
            if fell:
                return total, t + 1
        return total, horizon

    steps = 0
    while True:
        mean, scale = seen.snapshot()
        # Watched rollout: it is not used for learning and always starts from the same pose.
        poses: list[float] = []
        score, alive = rollout(theta, Rng(0), poses)
        yield Frame(steps, {
            "return": score,
            "distance": float(env.data.qpos[0]),
            "goal": env.command * horizon * 0.02,
            "seconds": alive * 0.02,
        }, {"poses": poses})
        if steps >= p.i("steps"):
            return

        trials = []
        for _ in range(p.i("directions")):
            delta = np.array([rng.gaussian() for _ in range(theta.size)]).reshape(theta.shape)
            plus, n = rollout(theta + sigma * delta, rng)
            minus, m = rollout(theta - sigma * delta, rng)
            steps += n + m
            trials.append((plus, minus, delta))
        trials.sort(key=lambda r: -max(r[0], r[1]))
        elite = trials[: p.i("elite")]
        # Dividing by the spread of the returns makes the step independent of the reward scale.
        spread = float(np.std([r for plus, minus, _ in elite for r in (plus, minus)])) + 1e-6
        for plus, minus, delta in elite:
            theta += p.f("lr") / (len(elite) * spread) * (plus - minus) * delta
