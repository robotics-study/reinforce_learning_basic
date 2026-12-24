"""Linear function approximation with semi-gradient TD.

Two problems share this file. Mountain car is on-policy control with tile coding (Sutton,
1996). Baird's counterexample (Baird, 1995) is off-policy evaluation, where the same update
diverges.
"""

from __future__ import annotations

import math
from collections.abc import Iterator

import numpy as np

from rl.core.frame import Frame, RunContext
from rl.core.policy import epsilon_greedy
from rl.envs.mountain_car import MountainCar


class TileCoder:
    """Several grids over a box, each shifted by a fraction of a tile."""

    def __init__(self, tilings: int, tiles: int, low: list[float], high: list[float]) -> None:
        self.tilings, self.tiles, self.low, self.high = tilings, tiles, low, high
        self.side = tiles + 1  # a shifted grid needs one more tile to cover the box
        self.size = tilings * self.side * self.side

    def active(self, s: list[float]) -> list[int]:
        """Indices of the features that are 1 at s: exactly one per tiling."""
        x, y = (
            (v - lo) / (hi - lo) * self.tiles
            for v, lo, hi in zip(s, self.low, self.high, strict=True)
        )
        out = []
        for k in range(self.tilings):
            # Shifting the axes by 1 and 3 units avoids the diagonal artifacts of equal shifts.
            i = min(math.floor(x + k / self.tilings), self.tiles)
            j = min(math.floor(y + (3 * k % self.tilings) / self.tilings), self.tiles)
            out.append((k * self.side + i) * self.side + j)
        return out


def mountain_car(ctx: RunContext) -> Iterator[Frame]:
    """Episodic semi-gradient Sarsa."""
    p, rng = ctx.params, ctx.rng()
    env = MountainCar(p.i("max_steps"))
    low, high = [env.X_MIN, -env.V_MAX], [env.X_GOAL, env.V_MAX]
    coder = TileCoder(p.i("tilings"), p.i("tiles"), low, high)
    # Zero is optimistic, because every true value is negative. Untried actions look better.
    w = np.zeros((env.n_actions, coder.size))
    alpha, gamma, epsilon = p.f("alpha") / coder.tilings, p.f("gamma"), p.f("epsilon")

    def values(active: list[int]) -> list[float]:
        return [float(sum(w[a, i] for i in active)) for a in range(env.n_actions)]

    cells = 24
    centers = [
        [lo + (hi - lo) * (k + 0.5) / cells for k in range(cells)]
        for lo, hi in zip(low, high, strict=True)
    ]
    for episode in range(1, p.i("episodes") + 1):
        x = coder.active(env.reset(rng))
        a = epsilon_greedy(values(x), epsilon, rng)
        path = env.pose()
        while True:
            out = env.step([float(a)])
            path += env.pose()
            q = values(x)[a]
            target, x2, a2 = out.reward, x, a
            if not out.terminated:
                x2 = coder.active(out.obs)
                q2 = values(x2)
                a2 = epsilon_greedy(q2, epsilon, rng)
                target += gamma * q2[a2]
            for i in x:  # the gradient of q is 1 for active features and 0 elsewhere
                w[a, i] += alpha * (target - q)
            if out.over:
                break
            x, a = x2, a2

        cost = [-max(values(coder.active([px, pv]))) for pv in centers[1] for px in centers[0]]
        yield Frame(
            t=episode,
            metrics={"steps": float(env.t), "max_cost": max(cost)},
            arrays={"cost": cost, "path": path},
        )


def baird_features(approximate: bool) -> np.ndarray:
    """Rows are states. With shared weights v(i) = 2 w_i + w_8 for i <= 6, v(7) = w_7 + 2 w_8."""
    if not approximate:
        return np.eye(7)
    x = np.zeros((7, 8))
    for i in range(6):
        x[i, i], x[i, 7] = 2.0, 1.0
    x[6, 6], x[6, 7] = 1.0, 2.0
    return x


def baird(ctx: RunContext) -> Iterator[Frame]:
    """Semi-gradient TD(0) with importance sampling. Every reward and true value is 0.

    The solid action leads to state 7, the dashed one to a random upper state. The target
    policy always takes solid; the behaviour policy takes it with probability 1/7.
    """
    p, rng = ctx.params, ctx.rng()
    alpha, beta, gamma = p.f("alpha"), p.f("beta"), p.f("gamma")
    off_policy = p.b("off_policy")
    x = baird_features(p.b("approximate"))
    # Both feature sets start from the same values: 3 in the upper states, 12 in state 7.
    w = np.array([1.0] * 6 + [10.0, 1.0]) if p.b("approximate") else np.array([3.0] * 6 + [12.0])
    h = np.zeros(len(w))  # second weight vector of TDC

    s = rng.integer(7) if off_policy else 6  # the target policy stays in state 7
    for step in range(1, p.i("steps") + 1):
        solid = not off_policy or rng.uniform() < 1 / 7
        s2 = 6 if solid else rng.integer(6)
        rho = 1.0 if not off_policy else 7.0 if solid else 0.0
        if p.b("bootstrap"):
            delta = gamma * float(x[s2] @ w) - float(x[s] @ w)
            guess = float(x[s] @ h)
            known = guess if p.b("correction") else 0.0
            w = w + alpha * rho * (delta * x[s] - gamma * known * x[s2])
            h = h + beta * rho * (delta - guess) * x[s]
        else:  # every reward is 0, so the return is 0 under any policy
            w = w + alpha * (0.0 - float(x[s] @ w)) * x[s]
        s = s2

        if step % 20 == 0:
            v = x @ w
            # Weighted by how often the data visit each state: uniform, or state 7 only.
            error = math.sqrt(float((v * v).mean())) if off_policy else abs(float(v[6]))
            yield Frame(
                t=step,
                metrics={"error": error, "log_error": math.log10(max(error, 1e-12))},
                arrays={"values": v.tolist(), "weights": w.tolist()},
            )


def run(ctx: RunContext) -> Iterator[Frame]:
    yield from (baird if ctx.params.s("problem") == "baird" else mountain_car)(ctx)
