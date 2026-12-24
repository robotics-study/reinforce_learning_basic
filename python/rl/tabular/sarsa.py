"""Sarsa (Rummery & Niranjan, 1994) and Expected Sarsa (van Seijen et al., 2009).

Q-learning runs beside them with the same settings. The three differ only in `bootstrap`.
"""

from __future__ import annotations

from collections.abc import Iterator

from rl.core.frame import Frame, RunContext
from rl.core.policy import epsilon_greedy
from rl.core.rng import Rng
from rl.envs.gridworld import GridWorld
from rl.tabular.common import flatten, greedy_path, make_grid, policy_probs

METHODS = ("sarsa", "expected", "q_learning")


def bootstrap(method: str, row: list[float], next_action: int, epsilon: float) -> float:
    """Value of the next state, given its row of the table and the action chosen there."""
    if method == "sarsa":
        return row[next_action]
    if method == "expected":
        probs = policy_probs(row, epsilon)
        return sum(p * v for p, v in zip(probs, row, strict=True))
    return max(row)


def learn_episode(
    method: str, world: GridWorld, q: list[list[float]], rng: Rng,
    alpha: float, gamma: float, epsilon: float, limit: int,
) -> float:
    s = world.reset()
    a = epsilon_greedy(q[s], epsilon, rng)
    ret = 0.0
    for _ in range(limit):
        s2, r, terminated = world.step(a, rng)
        ret += r
        # Sarsa has to know the next action before it updates. The others could choose it
        # afterwards; choosing here for all three keeps the comparison to the target alone.
        a2 = epsilon_greedy(q[s2], epsilon, rng)
        future = 0.0 if terminated else bootstrap(method, q[s2], a2, epsilon)
        q[s][a] += alpha * (r + gamma * future - q[s][a])
        s, a = s2, a2
        if terminated:
            break
    return ret


def run(ctx: RunContext) -> Iterator[Frame]:
    p, rng, world = ctx.params, ctx.rng(), make_grid(ctx)
    alpha, gamma, limit, runs = p.f("alpha"), p.f("gamma"), p.i("max_steps"), p.i("runs")
    tables = {
        m: [[[0.0] * world.n_actions for _ in range(world.n_states)] for _ in range(runs)]
        for m in METHODS
    }
    for episode in range(1, p.i("episodes") + 1):
        epsilon = p.f("epsilon") / episode if p.b("decay") else p.f("epsilon")
        metrics: dict[str, float] = {}
        arrays: dict[str, list[float]] = {}
        for m in METHODS:
            returns = [
                learn_episode(m, world, q, rng, alpha, gamma, epsilon, limit) for q in tables[m]
            ]
            metrics[f"return_{m}"] = sum(returns) / runs
            arrays[f"q_{m}"] = flatten(tables[m][0])
            arrays[f"path_{m}"] = greedy_path(world, tables[m][0])
        yield Frame(t=episode, metrics=metrics, arrays=arrays)
