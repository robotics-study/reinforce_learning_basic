"""The finite MDP of a grid world as explicit tables, with exact solutions to compare against."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np

from rl.core.frame import RunContext
from rl.envs.gridworld import GridWorld, Outcome, load_grid

# Two action values closer than this count as equal. Rounding errors would otherwise decide
# between tied actions, and policy iteration could switch between them forever.
TIE = 1e-9


@dataclass(frozen=True)
class Model:
    n_states: int
    n_actions: int
    start: int
    states: list[int]  # where the agent can stand and act
    outcomes: list[list[list[Outcome]]]  # [state][action]; empty for the other cells
    gamma: float

    def backup(self, v: Sequence[float], s: int, a: int) -> float:
        """q(s, a) computed from the values of the next states."""
        return sum(
            o.prob * (o.reward + (0.0 if o.terminated else self.gamma * v[o.state]))
            for o in self.outcomes[s][a]
        )


def make_model(ctx: RunContext) -> Model:
    p = ctx.params
    spec = ctx.grid if ctx.grid is not None else load_grid(p.s("grid"))
    world = GridWorld(replace(spec, slip=p.f("slip")))
    states = [s for s in range(world.n_states) if world.cells[s] in "S."]
    actions = range(world.n_actions)
    outcomes: list[list[list[Outcome]]] = [[] for _ in range(world.n_states)]
    for s in states:
        outcomes[s] = [world.outcomes(s, a) for a in actions]
    return Model(world.n_states, world.n_actions, world.start, states, outcomes, p.f("gamma"))


def evaluate_exactly(model: Model, policy: Sequence[Sequence[float]]) -> list[float]:
    """Solve (I - gamma P) v = r for the policy probabilities policy[s][a]."""
    index = {s: i for i, s in enumerate(model.states)}
    a_mat = np.eye(len(model.states))
    b = np.zeros(len(model.states))
    for s, i in index.items():
        for a, pi in enumerate(policy[s]):
            for o in model.outcomes[s][a]:
                b[i] += pi * o.prob * o.reward
                if not o.terminated:
                    a_mat[i, index[o.state]] -= model.gamma * pi * o.prob
    solution = np.linalg.solve(a_mat, b)
    v = [0.0] * model.n_states
    for s, i in index.items():
        v[s] = float(solution[i])
    return v


def greedy_action(q: Sequence[float], current: int = 0) -> int:
    """Best action, keeping `current` unless another one is better by more than TIE."""
    best = max(q)
    if q[current] >= best - TIE:
        return current
    return next(a for a, x in enumerate(q) if x >= best - TIE)


def greedy_policy(model: Model, v: Sequence[float], current: Sequence[int]) -> list[int]:
    """Greedy action in every state. Cells without a decision keep their entry."""
    out = list(current)
    for s in model.states:
        q = [model.backup(v, s, a) for a in range(model.n_actions)]
        out[s] = greedy_action(q, current[s])
    return out


def one_hot(model: Model, actions: Sequence[int]) -> list[list[float]]:
    return [[1.0 if a == b else 0.0 for b in range(model.n_actions)] for a in actions]


def solve_optimal(model: Model) -> tuple[list[float], list[int]]:
    """Optimal values and actions by policy iteration with exact evaluation."""
    actions = [0] * model.n_states
    while True:
        v = evaluate_exactly(model, one_hot(model, actions))
        improved = greedy_policy(model, v, actions)
        if improved == actions:
            return v, actions
        actions = improved


def max_distance(model: Model, u: Sequence[float], v: Sequence[float]) -> float:
    return max(abs(u[s] - v[s]) for s in model.states)


def decided(model: Model, actions: Sequence[int]) -> list[float]:
    """Action per cell for drawing, -1 where there is nothing to decide."""
    live = set(model.states)
    return [float(a) if s in live else -1.0 for s, a in enumerate(actions)]
