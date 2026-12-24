"""Pieces shared by the tabular control methods."""

from __future__ import annotations

from collections.abc import Sequence

from rl.core.frame import RunContext
from rl.core.policy import argmax
from rl.envs.gridworld import GridWorld, load_grid


def make_grid(ctx: RunContext) -> GridWorld:
    return GridWorld(ctx.grid if ctx.grid is not None else load_grid(ctx.params.s("grid")))


def greedy_path(world: GridWorld, q: Sequence[Sequence[float]], limit: int = 100) -> list[float]:
    """States visited by the greedy policy when no move slips, for drawing."""
    s = world.start
    path = [float(s)]
    for _ in range(limit):
        out = world.outcomes(s, argmax(q[s]))[0]
        s = out.state
        path.append(float(s))
        if out.terminated:
            break
    return path


def flatten(q: Sequence[Sequence[float]]) -> list[float]:
    return [float(v) for row in q for v in row]


def policy_probs(q: Sequence[float], epsilon: float) -> list[float]:
    """Action probabilities of the epsilon-greedy policy; tied maxima share the greedy part."""
    best = max(q)
    ties = sum(1 for v in q if v == best)
    return [epsilon / len(q) + ((1.0 - epsilon) / ties if v == best else 0.0) for v in q]


def optimal_q(world: GridWorld, gamma: float, tol: float = 1e-10) -> list[list[float]]:
    """Value iteration on the true model. Only used to know the right answer, never to learn."""
    q = [[0.0] * world.n_actions for _ in range(world.n_states)]
    change = 1.0
    while change > tol:
        change = 0.0
        for s in range(world.n_states):
            if world.is_wall(s) or world.is_terminal(s):
                continue
            for a in range(world.n_actions):
                new = 0.0
                for o in world.outcomes(s, a):
                    future = 0.0 if o.terminated else gamma * max(q[o.state])
                    new += o.prob * (o.reward + future)
                change = max(change, abs(new - q[s][a]))
                q[s][a] = new
    return q
