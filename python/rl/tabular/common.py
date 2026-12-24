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
