"""Discounted returns and generalized advantage estimation."""

from __future__ import annotations

from collections.abc import Sequence


def discounted_returns(rewards: Sequence[float], gamma: float, last: float = 0.0) -> list[float]:
    """G_t = r_t + gamma * G_{t+1}, starting from `last` after the final reward."""
    out = [0.0] * len(rewards)
    g = last
    for t in range(len(rewards) - 1, -1, -1):
        g = rewards[t] + gamma * g
        out[t] = g
    return out


def gae(
    rewards: Sequence[float],
    values: Sequence[float],
    next_values: Sequence[float],
    terminated: Sequence[bool],
    over: Sequence[bool],
    gamma: float,
    lam: float,
) -> list[float]:
    """Advantages of Schulman et al. (2016) for a batch that may span several episodes.

    `next_values[t]` is the value of the state reached at t, which at a time limit is not
    `values[t + 1]`. A true termination removes the bootstrap; any end of an episode stops
    the sum.
    """
    out = [0.0] * len(rewards)
    acc = 0.0
    for t in range(len(rewards) - 1, -1, -1):
        bootstrap = 0.0 if terminated[t] else gamma * next_values[t]
        delta = rewards[t] + bootstrap - values[t]
        acc = delta + (0.0 if over[t] else gamma * lam * acc)
        out[t] = acc
    return out
