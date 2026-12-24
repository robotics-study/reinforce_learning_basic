"""Action selection from a vector of action values."""

from __future__ import annotations

from collections.abc import Sequence

from rl.core.rng import Rng


def argmax(q: Sequence[float], rng: Rng | None = None) -> int:
    """Index of the largest value. Ties are broken at random when `rng` is given.

    An all-zero table would otherwise send the agent in the first direction forever.
    """
    best = max(q)
    ties = [a for a, v in enumerate(q) if v == best]
    return ties[0] if rng is None or len(ties) == 1 else ties[rng.integer(len(ties))]


def epsilon_greedy(q: Sequence[float], epsilon: float, rng: Rng) -> int:
    if rng.uniform() < epsilon:
        return rng.integer(len(q))
    return argmax(q, rng)
