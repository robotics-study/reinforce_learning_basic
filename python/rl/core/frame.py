"""The one contract between an algorithm and everything that watches it.

An algorithm is a function `run(ctx)` that yields a Frame at every point worth looking
at (an episode, a sweep, an update). The command line prints frames, the parity check
compares them with the browser engine, and the site draws them.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field

from rl.core.params import Params
from rl.core.rng import Rng
from rl.envs.gridworld import GridSpec


@dataclass(frozen=True)
class Frame:
    t: int  # position on the x axis of the learning curve
    metrics: dict[str, float]  # scalars drawn as curves
    arrays: dict[str, list[float]] = field(default_factory=dict)  # flat data for the scene


@dataclass(frozen=True)
class RunContext:
    params: Params
    seed: int = 0
    grid: GridSpec | None = None  # replaces the named layout when the reader edits the map

    def rng(self) -> Rng:
        return Rng(self.seed)


Algorithm = Callable[[RunContext], Iterator[Frame]]
