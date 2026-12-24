from __future__ import annotations

from collections.abc import Callable
from itertools import islice

import pytest

from rl.core.frame import Frame, RunContext
from rl.core.params import load_config, resolve
from rl.registry import load_algorithm, sections

Train = Callable[..., list[Frame]]


@pytest.fixture
def train() -> Train:
    """train(slug, seed=0, frames=None, **overrides) -> all frames of the run."""

    def _train(
        slug: str, seed: int = 0, frames: int | None = None, **overrides: object
    ) -> list[Frame]:
        params = resolve(load_config(sections()[slug], slug), overrides)
        return list(islice(load_algorithm(slug)(RunContext(params, seed)), frames))

    return _train
