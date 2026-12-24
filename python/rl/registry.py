"""slug -> section, for the command line and the parity export.

An algorithm lives in rl/<section>/<slug>.py and exposes `run(ctx)`.
"""

from __future__ import annotations

import importlib

from rl.core.frame import Algorithm
from rl.core.params import CONFIG_DIR


def sections() -> dict[str, str]:
    """Every algorithm that has a config file."""
    configs = sorted(CONFIG_DIR.glob("*/*.json"))
    return {p.stem: p.parent.name for p in configs if p.parent.name != "envs"}


def load_algorithm(slug: str) -> Algorithm:
    module = importlib.import_module(f"rl.{sections()[slug]}.{slug}")
    run: Algorithm = module.run
    return run
