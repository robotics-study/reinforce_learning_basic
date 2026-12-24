"""Mazes whose walls move once, after Sutton & Barto (examples 8.2 and 8.3).

`blocked` closes the only opening and makes another one farther away. `shortcut` keeps the
old route and opens a shorter one. Reaching G pays 1 and nothing else pays.
"""

from __future__ import annotations

import json

from rl.core.params import CONFIG_DIR
from rl.core.rng import Rng
from rl.envs.gridworld import GridSpec, GridWorld


class ChangingMaze:
    def __init__(self, name: str) -> None:
        doc = json.loads((CONFIG_DIR / "envs" / "changing_mazes.json").read_text())[name]
        self._after = GridWorld(GridSpec(rows=tuple(doc["after"]), step_reward=0.0))
        self.world = GridWorld(GridSpec(rows=tuple(doc["before"]), step_reward=0.0))
        self.change_at = int(doc["change_at"])
        self.time = 0

    def reset(self) -> int:
        return self.world.reset()

    def step(self, a: int, rng: Rng) -> tuple[int, float, bool]:
        if self.time == self.change_at:
            self._after.state = self.world.state
            self.world = self._after
        self.time += 1
        return self.world.step(a, rng)
