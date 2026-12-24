"""Grid worlds with a known transition model.

Cells: S start, G goal, X pit, # wall, . free. Bumping into a wall or the border leaves
the agent where it is. With slip probability p the move goes sideways instead, p/2 to
each side, as in the 4x3 world of Russell & Norvig. A pit either ends the episode or, as
in the cliff walk of Sutton & Barto (example 6.6), sends the agent back to the start.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from rl.core.params import CONFIG_DIR
from rl.core.rng import Rng

# up, right, down, left
MOVES = ((-1, 0), (0, 1), (1, 0), (0, -1))


@dataclass(frozen=True)
class GridSpec:
    rows: tuple[str, ...]
    step_reward: float = -0.01
    goal_reward: float = 1.0
    pit_reward: float = -1.0
    pit_terminal: bool = True
    slip: float = 0.0


@dataclass(frozen=True)
class Outcome:
    prob: float
    state: int
    reward: float
    terminated: bool


def load_grid(name: str) -> GridSpec:
    doc = json.loads((CONFIG_DIR / "envs" / "gridworlds.json").read_text())[name]
    return GridSpec(rows=tuple(doc.pop("rows")), **doc)


class GridWorld:
    n_actions = 4

    def __init__(self, spec: GridSpec) -> None:
        self.spec = spec
        self.height = len(spec.rows)
        self.width = len(spec.rows[0])
        self.n_states = self.height * self.width
        cells = "".join(spec.rows)
        self.cells = cells
        self.start = cells.index("S")
        self.state = self.start

    def is_wall(self, s: int) -> bool:
        return self.cells[s] == "#"

    def is_terminal(self, s: int) -> bool:
        return self.cells[s] == "G" or (self.cells[s] == "X" and self.spec.pit_terminal)

    def _move(self, s: int, a: int) -> int:
        r = s // self.width + MOVES[a][0]
        c = s % self.width + MOVES[a][1]
        if not (0 <= r < self.height and 0 <= c < self.width):
            return s
        nxt = r * self.width + c
        return s if self.is_wall(nxt) else nxt

    def _land(self, s: int, a: int, prob: float) -> Outcome:
        nxt = self._move(s, a)
        kind = self.cells[nxt]
        if kind == "G":
            return Outcome(prob, nxt, self.spec.goal_reward, True)
        if kind == "X":
            if self.spec.pit_terminal:
                return Outcome(prob, nxt, self.spec.pit_reward, True)
            return Outcome(prob, self.start, self.spec.pit_reward, False)
        return Outcome(prob, nxt, self.spec.step_reward, False)

    def outcomes(self, s: int, a: int) -> list[Outcome]:
        """The model p(s', r | s, a), available to planning methods only."""
        slip = self.spec.slip
        if slip == 0.0:
            return [self._land(s, a, 1.0)]
        return [
            self._land(s, a, 1.0 - slip),
            self._land(s, (a + 1) % 4, slip / 2),
            self._land(s, (a + 3) % 4, slip / 2),
        ]

    def reset(self) -> int:
        self.state = self.start
        return self.state

    def step(self, a: int, rng: Rng) -> tuple[int, float, bool]:
        """Sample a transition: (next state, reward, terminated)."""
        outs = self.outcomes(self.state, a)
        out = outs[0] if len(outs) == 1 else outs[rng.categorical([o.prob for o in outs])]
        self.state = out.state
        return out.state, out.reward, out.terminated
