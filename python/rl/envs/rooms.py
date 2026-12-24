"""Six rooms joined by one-cell doors, with a single reward in the last room.

A television in the first room can show a random channel at every step. The channel is part
of the observation and has no effect on the task.
"""

from __future__ import annotations

from rl.core.rng import Rng
from rl.envs.control import Step
from rl.envs.gridworld import GridSpec, GridWorld

# S start, G goal, T cells from which the television is visible, # wall.
ROOMS = GridSpec(
    rows=(
        "###################",
        "#S....#.....#.....#",
        "#.....#.....#.....#",
        "#.................#",
        "#TT...#.....#.....#",
        "#TT...#.....#.....#",
        "###############.###",
        "#.....#.....#.....#",
        "#.....#.....#.....#",
        "#.................#",
        "#.....#.....#.....#",
        "#G....#.....#.....#",
        "###################",
    ),
    step_reward=0.0, goal_reward=1.0, pit_reward=0.0, pit_terminal=False, slip=0.0,
)
CHANNELS = 8


class Rooms:
    """Observation: one-hot row, one-hot column, one-hot channel (all zero away from the TV)."""

    def __init__(self, max_steps: int, noisy_tv: bool) -> None:
        self.world = GridWorld(ROOMS)
        self.max_steps = max_steps
        self.noisy_tv = noisy_tv
        self.n_states = self.world.n_states
        self.n_actions = self.world.n_actions
        self.obs_dim = self.world.height + self.world.width + CHANNELS
        self.t = 0

    @property
    def state(self) -> int:
        return self.world.state

    def watching(self, state: int) -> bool:
        return self.noisy_tv and self.world.cells[state] == "T"

    def observe(self, state: int, channel: int = -1) -> list[float]:
        """Observation of a cell. A negative channel means a blank screen."""
        out = [0.0] * self.obs_dim
        out[state // self.world.width] = 1.0
        out[self.world.height + state % self.world.width] = 1.0
        if channel >= 0:
            out[self.world.height + self.world.width + channel] = 1.0
        return out

    def _sense(self, rng: Rng) -> list[float]:
        return self.observe(
            self.state, rng.integer(CHANNELS) if self.watching(self.state) else -1
        )

    def reset(self, rng: Rng) -> list[float]:
        self.world.reset()
        self.t = 0
        return self._sense(rng)

    def step(self, action: int, rng: Rng) -> Step:
        _, reward, reached = self.world.step(action, rng)
        self.t += 1
        return Step(self._sense(rng), reward, reached, not reached and self.t >= self.max_steps)
