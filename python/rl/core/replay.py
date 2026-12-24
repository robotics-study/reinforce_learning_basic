"""Ring buffer of transitions for off-policy methods."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rl.core.rng import Rng


@dataclass(frozen=True)
class Batch:
    obs: np.ndarray  # (B, obs_dim)
    act: np.ndarray  # (B, act_dim); a discrete action is stored as one column
    rew: np.ndarray  # (B, 1)
    next_obs: np.ndarray  # (B, obs_dim)
    done: np.ndarray  # (B, 1); 1 only for true termination, never for a time limit
    index: list[int]


class ReplayBuffer:
    def __init__(self, capacity: int, obs_dim: int, act_dim: int) -> None:
        self.capacity = capacity
        self.obs = np.zeros((capacity, obs_dim))
        self.act = np.zeros((capacity, act_dim))
        self.rew = np.zeros((capacity, 1))
        self.next_obs = np.zeros((capacity, obs_dim))
        self.done = np.zeros((capacity, 1))
        self.size = 0
        self._head = 0

    def add(
        self,
        obs: list[float],
        act: list[float],
        rew: float,
        next_obs: list[float],
        terminated: bool,
    ) -> int:
        """Store one transition and return the slot it went to."""
        i = self._head
        self.obs[i] = obs
        self.act[i] = act
        self.rew[i, 0] = rew
        self.next_obs[i] = next_obs
        self.done[i, 0] = 1.0 if terminated else 0.0
        self._head = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
        return i

    def gather(self, index: list[int]) -> Batch:
        return Batch(
            self.obs[index], self.act[index], self.rew[index],
            self.next_obs[index], self.done[index], index,
        )

    def sample(self, n: int, rng: Rng) -> Batch:
        """Uniform sample with replacement."""
        return self.gather([rng.integer(self.size) for _ in range(n)])
