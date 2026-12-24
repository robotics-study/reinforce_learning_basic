"""The random walk of Sutton & Barto (example 6.2 and section 7.1), used for prediction.

States 1..n lie on a line between two terminal states, 0 and n + 1. Every step goes left or
right with probability 1/2. Leaving on the left pays -1, on the right +1, all else 0.
"""

from __future__ import annotations

from rl.core.rng import Rng


class RandomWalk:
    def __init__(self, n: int) -> None:
        self.n = n
        self.start = (n + 1) // 2

    def true_values(self) -> list[float]:
        """Undiscounted values, linear between the exits. Terminal states count as 0."""
        inner = [2.0 * s / (self.n + 1) - 1.0 for s in range(1, self.n + 1)]
        return [0.0, *inner, 0.0]

    def episode(self, rng: Rng) -> tuple[list[int], list[float]]:
        """States S_0..S_T with the terminal one last, and rewards R_1..R_T."""
        s = self.start
        states, rewards = [s], []
        while 0 < s <= self.n:
            s += -1 if rng.uniform() < 0.5 else 1
            states.append(s)
            rewards.append(-1.0 if s == 0 else 1.0 if s == self.n + 1 else 0.0)
        return states, rewards
