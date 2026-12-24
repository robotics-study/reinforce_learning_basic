"""xoshiro128** generator shared bit for bit with the browser engine.

Every random number in this repository comes from here, so a seed reproduces the same
run in Python and in TypeScript. The generator works on 32-bit words because those are
fast in JavaScript (Math.imul); a 64-bit generator would need BigInt there.
Reference: Blackman & Vigna, "Scrambled Linear Pseudorandom Number Generators" (2021).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

_M = 0xFFFFFFFF


def _rotl(x: int, k: int) -> int:
    return ((x << k) & _M) | (x >> (32 - k))


class Rng:
    def __init__(self, seed: int) -> None:
        # splitmix32 spreads a small seed over the 128-bit state.
        x = seed & _M
        state = []
        for _ in range(4):
            x = (x + 0x9E3779B9) & _M
            z = x
            z = ((z ^ (z >> 16)) * 0x21F0AAAD) & _M
            z = ((z ^ (z >> 15)) * 0x735A2D97) & _M
            state.append(z ^ (z >> 15))
        self._s = state

    def next_u32(self) -> int:
        s = self._s
        out = (_rotl((s[1] * 5) & _M, 7) * 9) & _M
        t = (s[1] << 9) & _M
        s[2] ^= s[0]
        s[3] ^= s[1]
        s[1] ^= s[2]
        s[0] ^= s[3]
        s[2] ^= t
        s[3] = _rotl(s[3], 11)
        return out

    def uniform(self, low: float = 0.0, high: float = 1.0) -> float:
        """Uniform in [low, high), built from the top 53 bits of two draws."""
        hi = self.next_u32() >> 5
        lo = self.next_u32() >> 6
        return low + (high - low) * ((hi * 67108864 + lo) / 9007199254740992.0)

    def integer(self, n: int) -> int:
        """Uniform integer in [0, n)."""
        return int(self.uniform() * n)

    def gaussian(self, mu: float = 0.0, sigma: float = 1.0) -> float:
        """Box-Muller, cosine branch only, so every gaussian costs exactly two uniforms."""
        u1 = self.uniform()
        u2 = self.uniform()
        return mu + sigma * math.sqrt(-2.0 * math.log(1.0 - u1)) * math.cos(2.0 * math.pi * u2)

    def categorical(self, probs: Sequence[float]) -> int:
        """Index drawn from a probability vector by inverting its running sum."""
        u = self.uniform()
        acc = 0.0
        for i, p in enumerate(probs):
            acc += p
            if u < acc:
                return i
        return len(probs) - 1

    def permutation(self, n: int) -> list[int]:
        """Fisher-Yates shuffle of range(n)."""
        idx = list(range(n))
        for i in range(n - 1, 0, -1):
            j = self.integer(i + 1)
            idx[i], idx[j] = idx[j], idx[i]
        return idx
