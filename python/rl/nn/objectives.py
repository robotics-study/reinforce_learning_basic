"""Pieces of the PPO loss that several sections use."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from rl.nn.tensor import Tensor


def clipped_objective(log_p: Tensor, old: np.ndarray, adv: np.ndarray, clip: float) -> Tensor:
    """PPO's per-sample objective min(ratio * A, clip(ratio) * A), to be maximized."""
    ratio = log_p.sub(Tensor(old)).exp()
    a = Tensor(adv)
    return ratio.mul(a).minimum(ratio.clip(1.0 - clip, 1.0 + clip).mul(a))


def standardized(x: Sequence[float] | np.ndarray) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    out: np.ndarray = (a - a.mean()) / (a.std() + 1e-8)
    return out
