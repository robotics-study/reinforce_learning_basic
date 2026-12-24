"""Pieces shared by the cart-pole learners of this section."""

from __future__ import annotations

import numpy as np

from rl.nn.tensor import Tensor

# Brings position, velocity, angle, and angular velocity to a similar size. The angle that
# decides everything stays within 0.21 rad, while velocities reach 3.
OBS_SCALE = [1.0 / 2.4, 0.5, 1.0 / 0.21, 0.5]


def scaled(obs: list[float]) -> list[float]:
    return [x * k for x, k in zip(obs, OBS_SCALE, strict=True)]


def huber(error: Tensor, weight: np.ndarray | None = None) -> Tensor:
    """Mean Huber loss: e^2 / 2 near zero, |e| - 1/2 beyond 1 (DQN's error clipping).

    `weight` holds one importance weight per sample.
    """
    small = error.clip(-1.0, 1.0)
    # With small = clip(e), the product small * (e - small / 2) gives both branches at once.
    loss = small.mul(error.sub(small.mul(0.5)))
    return (loss if weight is None else loss.mul(Tensor(weight))).mean()
