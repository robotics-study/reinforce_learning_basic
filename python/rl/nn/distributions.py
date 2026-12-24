"""Differentiable log-probabilities and entropies of the usual policy distributions."""

from __future__ import annotations

import math

import numpy as np

from rl.nn.tensor import Tensor

LOG_2PI = math.log(2.0 * math.pi)


def gaussian_log_prob(action: np.ndarray, mean: Tensor, log_std: Tensor) -> Tensor:
    """Log density of a diagonal Gaussian, one row per sample. `log_std` broadcasts."""
    z = Tensor(action).sub(mean).div(log_std.exp())
    return z.square().mul(-0.5).sub(log_std).sub(0.5 * LOG_2PI).sum(axis=1)


def gaussian_entropy(log_std: Tensor) -> Tensor:
    return log_std.add(0.5 * (LOG_2PI + 1.0)).sum(axis=1)


def categorical_entropy(logits: Tensor) -> Tensor:
    log_p = logits.log_softmax()
    return log_p.exp().mul(log_p).sum(axis=1).neg()


def squashed_log_prob(raw: Tensor, mean: Tensor, log_std: Tensor) -> Tensor:
    """Log density of tanh(raw) when raw is Gaussian (Haarnoja et al., 2018, appendix C).

    Gradients also flow through `raw`, which reparameterized policies need. The change of
    variables uses log(1 - tanh(u)^2) = 2 * (log 2 - u - softplus(-2u)), stable for large |u|.
    """
    z = raw.sub(mean).div(log_std.exp())
    log_normal = z.square().mul(-0.5).sub(log_std).sub(0.5 * LOG_2PI)
    log_det = raw.neg().sub(raw.mul(-2.0).softplus()).add(math.log(2.0)).mul(2.0)
    return log_normal.sub(log_det).sum(axis=1)
