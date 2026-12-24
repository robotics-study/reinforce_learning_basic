"""Multilayer perceptron and helpers that work on lists of parameters."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from rl.core.rng import Rng
from rl.nn.tensor import Tensor


def uniform_param(rows: int, cols: int, bound: float, rng: Rng) -> Tensor:
    """Trainable matrix with entries uniform in [-bound, bound), drawn row by row."""
    data = np.array([[rng.uniform(-bound, bound) for _ in range(cols)] for _ in range(rows)])
    return Tensor(data, requires_grad=True)


class MLP:
    """Fully connected network with a linear output layer.

    Weights use the uniform bound sqrt(6 / (fan_in + fan_out)) of Glorot & Bengio (2010).
    `out_scale` shrinks the last layer: a policy that starts near zero output starts close
    to uniform, which keeps early exploration unbiased.
    """

    def __init__(
        self, sizes: Sequence[int], rng: Rng, activation: str = "relu", out_scale: float = 1.0
    ) -> None:
        self.activation = activation
        self.weights: list[Tensor] = []
        self.biases: list[Tensor] = []
        for k, (n_in, n_out) in enumerate(zip(sizes[:-1], sizes[1:], strict=True)):
            bound = math.sqrt(6.0 / (n_in + n_out))
            if k == len(sizes) - 2:
                bound *= out_scale
            self.weights.append(uniform_param(n_in, n_out, bound, rng))
            self.biases.append(Tensor(np.zeros((1, n_out)), requires_grad=True))

    @property
    def params(self) -> list[Tensor]:
        return [p for pair in zip(self.weights, self.biases, strict=True) for p in pair]

    def __call__(self, x: Tensor) -> Tensor:
        last = len(self.weights) - 1
        for k, (w, b) in enumerate(zip(self.weights, self.biases, strict=True)):
            x = x.matmul(w).add(b)
            if k < last:
                x = x.tanh() if self.activation == "tanh" else x.relu()
        return x

    def predict(self, x: np.ndarray | Sequence[Sequence[float]]) -> np.ndarray:
        """Forward pass without building a graph."""
        h = np.asarray(x, dtype=np.float64)
        last = len(self.weights) - 1
        for k, (w, b) in enumerate(zip(self.weights, self.biases, strict=True)):
            h = h @ w.data + b.data
            if k < last:
                h = np.tanh(h) if self.activation == "tanh" else np.maximum(h, 0.0)
        return h


def copy_params(target: Sequence[Tensor], source: Sequence[Tensor]) -> None:
    for t, s in zip(target, source, strict=True):
        t.data = s.data.copy()


def soft_update(target: Sequence[Tensor], source: Sequence[Tensor], tau: float) -> None:
    """Polyak averaging: target <- (1 - tau) * target + tau * source."""
    for t, s in zip(target, source, strict=True):
        t.data = (1.0 - tau) * t.data + tau * s.data
