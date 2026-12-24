"""Adam (Kingma & Ba, 2015) with optional global-norm gradient clipping."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from rl.nn.tensor import Tensor


class Adam:
    def __init__(
        self, params: Sequence[Tensor], lr: float, max_norm: float = 0.0, eps: float = 1e-8
    ) -> None:
        self.params = list(params)
        self.lr = lr
        self.max_norm = max_norm  # 0 disables clipping
        self.eps = eps
        self._m = [np.zeros_like(p.data) for p in self.params]
        self._v = [np.zeros_like(p.data) for p in self.params]
        self._t = 0

    def step(self, loss: Tensor) -> float:
        """Backpropagate `loss`, take one step, and return the gradient norm before clipping."""
        for p in self.params:
            p.grad = None
        loss.backward()
        grads = [p.grad if p.grad is not None else np.zeros_like(p.data) for p in self.params]
        norm = math.sqrt(sum(float((g * g).sum()) for g in grads))
        scale = self.max_norm / norm if 0.0 < self.max_norm < norm else 1.0
        self._t += 1
        c1 = 1.0 - 0.9**self._t
        c2 = 1.0 - 0.999**self._t
        for k, p in enumerate(self.params):
            g = grads[k] * scale
            self._m[k] = 0.9 * self._m[k] + 0.1 * g
            self._v[k] = 0.999 * self._v[k] + 0.001 * g * g
            p.data = p.data - self.lr * (self._m[k] / c1) / (np.sqrt(self._v[k] / c2) + self.eps)
        return norm
