"""Reverse-mode automatic differentiation over 2-D float64 arrays.

Every deep algorithm here is built on this file, and document/src/libs/rl/nn/tensor.ts
mirrors it operation by operation, which is what lets the same networks train in the
browser. Everything is a matrix: a scalar is 1x1 and a batch is (batch, features).
Binary operations broadcast a dimension of size 1, as numpy does.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

Backward = Callable[[np.ndarray], None]


def _unbroadcast(grad: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Sum a gradient over the dimensions that were stretched in the forward pass."""
    for axis in (0, 1):
        if shape[axis] == 1 and grad.shape[axis] != 1:
            grad = grad.sum(axis=axis, keepdims=True)
    return grad


def _softplus(x: np.ndarray) -> np.ndarray:
    """log(1 + e^x), written so that a large |x| does not overflow."""
    out: np.ndarray = np.maximum(x, 0.0) + np.log1p(np.exp(-np.abs(x)))
    return out


class Tensor:
    def __init__(
        self,
        data: np.ndarray | Sequence[Sequence[float]] | float,
        parents: tuple[Tensor, ...] = (),
        backward: Backward | None = None,
        requires_grad: bool = False,
    ) -> None:
        arr = np.asarray(data, dtype=np.float64)
        self.data = arr if arr.ndim == 2 else np.atleast_2d(arr)
        self.requires_grad: bool = requires_grad or any(p.requires_grad for p in parents)
        self.parents = parents if self.requires_grad else ()
        self._backward = backward if self.requires_grad else None
        self.grad: np.ndarray | None = None

    @property
    def shape(self) -> tuple[int, int]:
        return (self.data.shape[0], self.data.shape[1])

    def item(self) -> float:
        return float(self.data[0, 0])

    def detach(self) -> Tensor:
        """Same values, cut off from the graph."""
        return Tensor(self.data)

    def _accumulate(self, grad: np.ndarray) -> None:
        if not self.requires_grad:
            return
        g = _unbroadcast(grad, self.data.shape)
        self.grad = g.copy() if self.grad is None else self.grad + g

    def backward(self) -> None:
        """Fill .grad of every tensor this scalar depends on."""
        if self.shape != (1, 1):
            raise ValueError("backward() needs a scalar")
        order: list[Tensor] = []
        seen: set[int] = set()
        stack: list[tuple[Tensor, bool]] = [(self, False)]
        while stack:
            node, expanded = stack.pop()
            if expanded:
                order.append(node)
            elif id(node) not in seen:
                seen.add(id(node))
                stack.append((node, True))
                stack.extend((p, False) for p in node.parents)
        # Only leaves accumulate across calls. A leftover gradient on a shared node would be
        # propagated a second time.
        for node in order:
            if node._backward is not None:
                node.grad = None
        self.grad = np.ones((1, 1))
        for node in reversed(order):
            if node._backward is not None and node.grad is not None:
                node._backward(node.grad)

    # --- arithmetic -------------------------------------------------------------
    def add(self, other: Tensor | float) -> Tensor:
        o = as_tensor(other)

        def back(g: np.ndarray) -> None:
            self._accumulate(g)
            o._accumulate(g)

        return Tensor(self.data + o.data, (self, o), back)

    def sub(self, other: Tensor | float) -> Tensor:
        o = as_tensor(other)

        def back(g: np.ndarray) -> None:
            self._accumulate(g)
            o._accumulate(-g)

        return Tensor(self.data - o.data, (self, o), back)

    def mul(self, other: Tensor | float) -> Tensor:
        o = as_tensor(other)

        def back(g: np.ndarray) -> None:
            self._accumulate(g * o.data)
            o._accumulate(g * self.data)

        return Tensor(self.data * o.data, (self, o), back)

    def div(self, other: Tensor | float) -> Tensor:
        o = as_tensor(other)

        def back(g: np.ndarray) -> None:
            self._accumulate(g / o.data)
            o._accumulate(-g * self.data / (o.data * o.data))

        return Tensor(self.data / o.data, (self, o), back)

    def matmul(self, other: Tensor) -> Tensor:
        def back(g: np.ndarray) -> None:
            if self.requires_grad:
                self._accumulate(g @ other.data.T)
            if other.requires_grad:
                other._accumulate(self.data.T @ g)

        return Tensor(self.data @ other.data, (self, other), back)

    def neg(self) -> Tensor:
        return self.mul(-1.0)

    __add__ = add
    __sub__ = sub
    __mul__ = mul
    __truediv__ = div
    __matmul__ = matmul
    __neg__ = neg

    # --- elementwise ------------------------------------------------------------
    def _unary(self, value: np.ndarray, local: np.ndarray) -> Tensor:
        return Tensor(value, (self,), lambda g: self._accumulate(g * local))

    def exp(self) -> Tensor:
        v = np.exp(self.data)
        return self._unary(v, v)

    def log(self) -> Tensor:
        return self._unary(np.log(self.data), 1.0 / self.data)

    def sqrt(self) -> Tensor:
        v = np.sqrt(self.data)
        return self._unary(v, 0.5 / v)

    def square(self) -> Tensor:
        return self._unary(self.data * self.data, 2.0 * self.data)

    def tanh(self) -> Tensor:
        v = np.tanh(self.data)
        return self._unary(v, 1.0 - v * v)

    def relu(self) -> Tensor:
        on = (self.data > 0.0).astype(np.float64)
        return self._unary(self.data * on, on)

    def sigmoid(self) -> Tensor:
        v = np.exp(-_softplus(-self.data))  # equals 1 / (1 + e^-x) without overflow
        return self._unary(v, v * (1.0 - v))

    def softplus(self) -> Tensor:
        """log(1 + e^x)."""
        return self._unary(_softplus(self.data), np.exp(-_softplus(-self.data)))

    def clip(self, low: float, high: float) -> Tensor:
        """Clamp; the gradient is zero outside [low, high]."""
        inside = ((self.data >= low) & (self.data <= high)).astype(np.float64)
        return self._unary(np.minimum(np.maximum(self.data, low), high), inside)

    def minimum(self, other: Tensor) -> Tensor:
        """Elementwise minimum of equal shapes; ties send the gradient to self."""
        first = (self.data <= other.data).astype(np.float64)

        def back(g: np.ndarray) -> None:
            self._accumulate(g * first)
            other._accumulate(g * (1.0 - first))

        return Tensor(np.where(first > 0.0, self.data, other.data), (self, other), back)

    # --- reductions and shape ---------------------------------------------------
    def sum(self, axis: int | None = None) -> Tensor:
        """Sum over everything, or over one axis (which stays with size 1)."""
        if axis is None:
            v = np.array([[self.data.sum()]])
        else:
            v = self.data.sum(axis=axis, keepdims=True)
        shape = self.data.shape
        return Tensor(v, (self,), lambda g: self._accumulate(np.broadcast_to(g, shape)))

    def mean(self, axis: int | None = None) -> Tensor:
        n = self.data.size if axis is None else self.data.shape[axis]
        return self.sum(axis).mul(1.0 / n)

    def log_softmax(self) -> Tensor:
        """Row-wise log-softmax."""
        z = self.data - self.data.max(axis=1, keepdims=True)
        v = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
        p = np.exp(v)
        return Tensor(
            v, (self,), lambda g: self._accumulate(g - p * g.sum(axis=1, keepdims=True))
        )

    def softmax(self) -> Tensor:
        return self.log_softmax().exp()

    def gather(self, index: Sequence[int]) -> Tensor:
        """One entry per row: out[i, 0] = self[i, index[i]]."""
        rows = np.arange(self.data.shape[0])
        cols = np.asarray(index, dtype=np.int64)

        def back(g: np.ndarray) -> None:
            full = np.zeros_like(self.data)
            full[rows, cols] = g[:, 0]
            self._accumulate(full)

        return Tensor(self.data[rows, cols][:, None], (self,), back)

    def rows(self, index: Sequence[int]) -> Tensor:
        """Select rows, repetitions allowed; this is also an embedding lookup."""
        idx = np.asarray(index, dtype=np.int64)

        def back(g: np.ndarray) -> None:
            full = np.zeros_like(self.data)
            np.add.at(full, idx, g)
            self._accumulate(full)

        return Tensor(self.data[idx], (self,), back)

    def cols(self, start: int, stop: int) -> Tensor:
        """Columns start..stop-1."""

        def back(g: np.ndarray) -> None:
            full = np.zeros_like(self.data)
            full[:, start:stop] = g
            self._accumulate(full)

        return Tensor(self.data[:, start:stop], (self,), back)

    def reshape(self, rows: int, cols: int) -> Tensor:
        """Row-major reshape."""
        shape = self.data.shape
        return Tensor(
            self.data.reshape(rows, cols), (self,), lambda g: self._accumulate(g.reshape(shape))
        )

    def transpose(self) -> Tensor:
        return Tensor(self.data.T, (self,), lambda g: self._accumulate(g.T))


def as_tensor(x: Tensor | float) -> Tensor:
    return x if isinstance(x, Tensor) else Tensor(np.array([[float(x)]]))


def concat(parts: Sequence[Tensor]) -> Tensor:
    """Join tensors with the same number of rows side by side."""
    edges = np.cumsum([0] + [p.shape[1] for p in parts])

    def back(g: np.ndarray) -> None:
        for p, a, b in zip(parts, edges[:-1], edges[1:], strict=True):
            p._accumulate(g[:, a:b])

    return Tensor(np.concatenate([p.data for p in parts], axis=1), tuple(parts), back)
