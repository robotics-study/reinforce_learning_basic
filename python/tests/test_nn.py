from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

from rl.core.rng import Rng
from rl.nn.layers import MLP, copy_params, soft_update
from rl.nn.optim import Adam
from rl.nn.tensor import Tensor, concat

RNG = np.random.default_rng(0)
A = RNG.normal(size=(3, 4))
B = RNG.normal(size=(3, 4))
ROW = RNG.normal(size=(1, 4))
COL = RNG.normal(size=(3, 1))

OPS: dict[str, tuple[Callable[..., Tensor], list[np.ndarray]]] = {
    "add_row": (lambda a, b: a + b, [A, ROW]),
    "sub_col": (lambda a, b: a - b, [A, COL]),
    "mul": (lambda a, b: a * b, [A, B]),
    "mul_scalar": (lambda a: a * 3.0, [A]),
    "div": (lambda a, b: a / b, [A, np.abs(B) + 1]),
    "div_broadcast": (lambda a, b: a / b, [COL, np.abs(ROW) + 1]),
    "matmul": (lambda a, b: a @ b, [A, B.T]),
    "neg": (lambda a: -a, [A]),
    "exp": (lambda a: a.exp(), [A]),
    "log": (lambda a: a.log(), [np.abs(A) + 0.5]),
    "sqrt": (lambda a: a.sqrt(), [np.abs(A) + 0.5]),
    "square": (lambda a: a.square(), [A]),
    "tanh": (lambda a: a.tanh(), [A]),
    "relu": (lambda a: a.relu(), [A]),
    "sigmoid": (lambda a: a.sigmoid(), [A]),
    "softplus": (lambda a: a.softplus(), [A]),
    "clip": (lambda a: a.clip(-0.5, 0.5), [A]),
    "minimum": (lambda a, b: a.minimum(b), [A, B]),
    "sum0": (lambda a: a.sum(0), [A]),
    "mean1": (lambda a: a.mean(1), [A]),
    "log_softmax": (lambda a: a.log_softmax(), [A]),
    "softmax": (lambda a: a.softmax(), [A]),
    "gather": (lambda a: a.gather([1, 0, 3]), [A]),
    "rows": (lambda a: a.rows([2, 0, 2]), [A]),
    "cols": (lambda a: a.cols(1, 3), [A]),
    "reshape": (lambda a: a.reshape(4, 3), [A]),
    "transpose": (lambda a: a.transpose(), [A]),
    "concat": (lambda a, b: concat([a, b]), [A, COL]),
}


@pytest.mark.parametrize("name", OPS)
def test_gradient_matches_finite_differences(name: str) -> None:
    fn, inputs = OPS[name]
    tensors = [Tensor(x.copy(), requires_grad=True) for x in inputs]
    out = fn(*tensors)
    weight = np.random.default_rng(1).normal(size=out.shape)  # a generic scalar of the output
    (out * Tensor(weight)).sum().backward()
    for k, x in enumerate(inputs):
        numeric = np.zeros_like(x)
        for i in np.ndindex(*x.shape):
            vals = []
            for h in (1e-6, -1e-6):
                moved = [y.copy() for y in inputs]
                moved[k][i] += h
                vals.append(float((fn(*[Tensor(y) for y in moved]).data * weight).sum()))
            numeric[i] = (vals[0] - vals[1]) / 2e-6
        assert tensors[k].grad is not None
        np.testing.assert_allclose(tensors[k].grad, numeric, atol=1e-6, rtol=1e-5)


def test_shared_node_accumulates_both_paths() -> None:
    x = Tensor(3.0, requires_grad=True)
    (x * x + x).backward()
    assert x.grad is not None and x.grad[0, 0] == 7.0


def test_detach_stops_the_gradient() -> None:
    x = Tensor(3.0, requires_grad=True)
    (x * x.detach()).backward()
    assert x.grad is not None and x.grad[0, 0] == 3.0


def test_backward_needs_a_scalar() -> None:
    with pytest.raises(ValueError):
        Tensor(A, requires_grad=True).backward()


def test_softplus_survives_large_inputs() -> None:
    assert Tensor([[800.0, -800.0]]).softplus().data.tolist() == [[800.0, 0.0]]


@pytest.mark.parametrize("activation", ["relu", "tanh"])
def test_mlp_fits_xor(activation: str) -> None:
    x = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
    y = np.array([[0], [1], [1], [0]], dtype=float)
    net = MLP([2, 16, 1], Rng(3), activation)
    opt = Adam(net.params, 0.02, max_norm=1.0)
    for _ in range(600):
        opt.step(net(Tensor(x)).sub(Tensor(y)).square().mean())
    np.testing.assert_allclose(net.predict(x), y, atol=0.05)
    np.testing.assert_allclose(net.predict(x), net(Tensor(x)).data)


def test_target_updates() -> None:
    a, b = MLP([2, 2], Rng(0)), MLP([2, 2], Rng(1))
    mid = 0.75 * a.weights[0].data + 0.25 * b.weights[0].data
    soft_update(a.params, b.params, 0.25)
    np.testing.assert_allclose(a.weights[0].data, mid)
    copy_params(a.params, b.params)
    np.testing.assert_array_equal(a.weights[0].data, b.weights[0].data)


def test_second_backward_over_a_shared_node() -> None:
    x = Tensor([[2.0]], requires_grad=True)
    shared = x.square()
    shared.sum().backward()
    shared.mul(3.0).sum().backward()
    assert x.grad is not None
    assert x.grad.item() == 4.0 + 12.0  # leaves accumulate, the shared node starts over
