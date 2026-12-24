from __future__ import annotations

import numpy as np
from conftest import Train

from rl.nn.tensor import Tensor
from rl.value_based.dqn import huber


def test_huber_loss_and_gradient() -> None:
    e = Tensor([[0.5], [3.0], [-2.0]], requires_grad=True)
    loss = huber(e)
    assert np.isclose(loss.item(), (0.125 + 2.5 + 1.5) / 3)
    loss.backward()
    assert e.grad is not None
    np.testing.assert_allclose(e.grad[:, 0] * 3, [0.5, 1.0, -1.0])


def test_learns_to_balance(train: Train) -> None:
    returns = [f.metrics["return"] for f in train("dqn", steps=12000)]
    assert np.mean(returns[:20]) < 40
    assert np.mean(returns[-10:]) > 120


def test_ablation_switches_run(train: Train) -> None:
    assert train("dqn", steps=800, use_replay=False, use_target=False)
