from __future__ import annotations

import numpy as np
import pytest
from conftest import Train

from rl.core.rng import Rng
from rl.nn.tensor import Tensor
from rl.value_based.common import huber
from rl.value_based.dqn_extensions import DuelingNet, SumTree


def test_weighted_huber_scales_loss_and_gradient() -> None:
    e = Tensor([[0.5], [3.0]], requires_grad=True)
    loss = huber(e, np.array([[1.0], [0.5]]))
    assert loss.item() == pytest.approx((0.125 + 0.5 * 2.5) / 2)
    loss.backward()
    assert e.grad is not None
    np.testing.assert_allclose(e.grad[:, 0], [0.25, 0.25])


def test_dueling_network_averages_to_the_state_value() -> None:
    net = DuelingNet(3, 8, 4, Rng(0))
    x = np.array([[0.3, -0.2, 0.9], [1.0, 0.5, -0.4]])
    q = net(Tensor(x)).data
    np.testing.assert_allclose(q, net.predict(x))
    value = net.value.predict(np.maximum(net.trunk.predict(x), 0.0))
    np.testing.assert_allclose(q.mean(axis=1, keepdims=True), value)


def test_sum_tree_finds_leaves_by_mass() -> None:
    tree = SumTree(5)
    for i, v in enumerate([1.0, 0.0, 3.0, 2.0, 4.0]):
        tree.set(i, v)
    assert tree.total == 10.0
    assert [tree.find(m) for m in (0.0, 0.99, 1.0, 3.99, 4.0, 5.99, 6.0, 9.99)] == [
        0, 0, 2, 2, 3, 3, 4, 4,
    ]
    assert tree.find(10.5) == 4  # rounding past the total stays on the last non-empty leaf
    tree.set(4, 0.0)
    assert tree.total == 6.0 and tree.get(4) == 0.0


def test_learns_to_balance(train: Train) -> None:
    returns = [f.metrics["return"] for f in train("dqn_extensions", steps=6000)]
    assert np.mean(returns[:20]) < 40
    assert np.mean(returns[-10:]) > 120


@pytest.mark.parametrize("switch", ["double", "dueling", "prioritized"])
def test_each_switch_changes_the_run(train: Train, switch: str) -> None:
    off = {"double": False, "dueling": False, "prioritized": False, "n_step": 1}
    plain = train("dqn_extensions", steps=900, **off)
    changed = train("dqn_extensions", steps=900, **{**off, switch: True})
    assert plain[0].metrics["return"] > 0
    assert plain[-1].metrics["mean_q"] != changed[-1].metrics["mean_q"]


def test_all_switches_off_is_dqn(train: Train) -> None:
    plain = train("dqn_extensions", steps=1200, double=False, dueling=False,
                  prioritized=False, n_step=1)
    dqn = train("dqn", steps=1200)
    assert [f.metrics["return"] for f in plain] == [f.metrics["return"] for f in dqn]
    assert plain[-1].metrics["mean_q"] == pytest.approx(dqn[-1].metrics["mean_q"])
