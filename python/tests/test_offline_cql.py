from __future__ import annotations

import math

import numpy as np
from conftest import Train

from rl.nn.tensor import Tensor
from rl.offline.cql import cql_regularizer, softmax


def test_gap_by_hand_and_as_cross_entropy() -> None:
    q, temperature = np.array([[1.0, 2.0, 0.5]]), 0.5
    soft_max = temperature * math.log(sum(math.exp(v / temperature) for v in q[0]))
    regularizer = cql_regularizer(Tensor(q), [0], temperature).item()
    np.testing.assert_allclose(regularizer, soft_max - 1.0)
    np.testing.assert_allclose(regularizer, -temperature * math.log(softmax(q, temperature)[0, 0]))


def test_gradient_pushes_policy_actions_down_and_the_logged_one_up() -> None:
    q = Tensor(np.array([[1.0, 1.2, 0.5]]), requires_grad=True)
    cql_regularizer(q, [0], 0.5).backward()
    want = softmax(q.data, 0.5) - np.array([[1.0, 0.0, 0.0]])
    assert q.grad is not None
    np.testing.assert_allclose(q.grad, want)


def test_tabular_fixed_point_is_a_lower_bound() -> None:
    # Two states, two actions, exact expectations: the case proved on the page.
    rng = np.random.default_rng(0)
    p = rng.dirichlet(np.ones(2), size=(2, 2))
    r, pi, beta = rng.random((2, 2)), np.array([[0.9, 0.1], [0.3, 0.7]]), np.full((2, 2), 0.5)

    def evaluate(alpha: float) -> np.ndarray:
        q = np.zeros((2, 2))
        for _ in range(500):
            q = r + 0.9 * p @ (pi * q).sum(axis=1) - alpha * (pi / beta - 1.0)
        value: np.ndarray = (pi * q).sum(axis=1)
        return value

    assert (evaluate(0.1) < evaluate(0.0)).all()


def test_conservative_policy_beats_the_plain_one_and_stays_below_its_return(train: Train) -> None:
    small = {"updates": 3000, "eval_every": 1000}
    cql = train("cql", seed=1, **small)[-1].metrics
    naive = train("cql", seed=1, alpha=0.0, **small)[-1].metrics
    assert cql["success"] > naive["success"]
    assert cql["predicted"] < 0.5
    # No return can exceed 1.
    assert naive["predicted"] > 1.5
