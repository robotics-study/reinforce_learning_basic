from __future__ import annotations

import numpy as np
import pytest
from conftest import Train

from rl.nn.tensor import Tensor
from rl.offline.iql import expectile_loss


@pytest.mark.parametrize("tau", [0.5, 0.7, 0.9])
def test_minimum_of_the_loss_is_the_two_point_expectile(tau: float) -> None:
    # One sample in three is worth 0.6, the others 0.
    sample = np.array([[0.6], [0.0], [0.0]])
    m = Tensor(np.array([[tau / (tau + (1 - tau) * 2) * 0.6]]), requires_grad=True)
    expectile_loss(Tensor(sample).sub(m), tau).backward()
    assert m.grad is not None
    np.testing.assert_allclose(m.grad, 0.0, atol=1e-12)


def test_high_expectile_stitches_the_short_way(train: Train) -> None:
    last = train("iql", seed=1, updates=1500, eval_every=500)[-1]
    assert last.metrics["moves"] == 13
    assert last.metrics["return"] == pytest.approx(0.9**12)
    assert last.metrics["v_start"] == pytest.approx(0.9**12, abs=0.08)
    assert last.arrays["path"][-1] == 7


def test_mean_regression_undervalues_the_crossing(train: Train) -> None:
    small = {"updates": 1500, "eval_every": 1500, "seed": 1}
    mean = train("iql", tau=0.5, **small)[-1].metrics
    high = train("iql", tau=0.9, **small)[-1].metrics
    assert mean["v_crossing"] < 0.7 * high["v_crossing"]


def test_without_advantages_the_policy_follows_the_majority(train: Train) -> None:
    last = train("iql", seed=1, beta=0.0, updates=1500, eval_every=1500)[-1]
    assert last.metrics["return"] == 0.0
    assert last.arrays["path"][-1] == 41
