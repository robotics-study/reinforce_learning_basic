from __future__ import annotations

import numpy as np
import pytest
from conftest import Train

from rl.core.rng import Rng
from rl.nn.optim import Adam
from rl.nn.tensor import Tensor
from rl.value_based.qr_dqn import action_scores, quantile_huber


def test_quantile_huber_by_hand() -> None:
    # tau = 0.25, 0.75; the target 1 is above the first prediction and below the second.
    theta = Tensor([[0.0, 1.5]], requires_grad=True)
    loss = quantile_huber(theta, np.array([[1.0]]), kappa=0.5)
    assert loss.item() == pytest.approx(0.25 * (1.0 - 0.25) + 0.25 * 0.5 * 0.25 / 0.5)
    loss.backward()
    assert theta.grad is not None
    np.testing.assert_allclose(theta.grad, [[-0.25, 0.25]])


def test_gradient_matches_finite_differences() -> None:
    rng = Rng(3)
    theta0 = np.array([[rng.gaussian() for _ in range(4)] for _ in range(3)])
    y = np.array([[rng.gaussian() for _ in range(5)] for _ in range(3)])
    theta = Tensor(theta0, requires_grad=True)
    quantile_huber(theta, y, 0.3).backward()
    assert theta.grad is not None
    for i, j in [(0, 0), (1, 3), (2, 2)]:
        shift = np.zeros_like(theta0)
        shift[i, j] = 1e-6
        up = quantile_huber(Tensor(theta0 + shift), y, 0.3).item()
        down = quantile_huber(Tensor(theta0 - shift), y, 0.3).item()
        assert theta.grad[i, j] == pytest.approx((up - down) / 2e-6, abs=1e-6)


def test_minimizer_is_the_quantile_vector() -> None:
    """With a small kappa the loss recovers the quantiles of a two-peak distribution."""
    rng = Rng(0)
    samples = [rng.gaussian(-10.0 if rng.uniform() < 0.25 else 0.0, 1.0) for _ in range(2000)]
    y = np.array([samples])
    theta = Tensor(np.zeros((1, 8)), requires_grad=True)
    opt = Adam([theta], 0.05)
    for _ in range(800):
        opt.step(quantile_huber(theta, y, 0.01))
    np.testing.assert_allclose(theta.data[0], np.quantile(samples, (np.arange(8) + 0.5) / 8),
                               atol=0.2)


def test_action_scores_mean_and_lower_tail() -> None:
    q = np.array([[-8.0, 0.0, 2.0, 4.0, -2.0, -2.0, -2.0, -1.0]])
    np.testing.assert_allclose(action_scores(q, 4, 1.0), [[-0.5, -1.75]])
    np.testing.assert_allclose(action_scores(q, 4, 0.5), [[-4.0, -2.0]])


def test_learns_a_route_and_its_return_distribution(train: Train) -> None:
    frames = train("qr_dqn", 1, steps=9000, rollouts=64, eval_every=3000)
    first, last = frames[0], frames[-1]
    assert last.metrics["return"] > -20 > first.metrics["return"]
    assert last.metrics["w1"] < 0.5 * first.metrics["w1"]
    assert last.arrays["returns"] == sorted(last.arrays["returns"])
    assert sum(last.arrays["path_sizes"]) == len(last.arrays["paths"])
    assert len(last.arrays["quantiles"]) == 32
