from __future__ import annotations

import math

import numpy as np

from rl.core.returns import discounted_returns, gae
from rl.nn.distributions import (
    categorical_entropy,
    gaussian_entropy,
    gaussian_log_prob,
    squashed_log_prob,
)
from rl.nn.tensor import Tensor


def test_discounted_returns() -> None:
    assert discounted_returns([1.0, 2.0, 4.0], 0.5) == [3.0, 4.0, 4.0]
    assert discounted_returns([1.0], 0.5, last=10.0) == [6.0]


def test_gae_limits() -> None:
    rewards, values = [1.0, 2.0, 3.0], [0.5, 0.1, 0.2]
    next_values = [0.1, 0.2, 9.0]
    end = [False, False, True]
    # lambda = 1 is the Monte Carlo return minus the baseline, lambda = 0 the TD error.
    mc = gae(rewards, values, next_values, end, end, 0.9, 1.0)
    want = np.subtract(discounted_returns(rewards, 0.9), values)
    np.testing.assert_allclose(mc, want)
    td = gae(rewards, values, next_values, end, end, 0.9, 0.0)
    np.testing.assert_allclose(td, [1 + 0.09 - 0.5, 2 + 0.18 - 0.1, 2.8])


def test_gae_bootstraps_at_a_time_limit_and_does_not_leak_across_episodes() -> None:
    adv = gae([1.0, 1.0], [0.0, 0.0], [5.0, 0.0], [False, True], [True, True], 0.9, 0.95)
    np.testing.assert_allclose(adv, [5.5, 1.0])


def test_gaussian_density_and_entropy() -> None:
    lp = gaussian_log_prob(np.array([[0.3, -1.0]]), Tensor([[0.0, 1.0]]), Tensor([[0.0, 0.5]]))
    want = sum(
        -0.5 * ((a - m) / s) ** 2 - math.log(s * math.sqrt(2 * math.pi))
        for a, m, s in [(0.3, 0.0, 1.0), (-1.0, 1.0, math.exp(0.5))]
    )
    assert np.isclose(lp.item(), want)
    unit = gaussian_entropy(Tensor([[0.0]])).item()
    assert np.isclose(unit, 0.5 * math.log(2 * math.pi * math.e))


def test_categorical_entropy_is_largest_when_uniform() -> None:
    h = categorical_entropy(Tensor([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]])).data[:, 0]
    assert np.isclose(h[0], math.log(3))
    assert h[1] < h[0]


def test_squashed_density_integrates_to_one() -> None:
    raw = np.linspace(-8, 8, 4001)[:, None]
    logp = squashed_log_prob(Tensor(raw), Tensor([[0.4]]), Tensor([[-0.3]])).data[:, 0]
    x, y = np.tanh(raw[:, 0]), np.exp(logp)
    area = float((np.diff(x) * (y[1:] + y[:-1]) / 2).sum())
    assert np.isclose(area, 1.0, atol=1e-3)
