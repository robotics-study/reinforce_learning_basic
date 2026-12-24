from __future__ import annotations

import numpy as np
from conftest import Train

from rl.core.rng import Rng
from rl.envs.control import CartPole
from rl.policy_gradient.common import Policy
from rl.policy_gradient.reinforce import gradient, gradient_noise, surrogate


def _toy() -> tuple[Policy, np.ndarray]:
    policy = Policy(CartPole(), 4, Rng(5))
    policy.net.weights[-1].data = policy.net.weights[-1].data * 50
    return policy, np.array([[0.3, -0.2, 0.1, 0.5]])


def test_exact_expectation_matches_the_finite_difference_and_ignores_the_baseline() -> None:
    """One state, two actions, one step: the expectation is a sum of two terms."""
    policy, obs = _toy()
    reward = np.array([1.0, 4.0])

    def expected(baseline: float) -> np.ndarray:
        probs = np.exp([policy.frozen(obs).log_prob(np.array([[a]])).item() for a in (0.0, 1.0)])
        total = np.zeros(sum(w.data.size for w in policy.params))
        for a in (0, 1):
            weight = np.array([[reward[a] - baseline]])
            loss = surrogate(policy, obs, np.array([[float(a)]]), weight)
            total -= probs[a] * gradient(loss, policy.params)
        return total

    def objective() -> float:
        logp = [policy.frozen(obs).log_prob(np.array([[a]])).item() for a in (0.0, 1.0)]
        return float(np.exp(logp) @ reward)

    numeric = []
    for w in policy.params:
        for index in np.ndindex(w.shape):
            old = w.data[index]
            w.data[index] = old + 1e-6
            up = objective()
            w.data[index] = old - 1e-6
            numeric.append((up - objective()) / 2e-6)
            w.data[index] = old
    np.testing.assert_allclose(expected(0.0), numeric, atol=1e-7)
    np.testing.assert_allclose(expected(2.5), numeric, atol=1e-7)


def test_gradient_noise_is_the_root_of_the_summed_variance() -> None:
    assert np.isclose(gradient_noise([np.array([0.0, 1.0]), np.array([2.0, 1.0])]), np.sqrt(2.0))


def test_learns_to_balance(train: Train) -> None:
    returns = [f.metrics["return"] for f in train("reinforce", seed=1, updates=60)]
    assert np.mean(returns[:5]) < 40
    assert np.mean(returns[-5:]) > 150


def test_baseline_reduces_the_gradient_noise(train: Train) -> None:
    on = train("reinforce", seed=2, updates=60)
    off = train("reinforce", seed=2, updates=60, baseline=False)
    late = [np.mean([f.metrics["grad_noise"] for f in run[-15:]]) for run in (on, off)]
    assert late[0] < 0.7 * late[1]


def test_whole_return_switch_runs(train: Train) -> None:
    assert len(train("reinforce", updates=3, reward_to_go=False)) == 3
