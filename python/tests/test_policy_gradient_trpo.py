from __future__ import annotations

import numpy as np
from conftest import Train

from rl.core.rng import Rng
from rl.envs.control import CartPole
from rl.policy_gradient.common import Policy
from rl.policy_gradient.trpo import (
    assign,
    conjugate_gradient,
    fisher_vector_product,
    flatten,
    gradient,
    jvp,
)


def _setup() -> tuple[Policy, np.ndarray, np.ndarray]:
    rng = Rng(4)
    policy = Policy(CartPole(), 5, rng)
    policy.net.weights[-1].data = policy.net.weights[-1].data * 80
    obs = np.array([[rng.gaussian() for _ in range(4)] for _ in range(12)])
    n = sum(w.data.size for w in policy.params)
    return policy, obs, np.array([rng.gaussian() for _ in range(n)])


def test_jvp_matches_finite_differences() -> None:
    policy, obs, v = _setup()
    theta = flatten([w.data for w in policy.params])
    out = []
    for eps in (1e-6, -1e-6):
        assign(policy.params, theta + eps * v)
        out.append(policy.net.predict(obs))
    assign(policy.params, theta)
    np.testing.assert_allclose(jvp(policy.net, obs, v), (out[0] - out[1]) / 2e-6, atol=1e-6)


def test_fisher_product_is_the_hessian_of_the_kl() -> None:
    policy, obs, v = _setup()
    old = policy.frozen(obs)
    theta = flatten([w.data for w in policy.params])
    grads = []
    for eps in (1e-5, -1e-5):
        assign(policy.params, theta + eps * v)
        grads.append(gradient(policy.dist(obs).kl_from(old).mean(), policy.params))
    assign(policy.params, theta)
    numeric = (grads[0] - grads[1]) / 2e-5
    np.testing.assert_allclose(fisher_vector_product(policy, obs, v), numeric, atol=1e-6)


def test_conjugate_gradient_solves_a_small_system() -> None:
    a = np.array([[4.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 2.0]])
    b = np.array([1.0, 2.0, 3.0])
    np.testing.assert_allclose(conjugate_gradient(lambda v: a @ v, b, 10), np.linalg.solve(a, b))


def test_learns_and_respects_the_trust_region(train: Train) -> None:
    frames = train("trpo", seed=1, updates=30)
    returns = [f.metrics["return"] for f in frames]
    assert np.mean(returns[:3]) < 60
    assert np.mean(returns[-5:]) > 180
    assert all(f.metrics["kl"] <= 0.01 and f.metrics["gain"] >= 0.0 for f in frames)


def test_without_line_search_the_constraint_is_broken(train: Train) -> None:
    frames = train("trpo", seed=1, updates=15, line_search=False, max_kl=0.1)
    assert max(f.metrics["kl"] for f in frames) > 0.1
    assert {f.metrics["fraction"] for f in frames} == {1.0}


def test_plain_gradient_direction_runs(train: Train) -> None:
    frames = train("trpo", updates=3, natural=False)
    assert all(f.metrics["kl"] <= 0.01 for f in frames)
