from __future__ import annotations

import pytest
from conftest import Train

from rl.core.returns import discounted_returns
from rl.core.rng import Rng
from rl.envs.random_walk import RandomWalk
from rl.tabular.td_learning import batch_td, lambda_return, n_step, td_lambda, true_online

STATES, REWARDS = [2, 3, 2, 3, 4], [0.0, 0.0, 0.0, 1.0]  # a walk over states 1..3


def start() -> list[float]:
    return [0.0, -0.4, 0.1, 0.5, 0.0]


def test_td0_by_hand() -> None:
    v = start()
    n_step(v, [2, 3, 4], [0.0, 1.0], 0.5, 0.9, 1)
    assert v[2] == pytest.approx(0.1 + 0.5 * (0.9 * 0.5 - 0.1))
    assert v[3] == pytest.approx(0.5 + 0.5 * (1.0 - 0.5))


def test_long_n_step_is_monte_carlo() -> None:
    v, w = start(), start()
    n_step(v, STATES, REWARDS, 0.3, 0.9, 100)
    for s, g in zip(STATES, discounted_returns(REWARDS, 0.9), strict=False):
        w[s] += 0.3 * (g - w[s])
    assert v == pytest.approx(w)


@pytest.mark.parametrize("lam", [0.0, 0.6, 1.0])
def test_forward_and_backward_views_agree_offline_only(lam: float) -> None:
    walk, rng = RandomWalk(9), Rng(3)
    forward, backward = walk.true_values(), walk.true_values()
    for _ in range(5):
        states, rewards = walk.episode(rng)
        lambda_return(forward, states, rewards, 0.05, 0.95, lam)
        td_lambda(backward, states, rewards, 0.05, 0.95, lam, offline=True)
        assert backward == pytest.approx(forward, abs=1e-12)
    online = list(backward)
    td_lambda(online, states, rewards, 0.05, 0.95, lam, offline=False)
    lambda_return(forward, states, rewards, 0.05, 0.95, lam)
    assert online != pytest.approx(forward, abs=1e-6)


def test_trace_methods_reduce_to_td0() -> None:
    results = []
    for method in ("n_step", "td_lambda", "true_online"):
        v = start()
        if method == "n_step":
            n_step(v, STATES, REWARDS, 0.3, 0.9, 1)
        elif method == "td_lambda":
            td_lambda(v, STATES, REWARDS, 0.3, 0.9, 0.0, offline=False)
        else:
            true_online(v, STATES, REWARDS, 0.3, 0.9, 0.0)
        results.append(v)
    assert results[1] == pytest.approx(results[0])
    assert results[2] == pytest.approx(results[0])


def test_true_online_equals_the_online_forward_view() -> None:
    """At the end of an episode that view processes the full lambda-returns in order of time.

    Each target bootstraps from the table of its own horizon, so the horizons are replayed.
    """
    alpha, gamma, lam = 0.3, 0.9, 0.7
    tables = [start()]  # tables[h] is the value function at time h
    for h in range(1, len(REWARDS) + 1):
        v = start()
        for t in range(h):
            g, weight, total = 0.0, 1.0, 0.0
            for n in range(1, h - t + 1):
                g += gamma ** (n - 1) * REWARDS[t + n - 1]
                boot = g + gamma**n * tables[t + n - 1][STATES[t + n]]
                share = weight if n == h - t else (1 - lam) * weight
                total += share * boot
                weight *= lam
            v[STATES[t]] += alpha * (total - v[STATES[t]])
        tables.append(v)
    w = start()
    true_online(w, STATES, REWARDS, alpha, gamma, lam)
    assert w == pytest.approx(tables[-1])


def test_batch_td_is_the_certainty_equivalence_solution() -> None:
    counts = [[0, 0], [3, 1], [2, 5], [4, 4], [0, 0]]
    v = [0.0] * 5
    batch_td(v, counts, 0.9)
    for s in (1, 2, 3):
        left, right = counts[s]
        target = left * (-1.0 if s == 1 else 0.9 * v[s - 1])
        target += right * (1.0 if s == 3 else 0.9 * v[s + 1])
        assert v[s] == pytest.approx(target / (left + right), abs=1e-6)


@pytest.mark.parametrize("method", ["n_step", "lambda_return", "td_lambda", "true_online"])
def test_error_falls_during_training(train: Train, method: str) -> None:
    frames = train("td_learning", method=method, runs=10, alpha=0.05)
    assert frames[-1].metrics["rms"] < 0.6 * frames[0].metrics["rms"]
    assert any(frames[0].arrays["trace"]) == (method in ("td_lambda", "true_online"))


def test_bootstrapping_beats_monte_carlo_on_the_walk(train: Train) -> None:
    td = train("td_learning", n=1, runs=20)[-1].metrics["rms"]
    mc = train("td_learning", n=1000, runs=20)[-1].metrics["rms"]
    assert td < 0.5 * mc


def test_batch_td_beats_batch_monte_carlo(train: Train) -> None:
    frames = train("td_learning", task="batch", states=5, runs=40, episodes=30)
    assert frames[0].metrics["rms_td"] == pytest.approx(frames[0].metrics["rms_mc"], abs=1e-4)
    assert all(f.metrics["rms_td"] < f.metrics["rms_mc"] for f in frames[1:])
