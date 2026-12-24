from __future__ import annotations

import math
import statistics

import pytest
from conftest import Train

from rl.core.rng import Rng
from rl.foundations.bandit import (
    UCB1,
    GradientBandit,
    Thompson,
    ValueGreedy,
    bernoulli_kl,
    draw_means,
    lai_robbins_constant,
    sample_beta,
)

SMALL = {"runs": 16, "steps": 1000, "frame_every": 100}


def test_means_have_the_requested_gap() -> None:
    for seed in range(5):
        means = sorted(draw_means(5, 0.1, Rng(seed)), reverse=True)
        assert means[0] == 0.7
        assert means[1] == pytest.approx(0.6)
        assert all(0.15 <= m <= 0.6 for m in means[2:])


def test_kl_and_lai_robbins_constant() -> None:
    assert bernoulli_kl(0.3, 0.3) == 0.0
    # kl(1/2, 1/4) = (1/2) ln 2 + (1/2) ln(2/3) = (1/2) ln(4/3)
    assert bernoulli_kl(0.5, 0.25) == pytest.approx(0.5 * math.log(4 / 3))
    assert lai_robbins_constant([0.25, 0.5]) == pytest.approx(0.25 / bernoulli_kl(0.25, 0.5))


def test_sample_average_and_constant_step() -> None:
    average, constant = ValueGreedy(2, 0.0, 5.0, 0.0), ValueGreedy(2, 0.0, 5.0, 0.1)
    for agent in (average, constant):
        for r in (1.0, 0.0, 0.0, 1.0):
            agent.update(0, r)
    # The first sample wipes out the initial value of a sample average.
    assert average.q == [pytest.approx(0.5), 5.0]
    assert constant.q[0] == pytest.approx(5 * 0.9**4 + 0.1 * 0.9**3 + 0.1)
    assert average.select(Rng(0)) == 1


def test_ucb_index_by_hand() -> None:
    agent = UCB1(2, 2.0)
    first = agent.select(Rng(3))
    agent.update(first, 1.0)
    assert agent.select(Rng(3)) == 1 - first  # an untried arm always comes next
    agent.update(1 - first, 0.0)
    agent.update(first, 0.0)
    height, _, high = agent.view()
    assert height[first] == 0.5
    assert high[first] == pytest.approx(0.5 + math.sqrt(2 * math.log(3) / 2))
    assert high[1 - first] == pytest.approx(math.sqrt(2 * math.log(3)))


def test_beta_sampler_matches_the_moments() -> None:
    rng = Rng(0)
    for a, b in ((1, 1), (3, 7), (40, 10)):
        xs = [sample_beta(a, b, rng) for _ in range(8000)]
        mean = a / (a + b)
        var = mean * (1 - mean) / (a + b + 1)
        assert statistics.fmean(xs) == pytest.approx(mean, abs=5 * math.sqrt(var / len(xs)))
        assert statistics.variance(xs) == pytest.approx(var, rel=0.1)


def test_thompson_posterior() -> None:
    agent = Thompson(2)
    for r in (1.0, 1.0, 0.0):
        agent.update(1, r)
    mean, low, high = agent.view()
    assert mean == [0.5, 0.6]
    assert low[1] < 0.6 < high[1] and high[1] - low[1] < high[0] - low[0]


def test_gradient_step_by_hand() -> None:
    plain = GradientBandit(2, 0.4, baseline=False)
    plain.update(0, 1.0)
    assert plain.h == pytest.approx([0.2, -0.2])
    assert plain.pi[0] == pytest.approx(1 / (1 + math.exp(-0.4)))
    # With a baseline equal to the reward, nothing moves.
    based = GradientBandit(2, 0.4, baseline=True)
    based.update(0, 1.0)
    before = list(based.h)
    based.update(1, 1.0)
    assert based.h == pytest.approx(before)


def test_regret_is_ordered_and_flattens(train: Train) -> None:
    frames = train("bandit", seed=1, **SMALL)
    half, last = frames[len(frames) // 2].metrics, frames[-1].metrics
    names = ("epsilon_greedy", "optimistic", "ucb1", "thompson", "gradient")
    assert min(names, key=lambda n: last[f"regret_{n}"]) == "thompson"
    assert last["optimal_thompson"] > 0.9
    assert last["regret_thompson"] - half["regret_thompson"] < 0.3 * half["regret_thompson"]
    # Uniform play would pull the best of five arms with probability 0.2.
    assert all(last[f"optimal_{n}"] > 0.5 for n in names)
    pulls = frames[-1].arrays["pulls"]
    assert [sum(pulls[5 * i : 5 * i + 5]) for i in range(5)] == [1000.0] * 5


def test_greedy_has_linear_regret(train: Train) -> None:
    greedy = train("bandit", seed=1, epsilon=0.0, **SMALL)[-1].metrics
    explore = train("bandit", seed=1, **SMALL)[-1].metrics
    assert greedy["regret_epsilon_greedy"] > 2 * explore["regret_epsilon_greedy"]
    # The streams are separate, so the other agents do not notice the change.
    assert greedy["regret_thompson"] == explore["regret_thompson"]


def test_ucb1_respects_its_bound(train: Train) -> None:
    last = train("bandit", seed=2, **SMALL)[-1]
    gaps = [max(last.arrays["means"]) - m for m in last.arrays["means"]]
    bound = sum(8 * math.log(last.t) / g + (1 + math.pi**2 / 3) * g for g in gaps if g > 0)
    assert last.metrics["regret_ucb1"] < bound


def test_baseline_switch_changes_only_the_gradient_agent(train: Train) -> None:
    on = train("bandit", frames=3, runs=5)[-1].metrics
    off = train("bandit", frames=3, runs=5, baseline=False)[-1].metrics
    assert on["regret_gradient"] != off["regret_gradient"]
    assert on["regret_ucb1"] == off["regret_ucb1"]
