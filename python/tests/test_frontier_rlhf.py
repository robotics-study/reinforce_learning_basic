from __future__ import annotations

import numpy as np
from conftest import Train

from rl.core.rng import Rng
from rl.frontier.rlhf import RewardModel, word_counts


def test_word_counts() -> None:
    counts = word_counts([[1, 9, 9, 0]])
    assert counts.sum() == 4.0 and counts[0, 9] == 2.0


def test_reward_model_recovers_the_bradley_terry_gap() -> None:
    a, b = [1, 2, 4, 9, 0], [1, 2, 4, 0]
    # a wins 3 of 4 comparisons, so the maximum-likelihood gap is log 3.
    pairs = [(a, b), (a, b), (a, b), (b, a)]
    model = RewardModel(8, Rng(0))
    assert model.fit(pairs, 500, 0.01) == 0.75
    ra, rb = model.score([a, b])
    assert abs((ra - rb) - np.log(3.0)) < 0.01


def test_kl_penalty_separates_improvement_from_overoptimization(train: Train) -> None:
    held = train("rlhf", seed=1, iters=60, beta=0.5)
    free = train("rlhf", seed=1, iters=60, beta=0.0)
    start = held[0].metrics
    assert abs(start["kl"]) < 1e-9
    assert held[-1].metrics["true"] > start["true"] + 1.0
    # Without the penalty the learned reward goes higher and the true one collapses.
    assert free[-1].metrics["proxy"] > 2 * held[-1].metrics["proxy"]
    assert free[-1].metrics["true"] < start["true"] - 2.0
    assert free[-1].metrics["kl"] > 10.0
