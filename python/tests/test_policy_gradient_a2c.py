from __future__ import annotations

import numpy as np
from conftest import Train


def test_learns_to_balance(train: Train) -> None:
    returns = [f.metrics["return"] for f in train("a2c", seed=1, steps=60000)]
    assert np.mean(returns[:10]) < 40
    assert np.mean(returns[-20:]) > 140


def test_lambda_sets_the_spread_of_the_advantages(train: Train) -> None:
    spread = [
        np.mean([f.metrics["adv_std"] for f in train("a2c", seed=1, frames=30, lam=lam)])
        for lam in (0.0, 0.95, 1.0)
    ]
    assert spread[0] < spread[1] < spread[2]


def test_entropy_bonus_keeps_the_policy_random(train: Train) -> None:
    low, high = (
        train("a2c", seed=2, steps=30000, entropy_coef=c)[-1].metrics["entropy"] for c in (0.0, 0.1)
    )
    assert low < high
