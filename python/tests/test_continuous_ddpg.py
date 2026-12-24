from __future__ import annotations

import numpy as np
from conftest import Train

from rl.continuous.ddpg import Noise
from rl.core.rng import Rng


def test_both_noise_kinds_have_the_same_spread_and_only_ou_is_correlated() -> None:
    lag = {}
    for kind in ("gaussian", "ou"):
        noise, rng = Noise(kind, 0.3, 1), Rng(0)
        x = np.array([noise.sample(rng)[0] for _ in range(20000)])
        assert abs(x.std() - 0.3) < 0.02
        lag[kind] = float(np.corrcoef(x[:-1], x[1:])[0, 1])
    assert abs(lag["gaussian"]) < 0.03
    assert abs(lag["ou"] - 0.85) < 0.03


def test_noise_reset_forgets_the_past() -> None:
    noise = Noise("ou", 1.0, 2)
    noise.sample(Rng(0))
    noise.reset()
    assert noise.x == [0.0, 0.0]


def test_learns_the_swing_up(train: Train) -> None:
    frames = train("ddpg", seed=2, steps=6000)
    returns = [f.metrics["return"] for f in frames]
    assert returns[0] < -100
    assert np.mean(returns[-5:]) > -30


def test_switches_run(train: Train) -> None:
    frames = train("ddpg", steps=300, warmup=100, noise=0.0, tau=1.0, eval_every=100, train_every=2)
    assert [f.t for f in frames] == [0, 100, 200, 300]
    assert frames[1].metrics["loss"] == 0.0 and frames[2].metrics["loss"] > 0.0
