from __future__ import annotations

import numpy as np
from conftest import Train

from rl.nn.tensor import Tensor
from rl.policy_gradient.ppo import adapted, clipped_objective

PENDULUM = {
    "env": "pendulum", "envs": 16, "minibatch": 256, "lr": 0.002, "gamma": 0.95,
    "reward_scale": 0.2,
}


def test_clipped_objective_and_its_gradient() -> None:
    ratio = Tensor([[1.5], [0.5], [1.5], [0.5], [1.1]], requires_grad=True)
    adv = Tensor([[1.0], [1.0], [-1.0], [-1.0], [2.0]])
    value = clipped_objective(ratio, adv, 0.2)
    np.testing.assert_allclose(value.data[:, 0], [1.2, 0.5, -1.5, -0.8, 2.2])
    value.sum().backward()
    assert ratio.grad is not None
    # Only the changes that already went too far in the good direction lose their gradient.
    np.testing.assert_allclose(ratio.grad[:, 0], [0.0, 1.0, -1.0, 0.0, 2.0])


def test_penalty_adaptation() -> None:
    assert adapted(1.0, 0.02, 0.01) == 2.0
    assert adapted(1.0, 0.005, 0.01) == 0.5
    assert adapted(1.0, 0.01, 0.01) == 1.0


def test_learns_to_balance(train: Train) -> None:
    returns = [f.metrics["return"] for f in train("ppo", seed=1, steps=30000)]
    assert np.mean(returns[:3]) < 60
    assert np.mean(returns[-5:]) > 180


def test_learns_to_swing_up(train: Train) -> None:
    returns = [f.metrics["return"] for f in train("ppo", seed=1, steps=52000, **PENDULUM)]
    assert np.mean(returns[:3]) < -90
    assert np.mean(returns[-3:]) > -50


def test_clipping_keeps_the_policy_close(train: Train) -> None:
    clip, free = (
        np.mean([f.metrics["kl"] for f in train("ppo", steps=10000, objective=o)])
        for o in ("clip", "none")
    )
    assert clip < 0.1 * free


def test_other_switches_run(train: Train) -> None:
    short = {"steps": 2048, "epochs": 1}
    assert train("ppo", objective="kl_penalty", normalize_adv=False, **short)
    # Counting the time limit as a failure lowers the learned values.
    assert train("ppo", bootstrap_timeout=False, **short)
