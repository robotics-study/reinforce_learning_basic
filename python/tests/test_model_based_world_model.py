from __future__ import annotations

import math
from typing import cast

import numpy as np
import pytest
from conftest import Train

from rl.core.params import load_config, resolve
from rl.core.rng import Rng
from rl.model_based.world_model import Behaviour, WorldModel, kl, lambda_returns, policy_probs
from rl.nn.tensor import Tensor

CONFIG = load_config("model_based", "world_model")


def test_lambda_returns_by_hand() -> None:
    rewards = np.array([[1.0], [2.0]])
    values = np.array([[9.0], [10.0], [20.0]])
    last = 2.0 + 0.5 * 20.0
    first = 1.0 + 0.5 * (0.2 * 10.0 + 0.8 * last)
    np.testing.assert_allclose(lambda_returns(rewards, values, 0.5, 0.8), [[first], [last]])


def test_kl_sums_over_the_variables_of_a_state() -> None:
    p = Tensor(np.log([[0.5, 0.5], [0.9, 0.1]]))
    q = Tensor(np.log([[0.25, 0.75], [0.9, 0.1]]))
    want = 0.5 * math.log(2.0) + 0.5 * math.log(0.5 / 0.75)
    np.testing.assert_allclose(kl(p, q, 2).data, [[want]])


def test_sample_is_one_hot_and_passes_the_gradient() -> None:
    p = resolve(CONFIG, {"groups": 2, "classes": 3})
    model = WorldModel(p, 4, 3, Rng(0))
    logits = Tensor([[2.0, 0.0, 0.0, 0.0, 0.0, 5.0]], requires_grad=True)
    z = model.sample(model.log_probs(logits), Rng(1))
    np.testing.assert_allclose(z.data.reshape(2, 3).sum(axis=1), 1.0)
    assert set(np.round(z.data.ravel(), 9)) == {0.0, 1.0}
    z.cols(0, 1).sum().backward()
    prob = float(np.exp(2.0) / (np.exp(2.0) + 2.0))
    assert logits.grad is not None
    assert logits.grad[0, 0] == pytest.approx(0.99 * prob * (1.0 - prob))


class ActionPays:
    """A finished world model in which action 2 is worth 1 and every other action nothing."""

    deter = 3

    class Reward:
        def predict(self, feat: np.ndarray) -> np.ndarray:
            return feat[:, 2:3]

    reward = Reward()

    def imagine(self, h: Tensor, z: Tensor, action: Tensor, rng: Rng) -> tuple[Tensor, Tensor]:
        return action, z


def test_policy_learns_from_imagined_rewards_alone() -> None:
    behaviour = Behaviour(resolve(CONFIG, {}), 4, 3, Rng(0))
    starts = np.zeros((32, 4))
    rng = Rng(1)
    model = cast(WorldModel, ActionPays())
    first = behaviour.train(model, starts, rng)
    for _ in range(150):
        last = behaviour.train(model, starts, rng)
    assert policy_probs(behaviour.actor, starts[:1])[0, 2] > 0.8
    assert last > 1.5 * first


def test_open_loop_prediction_approaches_reality(train: Train) -> None:
    frames = train("world_model", episodes=60, train_steps=6)
    error = [f.metrics["open_loop_error"] for f in frames]
    assert np.mean(error[-10:]) < 0.6 * np.mean(error[:10])
    assert frames[-1].metrics["image_loss"] < 0.5 * frames[10].metrics["image_loss"]


def test_ablation_switches_run(train: Train) -> None:
    frames = train(
        "world_model", episodes=3, warmup=1, train_steps=1, stochastic=False, recurrent=False
    )
    assert len(frames[-1].arrays["predicted"]) == 30 * 30
