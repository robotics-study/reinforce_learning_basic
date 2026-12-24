from __future__ import annotations

import math

import numpy as np
import pytest

from rl.core.rng import Rng
from rl.envs.control import CartPole, Pendulum
from rl.nn.layers import MLP
from rl.nn.optim import Adam
from rl.nn.tensor import Tensor
from rl.policy_gradient.common import (
    Categorical,
    Collector,
    Distribution,
    Gaussian,
    Policy,
    fit_critic,
    make_critic,
    minibatches,
    normalized,
)


def test_categorical_matches_hand_values() -> None:
    old = Categorical(Tensor([[0.0, 0.0]]))
    new = Categorical(Tensor([[0.0, math.log(3.0)]]))  # probabilities 1/4 and 3/4
    assert np.isclose(new.log_prob(np.array([[1.0]])).item(), math.log(0.75))
    assert np.isclose(new.entropy().item(), -0.25 * math.log(0.25) - 0.75 * math.log(0.75))
    assert np.isclose(new.kl_from(old).item(), 0.5 * math.log(2.0) + 0.5 * math.log(2.0 / 3.0))


def test_gaussian_kl_matches_the_closed_form() -> None:
    old = Gaussian(Tensor([[0.0]]), Tensor([[0.0]]))
    new = Gaussian(Tensor([[1.0]]), Tensor([[math.log(2.0)]]))
    assert np.isclose(new.kl_from(old).item(), math.log(2.0) + 2.0 / 8.0 - 0.5)
    assert np.isclose(old.kl_from(old).item(), 0.0)


@pytest.mark.parametrize("dist", [
    Categorical(Tensor([[0.3, -0.2, 1.0]])),
    Gaussian(Tensor([[0.5]]), Tensor([[-0.3]])),
])
def test_kl_equals_the_average_log_ratio_of_samples(dist: Distribution) -> None:
    rng = Rng(3)
    other: Distribution
    if isinstance(dist, Categorical):
        other = Categorical(Tensor([[0.0, 0.0, 0.0]]))
    else:
        other = Gaussian(Tensor([[0.2]]), Tensor([[0.0]]))
    acts = np.array([dist.sample(rng)[0] for _ in range(20000)])
    if isinstance(dist, Categorical):
        ratios = [
            (dist.log_prob(a[None]).item() - other.log_prob(a[None]).item()) for a in acts[:5000]
        ]
    else:
        ratios = (dist.log_prob(acts).data - other.log_prob(acts).data)[:, 0].tolist()
    assert np.isclose(np.mean(ratios), other.kl_from(dist).item(), atol=0.03)


def test_kl_needs_the_same_family() -> None:
    cat, gauss = Categorical(Tensor([[0.0, 0.0]])), Gaussian(Tensor([[0.0]]), Tensor([[0.0]]))
    with pytest.raises(TypeError):
        cat.kl_from(gauss)
    with pytest.raises(TypeError):
        gauss.kl_from(cat)


def test_rows_selects_states() -> None:
    cat = Categorical(Tensor([[0.0, 1.0], [2.0, 3.0]]))
    np.testing.assert_array_equal(cat.rows([1]).logits.data, [[2.0, 3.0]])
    gauss = Gaussian(Tensor([[1.0], [2.0]]), Tensor([[0.0]]))
    np.testing.assert_array_equal(gauss.rows([1, 0]).mean.data, [[2.0], [1.0]])


def test_first_policy_ignores_the_state_and_frozen_is_a_copy() -> None:
    rng = Rng(0)
    policy = Policy(CartPole(), 16, rng)
    obs = np.array([[0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 0.1, -1.0]])
    before = policy.frozen(obs)
    assert np.isclose(before.entropy().data, math.log(2.0), atol=1e-2).all()
    gauss = Policy(Pendulum(), 8, rng)
    assert len(gauss.params) == len(gauss.net.params) + 1
    held = gauss.frozen([[1.0, 0.0, 0.0]])
    gauss.log_std.data = gauss.log_std.data + 1.0
    assert isinstance(held, Gaussian) and held.log_std.data[0, 0] == -0.5


def test_rollout_blocks_are_contiguous_and_marked() -> None:
    rng = Rng(1)
    envs = [CartPole(max_steps=7) for _ in range(3)]
    policy = Policy(envs[0], 8, rng)
    collector = Collector(envs, rng, reward_scale=0.5)
    batch = collector.rollout(policy, 10)
    assert batch.obs.shape == (30, 4) and set(batch.rew) == {0.5}
    for t in range(29):
        if not batch.cut[t]:
            np.testing.assert_array_equal(batch.next_obs[t], batch.obs[t + 1])
    # Nothing falls within 7 steps, so step 7 is a time limit and step 10 the end of the block.
    assert not any(batch.terminated)
    assert [t for t in range(30) if batch.truncated[t]] == [6, 16, 26]
    assert [t for t in range(30) if batch.cut[t]] == [6, 9, 16, 19, 26, 29]
    assert collector.returns == [7.0, 7.0, 7.0]
    assert len(collector.poses) == 2 * 8
    collector.rollout(policy, 2)
    assert collector.returns == [7.0, 7.0, 7.0]  # no episode ended: the last result stays


def test_advantages_with_a_perfect_critic_are_zero() -> None:
    rng = Rng(2)
    envs = [CartPole(max_steps=5)]
    collector = Collector(envs, rng)
    batch = collector.rollout(Policy(envs[0], 8, rng), 12)
    critic = make_critic(envs[0], 4, rng)
    for w in critic.params:
        w.data = np.zeros(w.shape)
    critic.biases[-1].data = np.array([[10.0]])  # 1 / (1 - 0.9): the pole never falls here
    adv, target = batch.advantages(critic, 0.9, 0.95)
    np.testing.assert_allclose(adv, 0.0, atol=1e-12)
    np.testing.assert_allclose(target, 10.0)


def test_minibatches_and_normalization() -> None:
    parts = list(minibatches(10, 4, Rng(0)))
    assert [len(p) for p in parts] == [4, 4, 2]
    assert sorted(i for p in parts for i in p) == list(range(10))
    z = normalized(np.array([[1.0], [2.0], [3.0]]))
    assert np.isclose(z.mean(), 0.0) and np.isclose(z.std(), 1.0)
    np.testing.assert_array_equal(normalized(np.ones((3, 1))), 0.0)


def test_fit_critic_reduces_the_error() -> None:
    rng = Rng(0)
    critic = MLP([1, 16, 1], rng, "tanh")
    x = np.linspace(-1, 1, 64)[:, None]
    y = np.sin(2.0 * x)
    before = float(np.mean((critic.predict(x) - y) ** 2))
    fit_critic(critic, Adam(critic.params, 0.01), x, y, 60, 16, rng)
    assert float(np.mean((critic.predict(x) - y) ** 2)) < 0.05 * before
