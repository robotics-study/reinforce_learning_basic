from __future__ import annotations

import math

import numpy as np
from conftest import Train

from rl.continuous.sac import LOG_STD_MIN, sample_action, split_output, training_start
from rl.core.rng import Rng
from rl.envs.control import Pendulum, PointNav
from rl.nn.layers import MLP
from rl.nn.tensor import Tensor


def constant_actor(mean: float, log_std: float) -> MLP:
    net = MLP([1, 2], Rng(0))
    net.weights[0].data = np.zeros((1, 2))
    net.biases[0].data = np.array([[mean, log_std]])
    return net


def test_log_density_of_sampled_actions_integrates_to_one() -> None:
    # For a density p on [-1, 1], the mean of 1 / p over samples of p is the interval length.
    act, logp = sample_action(constant_actor(0.2, 0.0), np.zeros((40000, 1)), Rng(3))
    assert np.abs(act.data).max() < 1.0
    inside = np.abs(act.data[:, 0]) < 0.8
    np.testing.assert_allclose(np.mean(np.exp(-logp.data[:, 0]) * inside), 1.6, rtol=0.03)


def test_gradient_flows_through_the_sample() -> None:
    actor = constant_actor(0.0, -1.0)
    act, _ = sample_action(actor, np.zeros((1, 1)), Rng(0))
    eps = Rng(0).gaussian()
    act.sum().backward()
    grad = actor.biases[0].grad
    assert grad is not None
    slope = 1.0 - float(act.data[0, 0]) ** 2
    np.testing.assert_allclose(grad[0], [slope, slope * math.exp(-1.0) * eps])


def test_log_std_is_clipped() -> None:
    mean, log_std = split_output(Tensor([[0.5, -40.0]]))
    assert mean.item() == 0.5 and log_std.item() == LOG_STD_MIN


def test_training_starts_are_free_and_spread_out() -> None:
    env, rng = PointNav(), Rng(0)
    xs = []
    for _ in range(200):
        training_start(env, rng)
        assert not env._collides(env.x, env.y)
        xs.append(env.x)
    assert min(xs) < 2.0 and max(xs) > 8.0
    assert len(training_start(Pendulum(), rng)) == 3


def test_learns_the_swing_up_and_holds_the_entropy(train: Train) -> None:
    frames = train("sac", seed=1, steps=4400, eval_every=400)
    returns = [f.metrics["return"] for f in frames]
    assert returns[0] < -100 and np.mean(returns[-2:]) > -30
    assert abs(np.mean([f.metrics["entropy"] for f in frames[-3:]]) + 1.0) < 0.6
    assert frames[-1].metrics["alpha"] < 0.05


def test_fixed_temperature_and_robot_task(train: Train) -> None:
    frames = train("sac", env="pointnav", auto_alpha=False, alpha=0.3, steps=200, warmup=80)
    assert np.isclose(frames[-1].metrics["alpha"], 0.3)
    assert {"mean0", "sample5"} <= frames[-1].arrays.keys()
