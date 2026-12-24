from __future__ import annotations

import numpy as np

from rl.continuous.common import (
    BIAS_HORIZON,
    BIAS_STEPS,
    EVAL_SEED,
    EVAL_STARTS,
    MAP_ANGLES,
    MAP_SPEEDS,
    RETURN_STEPS,
    clip_action,
    evaluate_pendulum,
    frozen,
    pendulum_map,
    random_action,
    rollout,
)
from rl.core.rng import Rng
from rl.envs.control import Pendulum, PointNav
from rl.nn.layers import MLP
from rl.nn.tensor import Tensor


def test_frozen_reaches_the_input_but_not_the_weights() -> None:
    net = MLP([3, 8, 8, 1], Rng(0))
    x = np.array([[0.3, -0.2, 0.5], [1.0, 0.1, -0.4]])
    leaf = Tensor(x, requires_grad=True)
    out = frozen(net, leaf)
    np.testing.assert_allclose(out.data, net.predict(x))
    out.sum().backward()
    assert all(p.grad is None for p in net.params)
    h = 1e-6
    for i in range(2):
        for j in range(3):
            step = np.zeros_like(x)
            step[i, j] = h
            slope = (net.predict(x + step).sum() - net.predict(x - step).sum()) / (2 * h)
            assert leaf.grad is not None
            np.testing.assert_allclose(leaf.grad[i, j], slope, atol=1e-6)


def test_evaluation_matches_a_hand_rolled_return() -> None:
    gamma = 0.9
    critic = MLP([4, 4, 1], Rng(1))
    for w in critic.weights:
        w.data = np.zeros_like(w.data)
    critic.biases[-1].data = np.array([[-2.5]])
    ev = evaluate_pendulum(lambda o: np.zeros((len(o), 1)), critic, gamma)
    rng, totals, discounted = Rng(EVAL_SEED), [], []
    for env in [Pendulum(BIAS_HORIZON) for _ in range(EVAL_STARTS)]:
        env.reset(rng)
        rewards = [env.step([0.0]).reward for _ in range(BIAS_HORIZON)]
        totals.append(sum(rewards[:RETURN_STEPS]))
        for t in range(BIAS_STEPS):
            discounted.append(sum(gamma**k * r for k, r in enumerate(rewards[t:])))
    np.testing.assert_allclose(ev.ret, np.mean(totals))
    np.testing.assert_allclose(ev.observed, np.mean(discounted))
    np.testing.assert_allclose(ev.predicted, -2.5)
    assert len(ev.poses) == 2 * (RETURN_STEPS + 1)


def test_rollouts_end_separately() -> None:
    envs = [PointNav(), PointNav()]
    start = [envs[0].reset_to(8.0, 7.6), envs[1].reset_to(1.0, 1.0)]
    near, far = rollout(envs, start, lambda o: np.tile([0.3, 0.6], (len(o), 1)))
    assert near.terminated and near.rew[-1] > 0.9
    assert len(near.rew) < len(far.rew)
    assert len(far.poses) == 2 * (len(far.rew) + 1)


def test_policy_map_covers_the_state_space() -> None:
    speeds = pendulum_map(lambda o: o[:, 2:3])
    assert len(speeds) == MAP_ANGLES * MAP_SPEEDS
    assert speeds[0] == -1.0 and speeds[-1] == 1.0
    cosines = pendulum_map(lambda o: o[:, 0:1])
    assert cosines[MAP_ANGLES // 2] == 1.0  # the middle column is the upright pose


def test_action_helpers() -> None:
    assert clip_action([-3.0, 0.2, 5.0]) == [-1.0, 0.2, 1.0]
    draws = random_action(500, Rng(0))
    assert min(draws) >= -1.0 and max(draws) < 1.0 and abs(np.mean(draws)) < 0.1
