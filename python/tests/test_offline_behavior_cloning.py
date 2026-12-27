from __future__ import annotations

import numpy as np
from conftest import Train

from rl.core.rng import Rng
from rl.envs.control import PointNav
from rl.nn.layers import MLP
from rl.offline.behavior_cloning import expert_labels, squared_action_error
from rl.offline.common import DOCK, rollout, steer


def test_labels_are_the_actions_of_the_expert() -> None:
    env = PointNav()
    ep = rollout(env, DOCK, lambda _: steer(env.x, env.y, env.GOAL, 0.2))
    np.testing.assert_allclose(expert_labels(ep, 0.2), ep.act)


def test_error_of_a_policy_that_stands_still_is_one() -> None:
    # Expert actions are unit vectors, so predicting zero misses each by exactly 1.
    policy = MLP([PointNav.obs_dim, 2], Rng(0))
    for p in policy.params:
        p.data = np.zeros_like(p.data)
    env = PointNav()
    ep = rollout(env, DOCK, lambda _: steer(env.x, env.y, env.GOAL, 0.2))
    np.testing.assert_allclose(squared_action_error(policy, [ep], 0.2), 1.0)


def test_cloning_learns_and_errs_more_on_its_own_states(train: Train) -> None:
    frames = train("behavior_cloning", seed=1, episodes=8, tests=12)
    # A policy that stands still has an error of 1.
    assert frames[-1].metrics["expert_state_error"] < 0.02
    early = [f.metrics for f in frames[1:]]
    own = np.mean([m["learner_state_error"] for m in early])
    assert own > 1.5 * np.mean([m["expert_state_error"] for m in early])


def test_dagger_starts_like_cloning_and_then_drives_itself(train: Train) -> None:
    small = {"episodes": 3, "tests": 3, "updates": 30}
    cloned = train("behavior_cloning", seed=2, **small)
    dagger = train("behavior_cloning", seed=2, dagger=True, **small)
    assert cloned[0].metrics == dagger[0].metrics
    assert cloned[1].arrays["demo"] != dagger[1].arrays["demo"]
    labels = [f.metrics["labels"] for f in dagger]
    assert labels == sorted(labels) and labels[0] < labels[-1]


def test_dagger_reaches_the_goal(train: Train) -> None:
    last = train("behavior_cloning", seed=1, dagger=True, episodes=15, tests=20)[-1]
    assert last.metrics["success"] >= 0.7
    assert last.metrics["learner_state_error"] < 0.1
