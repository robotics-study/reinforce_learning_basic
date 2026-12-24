from __future__ import annotations

import numpy as np
from conftest import Train

from rl.core.rng import Rng
from rl.envs.variable_cartpole import Physics
from rl.frontier.domain_randomization import draw, feature, nominal, physics, training_range


def test_physics_changes_one_constant() -> None:
    assert physics("length", 2.0) == Physics(length=2.0)
    assert physics("force", 3.0) == Physics(force=3.0)
    assert physics("delay", 4.0) == Physics(delay=4)


def test_training_range_grows_around_the_nominal_value() -> None:
    assert training_range("length", 0.0) == (0.5, 0.5)
    np.testing.assert_allclose(training_range("length", 1.0), (0.1, 5.0))
    rng = Rng(0)
    assert draw("length", 0.0, rng) == nominal("length")
    lengths = [draw("length", 1.0, rng) for _ in range(2000)]
    assert 0.1 <= min(lengths) < 0.12 and 4.5 < max(lengths) <= 5.0
    # Uniform in the logarithm: the median is the geometric mean of the ends.
    assert abs(np.median(lengths) - np.sqrt(0.5)) < 0.08
    assert {draw("delay", 1.0, rng) for _ in range(200)} == {float(k) for k in range(7)}


def test_feature_is_scaled() -> None:
    assert feature("length", 0.1) == -1.0 and np.isclose(feature("length", 5.0), 1.0)
    assert feature("delay", 3.0) == 0.0


def test_randomization_flattens_the_robustness_curve(train: Train) -> None:
    frames = train("domain_randomization", seed=1, iters=30, eval_every=30)
    first, last = frames[0], frames[-1]
    assert last.metrics["fixed_nominal"] > 150
    assert last.metrics["random_nominal"] > 120 > 2 * first.metrics["random_nominal"]
    # The longest poles, far from the nominal 0.5 m.
    assert np.mean(last.arrays["random"][-3:]) > np.mean(last.arrays["fixed"][-3:]) + 80


def test_privileged_policy_runs_on_every_axis(train: Train) -> None:
    for axis in ("force", "delay"):
        frames = train("domain_randomization", axis=axis, privileged=True, iters=1,
                       horizon=100, eval_episodes=1)
        assert len(frames[0].arrays["fixed"]) == len(frames[0].arrays["values"])
