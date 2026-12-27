from __future__ import annotations

import numpy as np
from conftest import Train

from rl.core.rng import Rng
from rl.envs.pillar import Pillar
from rl.nn.layers import MLP
from rl.offline.diffusion_policy import demonstration, denoise, noise_schedule


def test_schedule_runs_from_clean_to_almost_pure_noise() -> None:
    bar = noise_schedule(20)
    assert bar[0] == 1.0 and bar[-1] < 0.01
    assert (np.diff(bar) < 0).all()


def test_experts_use_both_sides_and_always_arrive() -> None:
    env, rng, above = Pillar(), Rng(0), 0
    for _ in range(40):
        obs, actions, points = demonstration(env, rng)
        assert len(obs) == len(actions) == len(points) // 2 - 1
        assert np.hypot(env.x - env.GOAL[0], env.y - env.GOAL[1]) < env.GOAL_RADIUS
        above += max(points[1::2]) > 4.5
    assert 10 <= above <= 30


class ExactNoise(MLP):
    """The best possible noise predictor when every clean action sequence is the same constant."""

    def __init__(self, value: float, bar: np.ndarray) -> None:
        super().__init__([1, 1], Rng(0))
        self.value, self.bar = value, bar

    def predict(self, x: np.ndarray) -> np.ndarray:  # type: ignore[override]
        ab = self.bar[1 + x[:, 3:].argmax(axis=1)][:, None]
        noise: np.ndarray = (x[:, 1:3] - np.sqrt(ab) * self.value) / np.sqrt(1.0 - ab)
        return noise


def test_reverse_process_recovers_the_data_with_an_exact_predictor() -> None:
    bar = noise_schedule(10)
    history = denoise(ExactNoise(0.4, bar), np.zeros((6, 1)), 2, bar, Rng(1))
    assert len(history) == 11
    assert np.abs(history[0] - 0.4).max() > 0.5
    np.testing.assert_allclose(history[-1], 0.4)


def test_diffusion_keeps_both_modes_where_regression_averages(train: Train) -> None:
    small = {"updates": 2500, "eval_every": 2500, "seed": 1, "averaging": 0.02}
    diffusion = train("diffusion_policy", **small)[-1]
    mse = train("diffusion_policy", policy="mse", **small)[-1]
    assert diffusion.metrics["success"] > mse.metrics["success"] + 0.2
    assert 0.0 < diffusion.metrics["above"] < 1.0
    # Sideways part of the first action sequence, twelve samples of 8 two-dimensional actions.
    sampled = np.array(diffusion.arrays["denoise"]).reshape(21, 12, 16)[-1, :, 1:8:2].mean(axis=1)
    assert sampled.max() > 0.3 and sampled.min() < -0.3
    sequences = np.array(mse.arrays["denoise"]).reshape(1, 12, 16)[0]
    np.testing.assert_allclose(sequences, sequences[:1].repeat(12, axis=0))


def test_unfinished_policy_still_reports_a_share(train: Train) -> None:
    frame = train(
        "diffusion_policy", updates=1, eval_every=1, tests=2, demos=2, levels=3, averaging=0.0
    )[0]
    assert frame.metrics["success"] == 0.0 and frame.metrics["above"] == 0.5
