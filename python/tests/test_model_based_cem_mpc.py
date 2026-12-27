from __future__ import annotations

import math

import numpy as np
import pytest
from conftest import Train

from rl.core.frame import RunContext
from rl.core.params import load_config, resolve
from rl.core.rng import Rng
from rl.envs.control import Pendulum
from rl.model_based.cem_mpc import evaluate, features, nll, plan, reward, true_dynamics
from rl.nn.layers import MLP
from rl.nn.optim import Adam

CONFIG = load_config("model_based", "cem_mpc")


def test_known_model_matches_the_simulator() -> None:
    env, rng = Pendulum(), Rng(3)
    env.reset(rng)
    step = true_dynamics(1)
    for _ in range(50):
        before = np.array([env.th, env.w])
        action = rng.uniform(-1.0, 1.0)
        got = reward(before, np.array(action))
        out = env.step([action])
        assert out.reward == pytest.approx(float(got))
        np.testing.assert_allclose(step(before, np.array(action), 0), [env.th, env.w])


def test_network_learns_the_noise_level() -> None:
    """The likelihood is minimized by the true mean and the true standard deviation."""
    rng = Rng(0)
    net = MLP([4, 16, 4], rng)
    opt = Adam(net.params, 0.01)
    x = features(np.zeros((400, 2)), np.zeros(400))
    y = np.array([[0.3 + 0.2 * rng.gaussian(), -0.1 + 0.05 * rng.gaussian()] for _ in range(400)])
    for _ in range(400):
        opt.step(nll(net, x, y))
    # At the optimum the loss is 1 + log(variance), averaged over the two outputs.
    want = 1.0 + 0.5 * (math.log(y[:, 0].var()) + math.log(y[:, 1].var()))
    assert nll(net, x, y).item() == pytest.approx(want, abs=0.02)


@pytest.mark.parametrize("kind", ["cem", "mppi", "random"])
def test_planners_approach_the_maximum(kind: str) -> None:
    goal = np.array([0.5, -0.3, 0.8])
    ctx = RunContext(resolve(CONFIG, {"planner": kind, "population": 200, "plan_iters": 6}))

    def score(plans: np.ndarray) -> np.ndarray:
        out: np.ndarray = -((plans - goal) ** 2).sum(axis=1)
        return out

    found = plan(ctx, score, np.zeros(3), Rng(0))
    assert np.abs(found - goal).max() < (0.05 if kind == "cem" else 0.3)


def test_evaluate_averages_over_particles() -> None:
    def drift(state: np.ndarray, action: np.ndarray, _: int) -> np.ndarray:
        out = state.copy()
        out[0, :, 1], out[1, :, 1] = 1.0, 3.0
        return out

    got = evaluate(drift, 2, np.array([0.0, 0.0]), np.zeros((4, 1)))
    np.testing.assert_allclose(got, -(0.1 * 1.0 + 0.1 * 9.0) / 2 / 10.0)


def test_learns_to_swing_up(train: Train) -> None:
    frames = train("cem_mpc", episodes=4, ensemble=2, population=48, repeat=2)
    returns = [f.metrics["return"] for f in frames]
    assert returns[0] < -80
    assert returns[-1] > -50
    assert frames[-1].metrics["error_first"] < 0.1 * frames[0].metrics["error_first"]
    assert len(frames[-1].arrays["predicted"]) == 5 * 2 * 21


def test_true_model_and_noise_run(train: Train) -> None:
    small = {"episodes": 2, "population": 16, "plan_iters": 1, "horizon": 4, "updates": 5}
    exact = train("cem_mpc", model="true", **small)
    assert exact[-1].metrics["error_last"] < 1e-9
    noisy = train("cem_mpc", model="true", noise=0.5, repeat=3, **small)
    assert noisy[-1].metrics["error_last"] > 1e-3
