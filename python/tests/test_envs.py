from __future__ import annotations

import math

import pytest

from rl.core.rng import Rng
from rl.envs.control import CartPole, Pendulum, PointNav
from rl.envs.gridworld import GridWorld, load_grid


@pytest.mark.parametrize("name", ["maze", "cliff", "classic", "open"])
def test_grid_model_is_a_distribution(name: str) -> None:
    w = GridWorld(load_grid(name))
    for s in range(w.n_states):
        if w.is_wall(s) or w.is_terminal(s):
            continue
        for a in range(4):
            outs = w.outcomes(s, a)
            assert math.isclose(sum(o.prob for o in outs), 1.0)
            assert not any(w.is_wall(o.state) for o in outs)


def test_cliff_sends_the_agent_back_without_ending() -> None:
    w = GridWorld(load_grid("cliff"))
    s = w.reset()
    assert w.step(1, Rng(0)) == (s, -100.0, False)
    assert w.step(3, Rng(0)) == (s, -1.0, False)  # the border


def test_slip_frequency_matches_the_model() -> None:
    w = GridWorld(load_grid("classic"))
    rng = Rng(5)
    ups = 0
    for _ in range(5000):
        w.reset()
        ups += w.step(0, rng)[0] == w.start - w.width
    assert abs(ups / 5000 - 0.8) < 0.02


def test_cartpole_falls_and_times_out() -> None:
    env = CartPole(max_steps=5)
    env.reset(Rng(0))
    outs = [env.step([float(k % 2)]) for k in range(5)]
    assert outs[-1].truncated and not outs[-1].terminated
    env = CartPole()
    env.reset(Rng(0))
    n = 1
    while not env.step([1.0]).over:
        n += 1
    assert 5 < n < 15


def test_pendulum_energy_and_limits() -> None:
    env = Pendulum(max_steps=3)
    env.reset(Rng(0))
    env.th, env.w = math.pi, 0.0
    out = env.step([5.0])
    assert env.u == 2.0
    assert out.reward == pytest.approx(-(math.pi**2 + 0.004) / 10)
    env.step([0.0])
    assert env.step([0.0]).truncated


def test_point_nav_outcomes() -> None:
    env = PointNav()
    obs = env.reset(Rng(0))
    assert len(obs) == env.obs_dim == 10
    env.reset_to(8.0, 8.0)
    assert (out := env.step([1.0, 1.0])).terminated and out.reward > 1.0
    env.reset_to(0.4, 5.0)
    assert (out := env.step([-1.0, 0.0])).terminated and out.reward < -1.0
    env = PointNav(max_steps=1)
    env.reset_to(1.0, 1.0)
    assert env.step([0.0, 0.0]).truncated
