from __future__ import annotations

import numpy as np

from rl.core.rng import Rng
from rl.envs.control import CartPole
from rl.envs.variable_cartpole import Physics, VariableCartPole


def test_nominal_physics_equals_the_shared_cartpole() -> None:
    a, b = CartPole(), VariableCartPole()
    np.testing.assert_allclose(a.reset(Rng(3)), b.reset(Rng(3), Physics()))
    for k in range(8):
        sa, sb = a.step([float(k % 2)]), b.step(k % 2)
        np.testing.assert_allclose(sa.obs, sb.obs, atol=1e-12)
        assert sa.over == sb.over


def test_delay_postpones_the_push() -> None:
    late, now = VariableCartPole(), VariableCartPole()
    start = late.reset(Rng(1), Physics(delay=2))
    now.reset(Rng(1), Physics(force=0.0))
    for _ in range(2):  # the first two steps feel no force at all
        assert late.step(1).obs == now.step(1).obs
    assert late.step(1).obs[1] > now.step(1).obs[1] + 0.1
    assert len(start) == 4


def test_a_longer_pole_falls_more_slowly() -> None:
    def steps(length: float) -> int:
        env = VariableCartPole()
        env.reset(Rng(2), Physics(length=length, force=0.0))
        n = 1
        while not env.step(0).over:
            n += 1
        return n

    assert steps(0.2) < steps(0.5) < steps(2.0)


def test_time_limit_truncates() -> None:
    env = VariableCartPole(max_steps=2)
    env.reset(Rng(0), Physics())
    env.step(1)
    out = env.step(0)
    assert out.truncated and not out.terminated
