from __future__ import annotations

import pytest

from rl.envs.pillar import Pillar


def drive(env: Pillar, *legs: tuple[float, float, int]) -> tuple[float, bool, bool]:
    for ax, ay, steps in legs:
        for _ in range(steps):
            out = env.step([ax, ay])
            if out.over:
                return out.reward, out.terminated, out.truncated
    raise AssertionError("the drive did not end")


def test_straight_ahead_hits_the_pillar() -> None:
    env = Pillar()
    env.reset_to(*env.START)
    assert drive(env, (1.0, 0.0, 60)) == (0.0, True, False)
    assert env.x < env.OBSTACLE[0]


@pytest.mark.parametrize("side", [1.0, -1.0])
def test_both_sides_reach_the_goal(side: float) -> None:
    env = Pillar()
    env.reset_to(*env.START)
    legs = [(0.0, side, 5), (1.0, 0.0, 14), (0.0, -side, 5), (1.0, 0.0, 10)]
    assert drive(env, *legs) == (1.0, True, False)


def test_wall_ends_the_drive_and_waiting_only_truncates() -> None:
    env = Pillar()
    env.reset_to(*env.START)
    assert drive(env, (0.0, 1.0, 60)) == (0.0, True, False)
    env.reset_to(*env.START)
    assert drive(env, (0.0, 0.0, 60)) == (0.0, False, True)


def test_commands_are_clipped_and_the_observation_is_scaled() -> None:
    env = Pillar()
    assert env.reset_to(5.0, 3.0) == [0.0, 0.0]
    env.reset_to(*env.START)
    env.step([5.0, 0.0])
    assert env.pose() == pytest.approx([env.START[0] + env.SPEED, env.START[1]])
