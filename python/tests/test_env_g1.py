import math

import pytest

from rl.envs.g1 import G1, N_LEG, OBS_DIM, STAND, SWING, swing


def test_swing_is_a_bump_in_the_first_part_of_the_cycle() -> None:
    assert swing(0.0) == 0.0
    assert swing(SWING / 2) == pytest.approx(1.0)
    assert swing(SWING) == swing(0.9) == 0.0


def test_stands_without_a_command_and_topples_with_the_reference_motion_alone() -> None:
    robot = G1()
    robot.reset()
    assert robot.standing
    assert not any(robot.step([0.0] * N_LEG)[1] for _ in range(50))

    robot.command = [0.6, 0.0, 0.0]
    robot.reset()
    assert not robot.standing
    assert any(robot.step([0.0] * N_LEG)[1] for _ in range(300))


def test_observation_layout() -> None:
    robot = G1()
    robot.command = [0.5, -0.1, 0.2]
    obs = robot.reset()
    assert len(obs) == OBS_DIM
    assert obs[3:6] == [0.0, 0.0, 1.0]  # upright
    assert obs[6:9] == [0.5, -0.1, 0.2]
    assert obs[9:21] == [0.0] * N_LEG  # joints in the standing pose
    assert obs[45:] == [0.0, 1.0]
    obs, _ = robot.step([9.0] * N_LEG)
    assert obs[33:45] == [4.0] * N_LEG  # actions are clipped


def test_push_acts_in_the_direction_the_robot_faces() -> None:
    robot = G1()
    robot.reset()
    robot.data.qpos[3:7] = [math.cos(math.pi / 4), 0, 0, math.sin(math.pi / 4)]  # facing +y
    robot.push(1.0, 0.0)
    assert robot.data.qvel[:2].tolist() == pytest.approx([0.0, 1.0])
    assert robot.velocity() == pytest.approx((1.0, 0.0))


def test_pose_starts_with_the_pelvis() -> None:
    robot = G1()
    robot.reset()
    assert len(robot.pose()) == 30 * 7
    assert robot.pose()[:7] == [0.0, 0.0, 0.76, 1.0, 0.0, 0.0, 0.0]
    assert robot.data.qpos[7:].tolist() == list(STAND)


def test_gait_phase_stops_while_standing() -> None:
    robot = G1()
    robot.reset()
    for _ in range(3):
        obs, _ = robot.step([0.0] * N_LEG)
        assert robot.phase == 0.0
        assert obs[45:] == [0.0, 0.0]
