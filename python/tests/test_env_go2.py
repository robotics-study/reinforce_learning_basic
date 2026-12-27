import math

import numpy as np
import pytest

from rl.core.rng import Rng
from rl.envs.go2 import LEFT, N_JOINTS, RIGHT, SIDE, Go2


def test_stands_still_without_an_action() -> None:
    env = Go2(command=0.6, gait=False, reward="linear", joints=False)
    env.reset(Rng(1))
    for _ in range(100):
        obs, _, fell = env.step([0.0] * N_JOINTS)
        assert not fell
    assert abs(float(env.data.qpos[0])) < 0.1
    assert float(env.data.qpos[2]) == pytest.approx(0.26, abs=0.04)
    assert abs(obs[0]) < 0.1 and abs(obs[1]) < 0.1  # level


def test_observation_and_pose_sizes() -> None:
    small, large = Go2(0.6, True, "linear", False), Go2(0.6, True, "linear", True)
    assert len(small.reset(Rng(1))) == small.obs_dim == 13
    assert len(large.reset(Rng(1))) == large.obs_dim == 37
    pose = small.pose()
    assert len(pose) == 13 * 7
    assert math.hypot(*pose[3:7]) == pytest.approx(1.0)


def test_heading_enters_the_observation() -> None:
    env = Go2(0.6, False, "linear", False)
    env.reset(Rng(1))
    angle = 0.5
    env.data.qpos[3:7] = [math.cos(angle / 2), 0, 0, math.sin(angle / 2)]
    env.data.qvel[0:2] = [math.cos(angle), math.sin(angle)]  # one metre per second straight ahead
    obs = env.observe()
    assert obs[8] == pytest.approx(angle)
    assert obs[6] == pytest.approx(1.0)
    assert obs[7] == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("reward", ["linear", "exp"])
def test_moving_at_the_requested_speed_pays_more(reward: str) -> None:
    def first_reward(speed: float) -> float:
        env = Go2(0.6, False, reward, False)
        env.reset(Rng(1))
        env.data.qvel[0] = speed
        return env.step([0.0] * N_JOINTS)[1]

    assert first_reward(0.8) > first_reward(0.0)


def test_fall_ends_the_rollout() -> None:
    env = Go2(0.6, False, "linear", False)
    env.reset(Rng(1))
    env.data.qpos[3:7] = [math.cos(0.8), math.sin(0.8), 0, 0]  # rolled by about 90 degrees
    assert env.step([0.0] * N_JOINTS)[2]


def test_reference_motion_alone_goes_nowhere() -> None:
    env = Go2(0.6, True, "linear", False)
    env.reset(Rng(1))
    for _ in range(200):
        assert not env.step([0.0] * N_JOINTS)[2]
    assert abs(float(env.data.qpos[0])) < 0.05


@pytest.mark.parametrize("joints", [False, True])
def test_mirrored_actions_move_the_mirrored_robot(joints: bool) -> None:
    left, right = Go2(0.6, True, "linear", joints), Go2(0.6, True, "linear", joints)
    for env in (left, right):
        env.reset(Rng(1))
        env.data.qpos[7:] = [0.0, 0.9, -1.8] * 4
        env.data.qvel[:] = 0.0
    right.phase = math.pi
    left.data.qvel[1], right.data.qvel[1] = 0.2, -0.2
    rng = np.random.default_rng(0)
    for _ in range(5):
        action = 0.5 * rng.normal(size=N_JOINTS)
        swapped = np.zeros(N_JOINTS)
        swapped[LEFT], swapped[RIGHT] = SIDE * action[RIGHT], SIDE * action[LEFT]
        left.step(action.tolist())
        right.step(swapped.tolist())
    a, b = np.array(left.observe()), np.array(right.observe())
    assert left.mirror(a) == pytest.approx(b, abs=0.05)
    assert left.mirror(left.mirror(a)) == pytest.approx(a)


def test_sliding_feet_cost_reward() -> None:
    def reward(speed: float) -> float:
        env = Go2(speed, False, "linear", False)  # asked for exactly the speed it has
        env.reset(Rng(1))
        env.data.qvel[0] = speed
        return env.step([0.0] * N_JOINTS)[1]

    assert reward(1.0) < reward(0.2)
