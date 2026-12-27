"""Unitree Go2 on flat ground, simulated by MuJoCo.

The action moves the targets of the 12 joint position controllers around a nominal motion:
a standing pose, or a trotting reference motion in which diagonal legs lift together.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import mujoco
import numpy as np

from rl.core.params import CONFIG_DIR
from rl.core.rng import Rng

STAND = (0.0, 0.9, -1.8)  # hip, thigh, calf of every leg
LEG_PHASE = (0.0, math.pi, math.pi, 0.0)  # FL, FR, RL, RR
SUBSTEPS = 5  # simulation steps of 4 ms per control step
STEP_HZ = 2.0
ACTION_SCALE = 0.4  # radians
LIFT = 0.2  # radians the thigh turns in the reference motion; the knee bends twice as far
# Radians the thigh swings a lifted foot forward and a planted one back. Lifting alone pushes the
# robot backward; this much makes the reference motion alone march on the spot.
SWEEP = 0.15
N_JOINTS = 12
FEET = ("FL_foot", "FR_foot", "RL_foot", "RR_foot")
# Joints of the left legs, their partners on the right, and the signs that mirror them.
LEFT, RIGHT = [0, 1, 2, 6, 7, 8], [3, 4, 5, 9, 10, 11]
SIDE = np.array([-1.0, 1.0, 1.0] * 2)


class Go2:
    def __init__(self, command: float, gait: bool, reward: str, joints: bool) -> None:
        self.command, self.gait, self.reward_kind, self.joints = command, gait, reward, joints
        self.model = mujoco.MjModel.from_xml_path(str(CONFIG_DIR / "envs" / "go2.xml"))
        self.data = mujoco.MjData(self.model)
        self.obs_dim = 13 + (2 * N_JOINTS if joints else 0)
        self.feet = [self.model.site(name).id for name in FEET]
        self.phase = 0.0
        self.last = [0.0] * N_JOINTS

    def reset(self, rng: Rng) -> list[float]:
        mujoco.mj_resetData(self.model, self.data)
        q = self.data.qpos
        q[2], q[3] = 0.28, 1.0
        for i in range(N_JOINTS):
            q[7 + i] = STAND[i % 3] + rng.uniform(-0.025, 0.025)
            self.data.ctrl[i] = STAND[i % 3]
        mujoco.mj_forward(self.model, self.data)
        self.phase = 0.0
        self.last = [0.0] * N_JOINTS
        return self.observe()

    def pose(self) -> list[float]:
        """Position and orientation (w, x, y, z) of every body except the world."""
        out: list[float] = []
        for p, r in zip(self.data.xpos[1:].tolist(), self.data.xquat[1:].tolist(), strict=True):
            out += p + r
        return out

    def _attitude(self) -> tuple[float, float, float, float]:
        """World's up axis seen from the body, and the heading."""
        w, x, y, z = self.data.qpos[3:7].tolist()
        yaw = math.atan2(2 * (x * y + w * z), 1 - 2 * (y * y + z * z))
        return 2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y), yaw

    def observe(self) -> list[float]:
        q, v = self.data.qpos.tolist(), self.data.qvel.tolist()
        w, x, y, z = q[3:7]
        gx, gy, _, yaw = self._attitude()
        # Velocity in the body frame. A real robot has to estimate this and the drift q[1].
        vx = (1 - 2 * (y * y + z * z)) * v[0] + 2 * (x * y + w * z) * v[1] + gx * v[2]
        vy = 2 * (x * y - w * z) * v[0] + (1 - 2 * (x * x + z * z)) * v[1] + gy * v[2]
        obs = [gx, gy, q[2] - 0.27, v[3], v[4], v[5], vx, vy, yaw, q[1]]
        if self.joints:
            obs += [q[7 + i] - STAND[i % 3] for i in range(N_JOINTS)] + v[6:]
        return [*obs, math.sin(self.phase), math.cos(self.phase), 1.0]

    def mirror(self, obs: np.ndarray) -> np.ndarray:
        """What the robot would observe if left and right were exchanged."""
        out = obs * 1.0
        # Roll, roll rate, yaw rate, sideways velocity, heading and drift change sign.
        out[[1, 3, 5, 7, 8, 9]] *= -1
        for start in range(10, self.obs_dim - 3, N_JOINTS):
            joints = obs[start : start + N_JOINTS]
            out[[start + i for i in LEFT]] = SIDE * joints[RIGHT]
            out[[start + i for i in RIGHT]] = SIDE * joints[LEFT]
        out[-3:-1] *= -1  # half a cycle later
        return out

    def step(self, action: Sequence[float]) -> tuple[list[float], float, bool]:
        effort = rate = 0.0
        before = self.data.site_xpos[self.feet].tolist()
        for i, raw in enumerate(action):
            a = min(1.0, max(-1.0, raw))
            effort += a * a
            rate += (a - self.last[i]) ** 2
            self.last[i] = a
            target = STAND[i % 3]
            if self.gait:
                angle = self.phase + LEG_PHASE[i // 3]
                lift = max(0.0, math.sin(angle))
                # The knee bends twice as far as the thigh turns, which lifts the foot straight up.
                target += (0.0, LIFT * lift + SWEEP * math.cos(angle), -2 * LIFT * lift)[i % 3]
            self.data.ctrl[i] = target + ACTION_SCALE * a
        for _ in range(SUBSTEPS):
            mujoco.mj_step(self.model, self.data)
        self.phase += 2 * math.pi * STEP_HZ * 0.02
        gx, gy, up, yaw = self._attitude()
        vx, vy, drift = float(self.data.qvel[0]), float(self.data.qvel[1]), float(self.data.qpos[1])
        if self.reward_kind == "linear":
            reward = 1.5 - 1.5 * abs(vx - self.command) / max(self.command, 0.1)
            reward += 0.2 - 0.5 * abs(vy) - yaw * yaw - drift * drift
        else:
            reward = math.exp(-((vx - self.command) ** 2 + vy * vy) / 0.1)
            reward += 0.5 * math.exp(-yaw * yaw / 0.1) + 0.3 * math.exp(-drift * drift / 0.05)
        reward -= 0.01 * effort + 0.05 * rate + gx * gx + gy * gy
        slip = 0.0
        for old, new in zip(before, self.data.site_xpos[self.feet].tolist(), strict=True):
            near = min(1.0, max(0.0, (0.05 - new[2]) / 0.03))  # 1 on the floor, 0 above 5 cm
            slip += near * math.sqrt((new[0] - old[0]) ** 2 + (new[1] - old[1]) ** 2) / 0.02
        reward -= 0.3 * slip
        fell = float(self.data.qpos[2]) < 0.16 or up < 0.5
        return self.observe(), reward, fell
