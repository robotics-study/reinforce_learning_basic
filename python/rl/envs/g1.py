"""Unitree G1 humanoid on flat ground, simulated by MuJoCo.

The policy moves the 12 leg joints around a reference stepping motion. The waist is held
still and the arms swing at the same gait phase. Observation and action follow the layout of
Unitree's own G1 training code: 47 numbers that a real robot can measure, and 12 joint targets.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import mujoco

from rl.core.params import CONFIG_DIR

# Slightly bent knees; legs, waist, left arm, right arm.
STAND = (
    -0.312, 0.0, 0.0, 0.669, -0.363, 0.0, -0.312, 0.0, 0.0, 0.669, -0.363, 0.0,
    0.0, 0.0, 0.073, 0.2, 0.22, 0.0, 1.0, 0.0, 0.0, 0.0, 0.2, -0.22, 0.0, 1.0, 0.0, 0.0, 0.0,
)  # fmt: skip
N_LEG = 12
OBS_DIM = 11 + 3 * N_LEG
SUBSTEPS = 5  # simulation steps of 4 ms per control step
DT = 0.02
STEP_HZ = 1.25
SWING = 0.45  # share of the cycle a foot spends in the air
LIFT = 0.25  # radians of hip and ankle motion in the reference; the knee moves twice as far
ACTION_SCALE = 0.25  # radians per unit of action
SHOULDERS = (15, 22)


def swing(phase: float) -> float:
    """Zero while the foot should stand, rising smoothly to 1 while it should be in the air."""
    return math.sin(math.pi * phase / SWING) ** 2 if phase < SWING else 0.0


class G1:
    obs_dim = OBS_DIM

    def __init__(self, model: mujoco.MjModel | None = None) -> None:
        self.model = model or mujoco.MjModel.from_xml_path(str(CONFIG_DIR / "envs" / "g1.xml"))
        self.data = mujoco.MjData(self.model)
        self.command = [0.0, 0.0, 0.0]  # forward, sideways (m/s), turning (rad/s)
        self.phase = 0.0
        self.last = [0.0] * N_LEG

    def reset(self) -> list[float]:
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = [0.0, 0.0, 0.76, 1.0, 0.0, 0.0, 0.0, *STAND]
        self.data.ctrl[:] = STAND
        mujoco.mj_forward(self.model, self.data)
        self.phase = 0.0
        self.last = [0.0] * N_LEG
        return self.observe()

    @property
    def standing(self) -> bool:
        """Without a command the gait phase stops and the robot stands on both feet."""
        return sum(abs(c) for c in self.command) < 0.05

    def push(self, dx: float, dy: float) -> None:
        """Change the velocity of the pelvis at once, in the robot's own directions (m/s)."""
        w, x, y, z = self.data.qpos[3:7].tolist()
        yaw = math.atan2(2 * (x * y + w * z), 1 - 2 * (y * y + z * z))
        self.data.qvel[0] += math.cos(yaw) * dx - math.sin(yaw) * dy
        self.data.qvel[1] += math.sin(yaw) * dx + math.cos(yaw) * dy

    def pose(self) -> list[float]:
        """Position and orientation (w, x, y, z) of every body except the world."""
        out: list[float] = []
        for p, r in zip(self.data.xpos[1:].tolist(), self.data.xquat[1:].tolist(), strict=True):
            out += p + r
        return out

    def up(self) -> list[float]:
        """World's up axis seen from the pelvis."""
        w, x, y, z = self.data.qpos[3:7].tolist()
        return [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]

    def velocity(self) -> tuple[float, float]:
        """Forward and sideways speed of the pelvis, in its own directions."""
        w, x, y, z = self.data.qpos[3:7].tolist()
        gx, gy, _ = self.up()
        v = self.data.qvel[:3].tolist()
        return (
            (1 - 2 * (y * y + z * z)) * v[0] + 2 * (x * y + w * z) * v[1] + gx * v[2],
            2 * (x * y - w * z) * v[0] + (1 - 2 * (x * x + z * z)) * v[1] + gy * v[2],
        )

    def observe(self) -> list[float]:
        q, v = self.data.qpos.tolist(), self.data.qvel.tolist()
        angle = 2 * math.pi * self.phase
        # A gait phase that kept running would make a robot that should stand march on the spot.
        beat = 0.0 if self.standing else 1.0
        return [
            *(0.25 * w for w in v[3:6]),
            *self.up(),
            *self.command,
            *(q[7 + i] - STAND[i] for i in range(N_LEG)),
            *(0.05 * v[6 + i] for i in range(N_LEG)),
            *self.last,
            beat * math.sin(angle),
            beat * math.cos(angle),
        ]

    def step(self, action: Sequence[float]) -> tuple[list[float], bool]:
        """Next observation and whether the robot has fallen."""
        self.last = [min(4.0, max(-4.0, a)) for a in action]
        target = list(STAND)
        for i, a in enumerate(self.last):
            target[i] += ACTION_SCALE * a
        for leg in (0, 1):
            phase = (self.phase + 0.5 * leg) % 1.0
            lift = 0.0 if self.standing else LIFT * swing(phase)
            target[6 * leg] -= lift
            target[6 * leg + 3] += 2 * lift
            target[6 * leg + 4] -= lift
        reach = 0.35 * math.sin(2 * math.pi * self.phase) * min(1.0, 1.5 * abs(self.command[0]))
        target[SHOULDERS[0]] += reach
        target[SHOULDERS[1]] -= reach
        self.data.ctrl[:] = target
        for _ in range(SUBSTEPS):
            mujoco.mj_step(self.model, self.data)
        self.phase = 0.0 if self.standing else (self.phase + DT * STEP_HZ) % 1.0
        return self.observe(), float(self.data.qpos[2]) < 0.5 or self.up()[2] < 0.6
