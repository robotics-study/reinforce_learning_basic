"""Record one stride of a trained Go2 for scenes where the robot only follows a path.

    PYTHONPATH=python python tools/record_stride.py

Trains the policy of the Go2 page, lets it reach a steady walk, and writes the body poses of
one gait cycle relative to the trunk's position and heading on the floor.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from rl.core.frame import RunContext
from rl.core.params import load_config, resolve
from rl.envs.go2 import STEP_HZ
from rl.robotics.go2_walk import run

OUT = Path(__file__).resolve().parents[1] / "document" / "public" / "robots" / "go2_stride.json"
START = 150  # control steps, after the robot has reached its speed


def around_z(pose: np.ndarray, x: float, y: float, yaw: float) -> list[float]:
    """Move a body pose (position, quaternion) into the frame at (x, y) with that heading."""
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = pose[0] - x, pose[1] - y
    ch, sh = math.cos(yaw / 2), -math.sin(yaw / 2)
    w, i, j, k = pose[3:]
    turned = [ch * w - sh * k, ch * i - sh * j, ch * j + sh * i, ch * k + sh * w]
    return [c * dx + s * dy, -s * dx + c * dy, float(pose[2]), *turned]


def main() -> None:
    *_, last = run(RunContext(resolve(load_config("robotics", "go2_walk"), {}), 1))
    poses = np.array(last.arrays["poses"]).reshape(-1, 13, 7)
    steps = round(1 / STEP_HZ / 0.02)
    cycle = poses[START : START + steps]
    frames = []
    for bodies in cycle:
        w, x, y, z = bodies[0, 3:]
        yaw = math.atan2(2 * (x * y + w * z), 1 - 2 * (y * y + z * z))
        x0, y0 = bodies[0, :2]
        frames += [round(v, 4) for b in bodies for v in around_z(b, x0, y0, yaw)]
    length = float(np.linalg.norm(poses[START + steps, 0, :2] - cycle[0, 0, :2]))
    OUT.write_text(json.dumps({"frames": steps, "length": round(length, 3), "poses": frames}))
    print(OUT.name, steps, "frames", round(length, 3), "m")


if __name__ == "__main__":
    main()
