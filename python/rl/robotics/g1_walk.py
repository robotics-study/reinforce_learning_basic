"""Run the walking policy that `g1_train` learned for the Unitree G1 humanoid.

The browser runs the same policy on the same simulator. Training is not part of this file:
it took tens of millions of control steps, see rl/robotics/g1_train.py.
"""

from __future__ import annotations

import base64
import json
from collections.abc import Iterator

import numpy as np

from rl.core.frame import Frame, RunContext
from rl.core.params import CONFIG_DIR
from rl.envs.g1 import DT, G1

POLICY = CONFIG_DIR.parent / "policies" / "g1_walk.json"
SECOND = round(1 / DT)


class WalkPolicy:
    """tanh network from one snapshot of the training run; returns the mean action."""

    def __init__(self, snapshot: int) -> None:
        document = json.loads(POLICY.read_text())
        sizes = document["sizes"]
        entry = document["snapshots"][snapshot]
        flat = np.frombuffer(base64.b64decode(entry["weights"]), "<f4").astype(np.float64)
        self.steps: int = entry["steps"]
        self.layers: list[tuple[np.ndarray, np.ndarray]] = []
        at = 0
        for n_in, n_out in zip(sizes[:-1], sizes[1:], strict=True):
            weight = flat[at : at + n_in * n_out].reshape(n_in, n_out)
            at += n_in * n_out
            self.layers.append((weight, flat[at : at + n_out]))
            at += n_out

    def act(self, obs: list[float]) -> list[float]:
        x = np.array(obs)
        for weight, bias in self.layers[:-1]:
            x = np.tanh(x @ weight + bias)
        weight, bias = self.layers[-1]
        action: list[float] = (x @ weight + bias).tolist()
        return action


def run(ctx: RunContext) -> Iterator[Frame]:
    """One frame per simulated second. A fallen robot ends the run."""
    p = ctx.params
    robot, policy = G1(), WalkPolicy(p.i("snapshot"))
    robot.command = [p.f("forward"), p.f("sideways"), p.f("turn")]
    obs, poses, speed = robot.reset(), robot.pose(), 0.0
    for t in range(1, p.i("steps") + 1):
        if t == p.i("push_at"):
            robot.push(0.0, p.f("push"))
        obs, fell = robot.step(policy.act(obs))
        speed += robot.velocity()[0]
        poses += robot.pose()
        if fell or t % SECOND == 0 or t == p.i("steps"):
            yield Frame(t, {
                "speed": speed / ((t - 1) % SECOND + 1),
                "height": float(robot.data.qpos[2]),
                "fell": float(fell),
            }, {"poses": poses})
            poses, speed = [], 0.0
        if fell:
            return
