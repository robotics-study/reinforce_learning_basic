"""PPO that teaches the Unitree G1 to walk; writes policies/g1_walk.json.

    python -m rl.robotics.g1_train --steps 30000000

Several processes simulate, one learns. This takes about half an hour on a laptop, too long
for the browser, so the site runs the saved policy (g1_walk). The file has no TypeScript
counterpart and may therefore use numpy's random numbers, which are faster than core/rng.
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import multiprocessing as mp
import time
from collections.abc import Sequence
from dataclasses import dataclass
from multiprocessing.connection import Connection
from pathlib import Path

import numpy as np

from rl.core.rng import Rng
from rl.envs.g1 import DT, G1, N_LEG, OBS_DIM, SWING
from rl.nn.distributions import gaussian_log_prob
from rl.nn.layers import MLP
from rl.nn.objectives import clipped_objective, standardized
from rl.nn.optim import Adam
from rl.nn.tensor import Tensor
from rl.robotics.g1_walk import POLICY

STATE_DIM = OBS_DIM + 6  # the critic also sees velocity, height, and foot heights
HIDDEN = 128
HORIZON = 24  # control steps per environment and update
EPISODE = 1000
GAMMA, LAMBDA, CLIP = 0.98, 0.95, 0.2
TARGET_KL = 0.01
REWARD_SCALE = 0.1  # keeps the critic's targets near 1
FOOT_LIFT = 0.09  # height a foot should reach in mid-swing (m)
SITES = ("left_foot", "right_foot")

# Seen in a mirror, the left leg becomes the right one, and rolling, yawing and sideways
# motion change their sign.
OTHER_LEG = np.array([6, 7, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5])
LEG_SIGN = np.array([1.0, -1.0, -1.0, 1.0, 1.0, -1.0] * 2)


def mirror_action(a: np.ndarray) -> np.ndarray:
    out: np.ndarray = a[:, OTHER_LEG] * LEG_SIGN
    return out


def mirror_state(s: np.ndarray) -> np.ndarray:
    """Works on observations and on the longer input of the critic."""
    parts = [
        s[:, 0:3] * [-1, 1, -1],
        s[:, 3:6] * [1, -1, 1],
        s[:, 6:9] * [1, -1, -1],
        *(mirror_action(s[:, k : k + N_LEG]) for k in (9, 21, 33)),
        -s[:, 45:47],  # half a cycle later
    ]
    if s.shape[1] > OBS_DIM:
        parts += [s[:, 47:48], -s[:, 48:49], s[:, 49:51], s[:, [52, 51]]]
    return np.concatenate(parts, axis=1)


class TrainingEnv:
    """The robot with everything only the simulator knows: reward, pushes, new commands."""

    def __init__(self, robot: G1, rng: np.random.Generator) -> None:
        self.robot, self.rng = robot, rng
        self.sites = [robot.model.site(name).id for name in SITES]
        self.level = 0.0  # 0 at the start of training, 1 at full difficulty
        self.reset()

    def reset(self) -> None:
        robot, rng = self.robot, self.rng
        robot.reset()
        robot.data.qpos[7 : 7 + N_LEG] += rng.uniform(-0.05, 0.05, N_LEG)
        robot.data.qvel[:6] = rng.uniform(-0.2, 0.2, 6)
        robot.phase = float(rng.random())
        self.age = 0
        self.feet = robot.data.site_xpos[self.sites].copy()
        self.new_command()

    def new_command(self) -> None:
        k, u = self.level, self.rng.uniform
        self.robot.command = [
            float(u(-0.4 * k, 0.5 + 0.5 * k)),
            float(u(-0.3, 0.3)) * k,
            float(u(-0.8, 0.8)) * (0.3 + 0.7 * k),
        ]
        if self.rng.random() < 0.1:
            self.robot.command = [0.0, 0.0, 0.0]

    def state(self) -> list[float]:
        q, v = self.robot.data.qpos, self.robot.data.qvel
        height = [4 * float(q[2]) - 3]
        feet = [10 * float(z) for z in self.feet[:, 2]]
        return [*self.robot.observe(), *self.robot.velocity(), float(v[2]), *height, *feet]

    def step(self, action: np.ndarray) -> tuple[float, bool]:
        robot, rng = self.robot, self.rng
        if rng.random() < DT / 4:  # one push every four seconds on average
            robot.push(*(0.8 * self.level * rng.uniform(-1, 1, 2)))
        self.age += 1
        if self.age % 250 == 0:
            self.new_command()
        # The reference foot heights that this step follows, before the robot advances it.
        aim = [self._foot_target(robot.phase), self._foot_target((robot.phase + 0.5) % 1.0)]
        before = np.array(robot.last)
        _, fell = robot.step(action.tolist())
        feet = robot.data.site_xpos[self.sites].copy()
        slide = np.linalg.norm((feet - self.feet)[:, :2], axis=1) / DT
        self.feet = feet
        return REWARD_SCALE * self._reward(np.array(aim), slide, before), fell

    def _foot_target(self, phase: float) -> float:
        if self.robot.standing or phase >= SWING:
            return 0.0
        return FOOT_LIFT * math.sin(math.pi * phase / SWING) ** 2

    def _reward(self, aim: np.ndarray, slide: np.ndarray, before: np.ndarray) -> float:
        robot = self.robot
        q, v = robot.data.qpos.tolist(), robot.data.qvel.tolist()
        gx, gy, _ = robot.up()
        dx, dy = (a - b for a, b in zip(robot.velocity(), robot.command[:2], strict=True))
        dw = v[5] - robot.command[2]
        height = self.feet[:, 2]
        leg = q[7 : 7 + N_LEG]
        # Speed: the straight part still has a gradient far away, the exponential rewards precision.
        r = 1.5 * math.exp(-(dx * dx + dy * dy) / 0.2) + 0.8 * math.exp(-dw * dw / 0.25)
        r -= 2 * abs(dx) + 1.4 * abs(dy) + 0.8 * abs(dw)
        # The survival bonus must be worth more than the penalties, or falling early pays off.
        r += 1.2
        # Feet: track the reference height, do not drag the swing foot or slide the other one.
        r += math.exp(-float(((height - aim) ** 2).sum()) / 0.008)
        r -= float(((aim > 0.03) & (height < 0.015)).sum())
        r -= 0.15 * float((slide**2 * (aim == 0.0)).sum())
        # Posture and smoothness.
        r -= 2 * (gx * gx + gy * gy) + 20 * (q[2] - 0.74) ** 2
        r -= 0.5 * v[2] ** 2 + 0.05 * (v[3] ** 2 + v[4] ** 2)
        r -= 0.8 * (leg[1] ** 2 + leg[2] ** 2 + leg[7] ** 2 + leg[8] ** 2)
        r -= 0.2 * (leg[5] ** 2 + leg[11] ** 2)
        r -= 0.01 * float(((np.array(robot.last) - before) ** 2).sum())
        return r - 1e-5 * float((robot.data.actuator_force[:N_LEG] ** 2).sum())


@dataclass
class Weights:
    """What a simulating process needs to know about the learner."""

    actor: MLP
    critic: MLP
    log_std: np.ndarray
    level: float


@dataclass
class Batch:
    state: np.ndarray
    action: np.ndarray
    advantage: np.ndarray
    value: np.ndarray
    lengths: list[int]  # of the episodes that ended


class VectorEnv:
    """Robots that share one simulated body with its own friction and torso mass."""

    def __init__(self, size: int, seed: int) -> None:
        self.rng = np.random.default_rng(seed)
        body = G1()
        body.model.pair_friction[:, :2] = self.rng.uniform(0.5, 1.2)
        body.model.body("torso_link").mass *= self.rng.uniform(0.9, 1.15)
        robots = [G1(body.model) for _ in range(size)]
        self.members = [TrainingEnv(robot, self.rng) for robot in robots]
        for m in self.members:
            m.age = int(self.rng.integers(EPISODE))  # episodes end at different times

    def collect(self, w: Weights) -> Batch:
        rng, envs = self.rng, self.members
        for m in envs:
            m.level = w.level
        shape = (HORIZON, len(envs))
        reward, value, nxt = np.zeros(shape), np.zeros(shape), np.zeros(shape)
        fell, over = np.zeros(shape, bool), np.zeros(shape, bool)
        states, actions, lengths = [], [], []
        state = np.array([m.state() for m in envs])
        for t in range(HORIZON):
            mean = w.actor.predict(state[:, :OBS_DIM])
            action = mean + np.exp(w.log_std) * rng.standard_normal(mean.shape)
            states.append(state)
            actions.append(action)
            value[t] = w.critic.predict(state)[:, 0]
            for i, m in enumerate(envs):
                reward[t, i], fell[t, i] = m.step(action[i])
            state = np.array([m.state() for m in envs])
            nxt[t] = w.critic.predict(state)[:, 0]
            for i, m in enumerate(envs):
                over[t, i] = fell[t, i] or m.age >= EPISODE
                if over[t, i]:
                    lengths.append(m.age)
                    m.reset()
                    state[i] = m.state()
        advantage = np.zeros(shape)
        running = np.zeros(len(envs))
        for t in reversed(range(HORIZON)):
            # A fall is worth nothing afterwards; an episode cut by the time limit goes on.
            delta = reward[t] + GAMMA * nxt[t] * ~fell[t] - value[t]
            running = delta + GAMMA * LAMBDA * running * ~over[t]
            advantage[t] = running
        return Batch(
            np.concatenate(states),
            np.concatenate(actions),
            advantage.reshape(-1, 1),
            (advantage + value).reshape(-1, 1),
            lengths,
        )


def serve(pipe: Connection, size: int, seed: int) -> None:
    """Loop of a simulating process: weights in, batch out, None ends it."""
    envs = VectorEnv(size, seed)
    while (weights := pipe.recv()) is not None:
        pipe.send(envs.collect(weights))


class Learner:
    def __init__(self, seed: int) -> None:
        rng = Rng(seed)
        self.rng = np.random.default_rng(seed)
        self.actor = MLP([OBS_DIM, HIDDEN, HIDDEN, N_LEG], rng, "tanh", out_scale=0.01)
        self.critic = MLP([STATE_DIM, HIDDEN, HIDDEN, 1], rng, "tanh")
        self.log_std = Tensor(np.full((1, N_LEG), -0.5), requires_grad=True)
        self.actor_opt = Adam([*self.actor.params, self.log_std], 1e-3, max_norm=1.0)
        self.critic_opt = Adam(self.critic.params, 1e-3, max_norm=1.0)

    def weights(self, level: float) -> Weights:
        return Weights(self.actor, self.critic, self.log_std.data.copy(), level)

    def _log_prob(self, state: np.ndarray, action: np.ndarray) -> Tensor:
        return gaussian_log_prob(action, self.actor(Tensor(state[:, :OBS_DIM])), self.log_std)

    def update(self, batches: Sequence[Batch], epochs: int = 3, parts: int = 4) -> float:
        """One PPO update; returns the KL divergence from the policy that collected the data."""
        state = np.concatenate([b.state for b in batches])
        action = np.concatenate([b.action for b in batches])
        # Every experience also counts in its mirrored form. The robot is symmetric, so this
        # doubles the data and keeps the gait from favouring one leg.
        state = np.concatenate([state, mirror_state(state)])
        action = np.concatenate([action, mirror_action(action)])
        advantage = np.tile(standardized(np.concatenate([b.advantage for b in batches])), (2, 1))
        value = np.tile(np.concatenate([b.value for b in batches]), (2, 1))
        # A mirrored sample exists because the policy chose the original action, so the
        # probability of the original belongs in the denominator of its ratio.
        half = len(state) // 2
        old = np.tile(self._log_prob(state[:half], action[:half]).data, (2, 1))
        kl = 0.0
        for _ in range(epochs):
            kls = []
            for idx in np.array_split(self.rng.permutation(len(state)), parts):
                log_p = self._log_prob(state[idx], action[idx])
                gain = clipped_objective(log_p, old[idx], advantage[idx], CLIP).mean()
                self.actor_opt.step(gain.add(self.log_std.sum().mul(0.003)).neg())
                miss = self.critic(Tensor(state[idx])).sub(Tensor(value[idx]))
                self.critic_opt.step(miss.square().mean())
                # Mirrored rows would add the asymmetry of the network to the KL divergence.
                change = (log_p.data - old[idx])[idx < half]
                kls.append(float((np.exp(change) - 1 - change).mean()))
            kl = float(np.mean(kls))
            # Step size that keeps the policy change per update about constant.
            if kl > 2 * TARGET_KL:
                self.actor_opt.lr = max(1e-5, self.actor_opt.lr / 1.5)
            elif kl < TARGET_KL / 2:
                self.actor_opt.lr = min(2e-3, self.actor_opt.lr * 1.5)
        return kl

    def packed(self) -> str:
        flat = np.concatenate([p.data.reshape(-1) for p in self.actor.params])
        return base64.b64encode(flat.astype("<f4").tobytes()).decode()


def train(
    steps: int, workers: int, robots: int, seed: int, out: Path, save_at: Sequence[int] = ()
) -> list[dict[str, float]]:
    """Train and write the snapshots taken at `save_at` and at the end."""
    learner = Learner(seed)
    pipes, processes = [], []
    context = mp.get_context("spawn")
    for k in range(workers):
        ours, theirs = context.Pipe()
        process = context.Process(target=serve, args=(theirs, robots, 1000 * seed + k), daemon=True)
        process.start()
        pipes.append(ours)
        processes.append(process)
    log: list[dict[str, float]] = []
    snapshots: list[dict[str, object]] = []
    waiting = sorted(s for s in save_at if s < steps)
    done, start, recent = 0, time.time(), [0]
    while done < steps:
        # Full difficulty after a third of the training.
        weights = learner.weights(min(1.0, 3 * done / steps))
        for pipe in pipes:
            pipe.send(weights)
        batches: list[Batch] = [pipe.recv() for pipe in pipes]
        kl = learner.update(batches)
        done += workers * robots * HORIZON
        recent = [*recent, *(n for b in batches for n in b.lengths)][-200:]
        log.append({
            "steps": done, "value": float(np.mean([b.value.mean() for b in batches])),
            "length": float(np.mean(recent)), "kl": kl, "lr": learner.actor_opt.lr,
            "std": float(np.exp(learner.log_std.data).mean()), "seconds": time.time() - start,
        })
        if len(log) % 50 == 0:
            print(json.dumps({k: round(v, 5) for k, v in log[-1].items()}), flush=True)
        if done >= steps or (waiting and done >= waiting[0]):
            waiting = waiting[1:]
            snapshots.append({"steps": done, "weights": learner.packed()})
            document = {"sizes": [OBS_DIM, HIDDEN, HIDDEN, N_LEG], "snapshots": snapshots}
            out.write_text(json.dumps(document, indent=1) + "\n")
    for pipe, process in zip(pipes, processes, strict=True):
        pipe.send(None)
        process.join()
    return log


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--steps", type=int, default=30_000_000)
    ap.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 3))
    ap.add_argument("--robots", type=int, default=96, help="simulated robots per process")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", type=Path, default=POLICY)
    ap.add_argument("--save-at", type=int, nargs="*", default=[1_000_000, 3_000_000, 8_000_000])
    a = ap.parse_args(argv)
    train(a.steps, a.workers, a.robots, a.seed, a.out, a.save_at)


if __name__ == "__main__":
    main()
