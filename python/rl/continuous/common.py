"""Pieces shared by DDPG, TD3 and SAC: evaluation rollouts, frozen networks, policy maps."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np

from rl.core.returns import discounted_returns
from rl.core.rng import Rng
from rl.envs.control import ControlEnv, Pendulum
from rl.nn.layers import MLP
from rl.nn.tensor import Tensor

Policy = Callable[[np.ndarray], np.ndarray]  # observations (B, obs_dim) -> actions (B, act_dim)

# Every evaluation starts from the same states, so two points of a learning curve, or two
# runs, differ only in the policy. A separate generator leaves the training stream alone.
EVAL_SEED = 7
EVAL_STARTS = 4
RETURN_STEPS = 200  # length of a training episode
# The critic predicts an infinite discounted sum. Rolling out 200 steps past the last
# compared state leaves out a tail weighted by gamma^200, about 0.02 for gamma = 0.98.
BIAS_STEPS = 100
BIAS_HORIZON = 300

MAP_ANGLES = 33
MAP_SPEEDS = 17


@dataclass
class Trajectory:
    obs: list[list[float]] = field(default_factory=list)
    act: list[list[float]] = field(default_factory=list)
    rew: list[float] = field(default_factory=list)
    poses: list[float] = field(default_factory=list)
    terminated: bool = False


@dataclass(frozen=True)
class Evaluation:
    ret: float  # mean undiscounted return of one episode
    predicted: float  # mean critic value over the compared states
    observed: float  # mean discounted return that followed those states
    poses: list[float]  # first rollout, for the scene


def rollout(
    envs: Sequence[ControlEnv], start: Sequence[list[float]], policy: Policy
) -> list[Trajectory]:
    """Run one episode per environment, evaluating the policy on all of them at once."""
    obs = [list(o) for o in start]
    out = [Trajectory(poses=env.pose()) for env in envs]
    alive = list(range(len(envs)))
    while alive:
        actions = policy(np.array([obs[i] for i in alive]))
        still = []
        for i, row in zip(alive, actions, strict=True):
            act = [float(a) for a in row]
            step = envs[i].step(act)
            out[i].obs.append(obs[i])
            out[i].act.append(act)
            out[i].rew.append(step.reward)
            out[i].poses += envs[i].pose()
            out[i].terminated = step.terminated
            obs[i] = step.obs
            if not step.over:
                still.append(i)
        alive = still
    return out


def evaluate_pendulum(policy: Policy, critic: MLP, gamma: float) -> Evaluation:
    """Noise-free return, and the critic's prediction next to the return that was observed."""
    rng = Rng(EVAL_SEED)
    envs = [Pendulum(BIAS_HORIZON) for _ in range(EVAL_STARTS)]
    runs = rollout(envs, [env.reset(rng) for env in envs], policy)
    inputs = [o + a for r in runs for o, a in zip(r.obs[:BIAS_STEPS], r.act, strict=False)]
    observed = [g for r in runs for g in discounted_returns(r.rew, gamma)[:BIAS_STEPS]]
    return Evaluation(
        ret=sum(sum(r.rew[:RETURN_STEPS]) for r in runs) / EVAL_STARTS,
        predicted=float(critic.predict(inputs).mean()),
        observed=sum(observed) / len(observed),
        poses=runs[0].poses[: 2 * (RETURN_STEPS + 1)],
    )


def pendulum_map(policy: Policy) -> list[float]:
    """Action on a grid of angles (columns) and angular velocities (rows, -8 to 8 rad/s)."""
    grid = []
    for r in range(MAP_SPEEDS):
        for c in range(MAP_ANGLES):
            th = -math.pi + 2 * math.pi * c / (MAP_ANGLES - 1)
            grid.append([math.cos(th), math.sin(th), -1 + 2 * r / (MAP_SPEEDS - 1)])
    return [float(a) for a in policy(np.array(grid))[:, 0]]


def frozen(net: MLP, x: Tensor) -> Tensor:
    """Forward pass with constant weights: the gradient reaches `x` but not the network.

    The actor update differentiates the critic with respect to the action only.
    """
    last = len(net.weights) - 1
    for k, (w, b) in enumerate(zip(net.weights, net.biases, strict=True)):
        x = x.matmul(w.detach()).add(b.detach())
        if k < last:
            x = x.relu()
    return x


def critic_input(obs: np.ndarray, act: np.ndarray) -> np.ndarray:
    return np.concatenate([obs, act], axis=1)


def random_action(dim: int, rng: Rng) -> list[float]:
    return [rng.uniform(-1.0, 1.0) for _ in range(dim)]


def clip_action(action: Sequence[float]) -> list[float]:
    return [min(1.0, max(-1.0, a)) for a in action]
