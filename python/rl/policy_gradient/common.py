"""Stochastic policies and on-policy rollouts shared by the policy gradient methods."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np

from rl.core.returns import gae
from rl.core.rng import Rng
from rl.envs.control import ControlEnv, Step
from rl.nn.distributions import categorical_entropy, gaussian_entropy, gaussian_log_prob
from rl.nn.layers import MLP
from rl.nn.optim import Adam
from rl.nn.tensor import Tensor


@dataclass(frozen=True)
class Categorical:
    """Discrete actions; the network outputs one logit per action."""

    logits: Tensor

    def sample(self, rng: Rng) -> list[list[float]]:
        return [[float(rng.categorical(p))] for p in self.logits.softmax().data.tolist()]

    def log_prob(self, act: np.ndarray) -> Tensor:
        return self.logits.log_softmax().gather([int(a) for a in act[:, 0]])

    def entropy(self) -> Tensor:
        return categorical_entropy(self.logits)

    def rows(self, index: list[int]) -> Categorical:
        return Categorical(self.logits.rows(index))

    def kl_from(self, old: Distribution) -> Tensor:
        """KL(old || self), one row per state. `old` is a constant."""
        if not isinstance(old, Categorical):
            raise TypeError("both distributions must belong to the same family")
        log_old = old.logits.detach().log_softmax()
        return log_old.exp().mul(log_old.sub(self.logits.log_softmax())).sum(axis=1)


@dataclass(frozen=True)
class Gaussian:
    """Continuous actions with a state-independent diagonal standard deviation."""

    mean: Tensor
    log_std: Tensor

    def sample(self, rng: Rng) -> list[list[float]]:
        std = np.exp(self.log_std.data[0]).tolist()
        return [
            [rng.gaussian(m, s) for m, s in zip(row, std, strict=True)]
            for row in self.mean.data.tolist()
        ]

    def log_prob(self, act: np.ndarray) -> Tensor:
        return gaussian_log_prob(act, self.mean, self.log_std)

    def entropy(self) -> Tensor:
        return gaussian_entropy(self.log_std)

    def rows(self, index: list[int]) -> Gaussian:
        return Gaussian(self.mean.rows(index), self.log_std)

    def kl_from(self, old: Distribution) -> Tensor:
        if not isinstance(old, Gaussian):
            raise TypeError("both distributions must belong to the same family")
        mean, log_std = old.mean.detach(), old.log_std.detach()
        spread = log_std.exp().square().add(mean.sub(self.mean).square())
        scaled = spread.div(self.log_std.exp().square()).mul(0.5)
        return self.log_std.sub(log_std).add(scaled).sub(0.5).sum(axis=1)


Distribution = Categorical | Gaussian
# observation, action, scaled reward, outcome, whether the next row does not continue this one
Row = tuple[list[float], list[float], float, Step, bool]


class Policy:
    """tanh network whose output parameterizes a distribution over actions."""

    def __init__(self, env: ControlEnv, hidden: int, rng: Rng, log_std: float = -0.5) -> None:
        self.discrete = env.n_actions > 0
        n_out = env.n_actions if self.discrete else env.act_dim
        # A small last layer makes the first policy nearly independent of the state.
        self.net = MLP([env.obs_dim, hidden, hidden, n_out], rng, "tanh", out_scale=0.01)
        self.log_std = Tensor(np.full((1, n_out), log_std), requires_grad=True)

    @property
    def params(self) -> list[Tensor]:
        return self.net.params if self.discrete else [*self.net.params, self.log_std]

    def _wrap(self, out: Tensor) -> Distribution:
        return Categorical(out) if self.discrete else Gaussian(out, self.log_std)

    def dist(self, obs: np.ndarray) -> Distribution:
        return self._wrap(self.net(Tensor(obs)))

    def frozen(self, obs: np.ndarray | Sequence[Sequence[float]]) -> Distribution:
        """The same distribution as a constant that later updates do not change."""
        out = Tensor(self.net.predict(obs))
        return Categorical(out) if self.discrete else Gaussian(out, self.log_std.detach())


def make_critic(env: ControlEnv, hidden: int, rng: Rng) -> MLP:
    return MLP([env.obs_dim, hidden, hidden, 1], rng, "tanh")


@dataclass(frozen=True)
class Rollout:
    """Transitions stored one environment after the other, so each block is in time order."""

    obs: np.ndarray  # (B, obs_dim)
    act: np.ndarray  # (B, act_dim)
    rew: list[float]
    next_obs: np.ndarray  # (B, obs_dim)
    terminated: list[bool]
    truncated: list[bool]  # stopped by the time limit
    cut: list[bool]  # the next row does not continue this one

    def advantages(self, critic: MLP, gamma: float, lam: float) -> tuple[np.ndarray, np.ndarray]:
        """GAE and the regression targets A + V for the critic, both (B, 1)."""
        values = critic.predict(self.obs)
        next_values = critic.predict(self.next_obs)[:, 0].tolist()
        adv = np.array(
            gae(self.rew, values[:, 0].tolist(), next_values, self.terminated, self.cut, gamma, lam)
        )[:, None]
        return adv, adv + values


class Collector:
    """Steps several copies of an environment with one policy.

    Episodes continue across rollouts, so a rollout may start and end in mid-episode.
    Stored rewards are multiplied by `reward_scale`, which keeps the critic's targets near
    1: a tanh network that must output 100 saturates. `returns` stays in the task's units.
    """

    def __init__(self, envs: Sequence[ControlEnv], rng: Rng, reward_scale: float = 1.0) -> None:
        self.envs = envs
        self.reward_scale = reward_scale
        self.rng = rng
        self._obs = [e.reset(rng) for e in envs]
        self._ret = [0.0] * len(envs)
        self._poses = [e.pose() for e in envs]
        self.returns: list[float] = []  # undiscounted returns of the latest finished episodes
        self.poses: list[float] = []  # poses of the latest finished episode

    def rollout(self, policy: Policy, steps: int) -> Rollout:
        n = len(self.envs)
        rows: list[list[Row]] = [[] for _ in range(n)]
        finished: list[float] = []
        for k in range(steps):
            actions = policy.frozen(self._obs).sample(self.rng)
            for i, env in enumerate(self.envs):
                out = env.step(actions[i])
                cut = out.over or k == steps - 1
                rew = out.reward * self.reward_scale
                rows[i].append((self._obs[i], actions[i], rew, out, cut))
                self._obs[i] = out.obs
                self._ret[i] += out.reward
                self._poses[i] += env.pose()
                if out.over:
                    finished.append(self._ret[i])
                    self.poses = self._poses[i]
                    self._obs[i] = env.reset(self.rng)
                    self._ret[i] = 0.0
                    self._poses[i] = env.pose()
        if finished:
            self.returns = finished
        obs, act, rewards, outs, cuts = zip(*(row for block in rows for row in block), strict=True)
        return Rollout(
            np.array(obs), np.array(act), list(rewards), np.array([o.obs for o in outs]),
            [o.terminated for o in outs], [o.truncated for o in outs], list(cuts),
        )


def mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs)


def normalized(x: np.ndarray) -> np.ndarray:
    """Zero mean and unit variance; the constant guards a batch of equal values."""
    out: np.ndarray = (x - x.mean()) / (x.std() + 1e-8)
    return out


def minibatches(n: int, size: int, rng: Rng) -> Iterator[list[int]]:
    """One pass over range(n) in random order."""
    order = rng.permutation(n)
    for start in range(0, n, size):
        yield order[start : start + size]


def value_loss(critic: MLP, obs: np.ndarray, target: np.ndarray) -> Tensor:
    return critic(Tensor(obs)).sub(Tensor(target)).square().mean().mul(0.5)


def fit_critic(
    critic: MLP, opt: Adam, obs: np.ndarray, target: np.ndarray, epochs: int, size: int, rng: Rng
) -> None:
    for _ in range(epochs):
        for idx in minibatches(len(obs), size, rng):
            opt.step(value_loss(critic, obs[idx], target[idx]))
