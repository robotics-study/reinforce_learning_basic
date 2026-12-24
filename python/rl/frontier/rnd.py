"""Exploration bonuses on a sparse-reward maze: Random Network Distillation (Burda et al.,
2018), visit counts, and forward prediction error.

The policy and the two value functions are tables, so whether a run succeeds depends on
exploration and not on function approximation. PPO trains them. Only the bonus uses networks.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence

import numpy as np

from rl.core.frame import Frame, RunContext
from rl.core.returns import gae
from rl.core.rng import Rng
from rl.envs.rooms import CHANNELS, Rooms
from rl.frontier.common import log_softmax
from rl.nn.distributions import categorical_entropy
from rl.nn.layers import MLP
from rl.nn.objectives import clipped_objective, standardized
from rl.nn.optim import Adam
from rl.nn.tensor import Tensor


class Bonus:
    """Intrinsic reward for a transition, high when the observation it leads to is novel."""

    def __init__(self, kind: str, env: Rooms, hidden: int, features: int, lr: float,
                 rng: Rng) -> None:
        self.kind = kind
        self.counts = [0.0] * env.n_states
        n_in, n_out = env.obs_dim, features
        if kind == "forward":
            n_in, n_out = env.obs_dim + env.n_actions, env.obs_dim
        self.target = MLP([env.obs_dim, hidden, features], rng)
        # One more layer than the target, so the target is inside the predictor's reach.
        self.predictor = MLP([n_in, hidden, hidden, n_out], rng)
        self.opt = Adam(self.predictor.params, lr)

    def _task(self, x: np.ndarray, nxt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Input and regression target of the predictor."""
        if self.kind == "forward":
            return x, nxt
        return nxt, self.target.predict(nxt)

    def rewards(self, x: np.ndarray, nxt: np.ndarray, states: Sequence[int]) -> list[float]:
        if self.kind == "none":
            return [0.0] * len(states)
        if self.kind == "count":
            return [1.0 / math.sqrt(self.counts[s] + 1.0) for s in states]
        inp, want = self._task(x, nxt)
        err = self.predictor.predict(inp) - want
        return [float(e) for e in (err * err).mean(axis=1)]

    def learn(self, x: np.ndarray, nxt: np.ndarray) -> None:
        if self.kind in ("forward", "rnd"):
            inp, want = self._task(x, nxt)
            self.opt.step(self.predictor(Tensor(inp)).sub(Tensor(want)).square().mean())


class ReturnScale:
    """Running standard deviation of the discounted intrinsic return."""

    def __init__(self, gamma: float) -> None:
        self.gamma = gamma
        self.ret, self.n, self.mean, self.m2 = 0.0, 0, 0.0, 0.0

    def update(self, rewards: Sequence[float]) -> float:
        for r in rewards:
            self.ret = self.gamma * self.ret + r
            self.n += 1
            delta = self.ret - self.mean
            self.mean += delta / self.n
            self.m2 += delta * (self.ret - self.mean)
        return math.sqrt(self.m2 / self.n) + 1e-8


def bonus_map(bonus: Bonus, env: Rooms, free: Sequence[int]) -> list[float]:
    """Mean bonus of the four moves out of each cell right now, averaged over the channels."""
    rows, nexts, ends, cells, shares = [], [], [], [], []
    for s in free:
        for a in range(env.n_actions):
            end = env.world.outcomes(s, a)[0].state
            n_channels = CHANNELS if env.watching(s) or env.watching(end) else 1
            for c in range(n_channels):
                move = [1.0 if k == a else 0.0 for k in range(env.n_actions)]
                rows.append(env.observe(s, c if env.watching(s) else -1) + move)
                nexts.append(env.observe(end, c if env.watching(end) else -1))
                ends.append(end)
                cells.append(s)
                shares.append(1.0 / (env.n_actions * n_channels))
    paid = bonus.rewards(np.array(rows), np.array(nexts), ends)
    out = [0.0] * env.n_states
    for s, value, share in zip(cells, paid, shares, strict=True):
        out[s] += value * share
    return out


def run(ctx: RunContext) -> Iterator[Frame]:
    p, rng = ctx.params, ctx.rng()
    env = Rooms(p.i("max_steps"), p.b("noisy_tv"))
    logits = Tensor(np.zeros((env.n_states, env.n_actions)), requires_grad=True)
    v_ext = Tensor(np.zeros((env.n_states, 1)), requires_grad=True)
    v_int = Tensor(np.zeros((env.n_states, 1)), requires_grad=True)
    opt = Adam([logits, v_ext, v_int], p.f("lr"), 0.0)
    bonus = Bonus(p.s("bonus"), env, p.i("hidden"), p.i("features"), p.f("predictor_lr"), rng)
    scale = ReturnScale(p.f("gamma_int"))
    lam, horizon, episodic = p.f("lam"), p.i("horizon"), p.b("episodic")
    free = [s for s in range(env.n_states) if not env.world.is_wall(s)]

    obs = env.reset(rng)
    path = [float(env.state)]
    last_path = path
    for it in range(1, p.i("iters") + 1):
        probs = np.exp(log_softmax(logits.data))
        states: list[int] = []
        actions: list[int] = []
        arrived: list[int] = []  # where the action led, before any reset
        following: list[int] = []  # the state in which the agent acts next
        rows: list[list[float]] = []
        nexts: list[list[float]] = []
        reward: list[float] = []
        terminated: list[bool] = []
        over: list[bool] = []
        episodes = tv = 0
        for _ in range(horizon):
            s = env.state
            a = rng.categorical(probs[s].tolist())
            out = env.step(a, rng)
            states.append(s)
            actions.append(a)
            arrived.append(env.state)
            rows.append(obs + [1.0 if k == a else 0.0 for k in range(env.n_actions)])
            nexts.append(out.obs)
            reward.append(out.reward)
            terminated.append(out.terminated)
            over.append(out.over)
            tv += env.world.cells[env.state] == "T"
            obs = out.obs
            path.append(float(env.state))
            if out.over:
                episodes += 1
                obs = env.reset(rng)
                last_path, path = path, [float(env.state)]
            following.append(env.state)

        x, nxt = np.array(rows), np.array(nexts)
        raw = bonus.rewards(x, nxt, arrived)
        sigma = scale.update(raw)
        r_int = [r / sigma for r in raw]
        ve, vi = v_ext.data[:, 0].tolist(), v_int.data[:, 0].tolist()
        adv_e = gae(reward, [ve[s] for s in states], [ve[s] for s in arrived],
                    terminated, over, p.f("gamma_ext"), lam)
        # The non-episodic stream runs on through the reset: the next state is the start cell.
        no = [False] * horizon
        adv_i = gae(r_int, [vi[s] for s in states],
                    [vi[s] for s in (arrived if episodic else following)],
                    terminated if episodic else no, over if episodic else no,
                    p.f("gamma_int"), lam)

        old = log_softmax(logits.data)[states, actions][:, None]
        mixed = [p.f("ext_coef") * e + p.f("int_coef") * i
                 for e, i in zip(adv_e, adv_i, strict=True)]
        adv = standardized(mixed)[:, None]
        goal_e = Tensor([[a + ve[s]] for a, s in zip(adv_e, states, strict=True)])
        goal_i = Tensor([[a + vi[s]] for a, s in zip(adv_i, states, strict=True)])
        for _ in range(p.i("epochs")):
            z = logits.rows(states)
            gain = clipped_objective(z.log_softmax().gather(actions), old, adv, p.f("clip"))
            fit = v_ext.rows(states).sub(goal_e).square().add(
                v_int.rows(states).sub(goal_i).square())
            opt.step(fit.mean().mul(0.5).sub(gain.mean())
                     .sub(categorical_entropy(z).mean().mul(p.f("entropy"))))
            bonus.learn(x, nxt)
        for s in arrived:
            bonus.counts[s] += 1.0
        yield Frame(
            t=it * horizon,
            metrics={
                "success": sum(reward) / max(1, episodes),
                "coverage": sum(bonus.counts[s] > 0.0 for s in free) / len(free),
                "bonus": sum(raw) / horizon,
                "tv": tv / horizon,
            },
            arrays={
                "visits": list(bonus.counts),
                "bonus": bonus_map(bonus, env, free),
                "path": last_path,
            },
        )
