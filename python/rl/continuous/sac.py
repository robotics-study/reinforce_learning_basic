"""Soft Actor-Critic with automatic temperature (Haarnoja et al., 2018a, 2018b)."""

from __future__ import annotations

import math
from collections.abc import Iterator

import numpy as np

from rl.continuous.common import (
    EVAL_SEED,
    EVAL_STARTS,
    critic_input,
    frozen,
    pendulum_map,
    random_action,
    rollout,
)
from rl.core.frame import Frame, RunContext
from rl.core.replay import ReplayBuffer
from rl.core.rng import Rng
from rl.envs.control import ControlEnv, Pendulum, PointNav
from rl.nn.distributions import squashed_log_prob
from rl.nn.layers import MLP, copy_params, soft_update
from rl.nn.optim import Adam
from rl.nn.tensor import Tensor, concat

# A standard deviation outside [e^-5, e^2] is either a spike or, after tanh, two spikes.
LOG_STD_MIN, LOG_STD_MAX = -5.0, 2.0


def make_env(name: str) -> ControlEnv:
    return PointNav() if name == "pointnav" else Pendulum()


def training_start(env: ControlEnv, rng: Rng) -> list[float]:
    """The robot trains from anywhere on the floor and is evaluated from the lower left.

    From the lower left alone it hardly ever meets the goal by chance, and it learns to
    wait in front of the gap between the obstacles.
    """
    if not isinstance(env, PointNav):
        return env.reset(rng)
    while True:
        x, y = rng.uniform(0.5, env.SIZE - 0.5), rng.uniform(0.5, env.SIZE - 0.5)
        if all(math.hypot(ox - x, oy - y) > rad + env.RADIUS for ox, oy, rad in env.OBSTACLES):
            return env.reset_to(x, y)


def split_output(out: Tensor) -> tuple[Tensor, Tensor]:
    """The network emits a mean and a log standard deviation per action dimension."""
    dim = out.shape[1] // 2
    return out.cols(0, dim), out.cols(dim, 2 * dim).clip(LOG_STD_MIN, LOG_STD_MAX)


def sample_action(actor: MLP, obs: np.ndarray, rng: Rng) -> tuple[Tensor, Tensor]:
    """Reparameterized draw a = tanh(mean + std * eps) and its log-density."""
    mean, log_std = split_output(actor(Tensor(obs)))
    rows, dim = mean.shape
    eps = Tensor([[rng.gaussian() for _ in range(dim)] for _ in range(rows)])
    raw = mean.add(log_std.exp().mul(eps))
    return raw.tanh(), squashed_log_prob(raw, mean, log_std)


def run(ctx: RunContext) -> Iterator[Frame]:
    p, rng = ctx.params, ctx.rng()
    env = make_env(p.s("env"))
    hidden, gamma, tau, batch_size = p.i("hidden"), p.f("gamma"), p.f("tau"), p.i("batch")
    actor = MLP([env.obs_dim, hidden, hidden, 2 * env.act_dim], rng, out_scale=0.01)
    critic_sizes = [env.obs_dim + env.act_dim, hidden, hidden, 1]
    critics = [MLP(critic_sizes, rng) for _ in range(2)]
    critic_targets = [MLP(critic_sizes, rng) for _ in range(2)]
    for target, critic in zip(critic_targets, critics, strict=True):
        copy_params(target.params, critic.params)
    actor_opt = Adam(actor.params, p.f("lr"))
    critic_opts = [Adam(critic.params, p.f("lr")) for critic in critics]
    # Optimizing log(alpha) keeps the temperature positive.
    log_alpha = Tensor([[math.log(p.f("alpha"))]], requires_grad=True)
    alpha_opt = Adam([log_alpha], p.f("lr"))
    target_entropy = p.f("target_entropy") * env.act_dim
    buffer = ReplayBuffer(p.i("buffer"), env.obs_dim, env.act_dim)

    def mean_policy(obs: np.ndarray) -> np.ndarray:
        out: np.ndarray = np.tanh(actor.predict(obs)[:, : env.act_dim])
        return out

    def frame(t: int, entropy: float) -> Frame:
        eval_rng = Rng(EVAL_SEED)
        envs = [make_env(p.s("env")) for _ in range(EVAL_STARTS)]
        runs = rollout(envs, [e.reset(eval_rng) for e in envs], mean_policy)
        arrays = {"poses": runs[0].poses}
        if isinstance(env, Pendulum):
            arrays["policy"] = pendulum_map(mean_policy)
        else:
            # Sampled actions from one start show how much randomness the policy kept.
            sample_envs = [PointNav() for _ in range(6)]
            sample_runs = rollout(
                sample_envs, [e.reset_to(1.0, 1.0) for e in sample_envs],
                lambda o: sample_action(actor, o, eval_rng)[0].data,
            )
            for k, r in enumerate(sample_runs):
                arrays[f"sample{k}"] = r.poses
            for k, r in enumerate(runs):
                arrays[f"mean{k}"] = r.poses
        return Frame(
            t=t,
            metrics={
                "return": sum(sum(r.rew) for r in runs) / EVAL_STARTS,
                "alpha": math.exp(log_alpha.item()), "entropy": entropy,
            },
            arrays=arrays,
        )

    # A uniform action on [-1, 1] has entropy log 2 per dimension.
    entropy = env.act_dim * math.log(2.0)
    yield frame(0, entropy)
    obs = training_start(env, rng)
    for step in range(1, p.i("steps") + 1):
        if step <= p.i("warmup"):
            action = random_action(env.act_dim, rng)
        else:
            action = [float(a) for a in sample_action(actor, np.array([obs]), rng)[0].data[0]]
        out = env.step(action)
        buffer.add(obs, action, out.reward, out.obs, out.terminated)
        obs = training_start(env, rng) if out.over else out.obs

        if step > p.i("warmup"):
            batch = buffer.sample(batch_size, rng)
            alpha = math.exp(log_alpha.item())
            # Soft Bellman target: the entropy of the next action counts as reward.
            next_act, next_logp = sample_action(actor, batch.next_obs, rng)
            x_next = critic_input(batch.next_obs, next_act.data)
            next_q = np.min([target.predict(x_next) for target in critic_targets], axis=0)
            soft_v = next_q - alpha * next_logp.data
            y = Tensor(batch.rew + gamma * (1.0 - batch.done) * soft_v)
            x = Tensor(critic_input(batch.obs, batch.act))
            for critic, opt in zip(critics, critic_opts, strict=True):
                opt.step(critic(x).sub(y).square().mean())

            # Soft policy improvement: the gradient reaches the actor through the sample.
            act, logp = sample_action(actor, batch.obs, rng)
            sa = concat([Tensor(batch.obs), act])
            q_min = frozen(critics[0], sa).minimum(frozen(critics[1], sa))
            actor_opt.step(logp.mul(alpha).sub(q_min).mean())
            entropy = -float(logp.data.mean())

            if p.b("auto_alpha"):
                gap = entropy - target_entropy  # positive: more random than required
                alpha_opt.step(log_alpha.exp().mul(gap))

            for target, critic in zip(critic_targets, critics, strict=True):
                soft_update(target.params, critic.params, tau)

        if step % p.i("eval_every") == 0:
            yield frame(step, entropy)
