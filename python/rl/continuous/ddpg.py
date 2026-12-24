"""Deep Deterministic Policy Gradient (Lillicrap et al., 2016) on pendulum swing-up."""

from __future__ import annotations

import math
from collections.abc import Iterator

import numpy as np

from rl.continuous.common import (
    clip_action,
    critic_input,
    evaluate_pendulum,
    frozen,
    pendulum_map,
    random_action,
)
from rl.core.frame import Frame, RunContext
from rl.core.replay import ReplayBuffer
from rl.core.rng import Rng
from rl.envs.control import Pendulum
from rl.nn.layers import MLP, copy_params, soft_update
from rl.nn.optim import Adam
from rl.nn.tensor import Tensor, concat


class Noise:
    """Exploration noise with standard deviation `sigma` at every step.

    "ou" is the Ornstein-Uhlenbeck process of the paper. Its step is scaled so that its
    long-run spread equals that of "gaussian"; the two then differ only in correlation.
    """

    PULL = 0.15  # fraction of the noise forgotten per step, theta in the paper

    def __init__(self, kind: str, sigma: float, dim: int) -> None:
        self.keep = 1.0 - self.PULL if kind == "ou" else 0.0
        self.scale = sigma * math.sqrt(1.0 - self.keep * self.keep)
        self.x = [0.0] * dim

    def reset(self) -> None:
        self.x = [0.0] * len(self.x)

    def sample(self, rng: Rng) -> list[float]:
        self.x = [self.keep * x + self.scale * rng.gaussian() for x in self.x]
        return self.x


def run(ctx: RunContext) -> Iterator[Frame]:
    p, rng = ctx.params, ctx.rng()
    env = Pendulum()
    hidden, gamma, tau = p.i("hidden"), p.f("gamma"), p.f("tau")
    actor_sizes = [env.obs_dim, hidden, hidden, env.act_dim]
    critic_sizes = [env.obs_dim + env.act_dim, hidden, hidden, 1]
    actor, actor_target = MLP(actor_sizes, rng, out_scale=0.01), MLP(actor_sizes, rng)
    critic, critic_target = MLP(critic_sizes, rng), MLP(critic_sizes, rng)
    copy_params(actor_target.params, actor.params)
    copy_params(critic_target.params, critic.params)
    actor_opt = Adam(actor.params, p.f("actor_lr"))
    critic_opt = Adam(critic.params, p.f("critic_lr"))
    buffer = ReplayBuffer(p.i("buffer"), env.obs_dim, env.act_dim)
    noise = Noise(p.s("noise_kind"), p.f("noise"), env.act_dim)

    def policy(obs: np.ndarray) -> np.ndarray:
        out: np.ndarray = np.tanh(actor.predict(obs))
        return out

    def frame(t: int, loss: float) -> Frame:
        ev = evaluate_pendulum(policy, critic, gamma)
        return Frame(
            t=t,
            metrics={
                "return": ev.ret, "predicted": ev.predicted, "observed": ev.observed, "loss": loss,
            },
            arrays={"poses": ev.poses, "policy": pendulum_map(policy)},
        )

    yield frame(0, 0.0)
    obs, loss = env.reset(rng), 0.0
    for step in range(1, p.i("steps") + 1):
        if step <= p.i("warmup"):
            action = random_action(env.act_dim, rng)
        else:
            mean = policy(np.array([obs]))[0]
            shift = noise.sample(rng)
            action = clip_action([float(m) + n for m, n in zip(mean, shift, strict=True)])
        out = env.step(action)
        buffer.add(obs, action, out.reward, out.obs, out.terminated)
        obs = out.obs
        if out.over:
            obs = env.reset(rng)
            noise.reset()

        if step > p.i("warmup") and step % p.i("train_every") == 0:
            batch = buffer.sample(p.i("batch"), rng)
            next_act = np.tanh(actor_target.predict(batch.next_obs))
            next_q = critic_target.predict(critic_input(batch.next_obs, next_act))
            y = batch.rew + gamma * (1.0 - batch.done) * next_q
            q = critic(Tensor(critic_input(batch.obs, batch.act)))
            critic_loss = q.sub(Tensor(y)).square().mean()
            critic_opt.step(critic_loss)
            loss = critic_loss.item()

            # Ascend Q(s, mu(s)): the chain rule carries dQ/da into the actor.
            s = Tensor(batch.obs)
            actor_opt.step(frozen(critic, concat([s, actor(s).tanh()])).mean().neg())

            soft_update(actor_target.params, actor.params, tau)
            soft_update(critic_target.params, critic.params, tau)

        if step % p.i("eval_every") == 0:
            yield frame(step, loss)
