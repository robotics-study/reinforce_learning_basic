"""Twin Delayed DDPG (Fujimoto et al., 2018) on pendulum swing-up.

With twin_critics off, policy_delay 1 and target_noise 0 this is DDPG.
"""

from __future__ import annotations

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
from rl.envs.control import Pendulum
from rl.nn.layers import MLP, copy_params, soft_update
from rl.nn.optim import Adam
from rl.nn.tensor import Tensor, concat


def run(ctx: RunContext) -> Iterator[Frame]:
    p, rng = ctx.params, ctx.rng()
    env = Pendulum()
    hidden, gamma, tau = p.i("hidden"), p.f("gamma"), p.f("tau")
    batch_size, clip = p.i("batch"), p.f("noise_clip")
    actor_sizes = [env.obs_dim, hidden, hidden, env.act_dim]
    critic_sizes = [env.obs_dim + env.act_dim, hidden, hidden, 1]
    actor, actor_target = MLP(actor_sizes, rng, out_scale=0.01), MLP(actor_sizes, rng)
    n_critics = 2 if p.b("twin_critics") else 1
    critics = [MLP(critic_sizes, rng) for _ in range(n_critics)]
    critic_targets = [MLP(critic_sizes, rng) for _ in range(n_critics)]
    copy_params(actor_target.params, actor.params)
    for target, critic in zip(critic_targets, critics, strict=True):
        copy_params(target.params, critic.params)
    actor_opt = Adam(actor.params, p.f("lr"))
    critic_opts = [Adam(critic.params, p.f("lr")) for critic in critics]
    buffer = ReplayBuffer(p.i("buffer"), env.obs_dim, env.act_dim)

    def policy(obs: np.ndarray) -> np.ndarray:
        out: np.ndarray = np.tanh(actor.predict(obs))
        return out

    def frame(t: int, loss: float) -> Frame:
        ev = evaluate_pendulum(policy, critics[0], gamma)
        return Frame(
            t=t,
            metrics={
                "return": ev.ret, "predicted": ev.predicted, "observed": ev.observed,
                "bias": ev.predicted - ev.observed, "loss": loss,
            },
            arrays={"poses": ev.poses, "policy": pendulum_map(policy)},
        )

    yield frame(0, 0.0)
    obs, loss, updates = env.reset(rng), 0.0, 0
    for step in range(1, p.i("steps") + 1):
        if step <= p.i("warmup"):
            action = random_action(env.act_dim, rng)
        else:
            mean = policy(np.array([obs]))[0]
            action = clip_action([float(m) + p.f("noise") * rng.gaussian() for m in mean])
        out = env.step(action)
        buffer.add(obs, action, out.reward, out.obs, out.terminated)
        obs = env.reset(rng) if out.over else out.obs

        if step > p.i("warmup"):
            batch = buffer.sample(batch_size, rng)
            # Target policy smoothing: average the critic over actions near the target action.
            eps = np.array(
                [[p.f("target_noise") * rng.gaussian() for _ in range(env.act_dim)]
                 for _ in range(batch_size)]
            )
            smoothed = np.tanh(actor_target.predict(batch.next_obs)) + np.clip(eps, -clip, clip)
            x_next = critic_input(batch.next_obs, np.clip(smoothed, -1.0, 1.0))
            # Clipped double Q: both critics regress toward the smaller of two estimates.
            next_q = np.min([target.predict(x_next) for target in critic_targets], axis=0)
            y = Tensor(batch.rew + gamma * (1.0 - batch.done) * next_q)
            x = Tensor(critic_input(batch.obs, batch.act))
            for critic, opt in zip(critics, critic_opts, strict=True):
                critic_loss = critic(x).sub(y).square().mean()
                opt.step(critic_loss)
                loss = critic_loss.item()
            updates += 1

            # Delayed updates: the actor and all targets move once per `policy_delay` updates.
            if updates % p.i("policy_delay") == 0:
                s = Tensor(batch.obs)
                actor_opt.step(frozen(critics[0], concat([s, actor(s).tanh()])).mean().neg())
                soft_update(actor_target.params, actor.params, tau)
                for target, critic in zip(critic_targets, critics, strict=True):
                    soft_update(target.params, critic.params, tau)

        if step % p.i("eval_every") == 0:
            yield frame(step, loss)
