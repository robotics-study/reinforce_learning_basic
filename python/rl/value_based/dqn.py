"""Deep Q-Network (Mnih et al., 2013; Nature 2015) on cart-pole."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from rl.core.frame import Frame, RunContext
from rl.core.replay import ReplayBuffer
from rl.envs.control import CartPole
from rl.nn.layers import MLP, copy_params
from rl.nn.optim import Adam
from rl.nn.tensor import Tensor

# Brings position, velocity, angle, and angular velocity to a similar size. The angle that
# decides everything stays within 0.21 rad, while velocities reach 3.
OBS_SCALE = [1.0 / 2.4, 0.5, 1.0 / 0.21, 0.5]


def scaled(obs: list[float]) -> list[float]:
    return [x * k for x, k in zip(obs, OBS_SCALE, strict=True)]


def huber(error: Tensor) -> Tensor:
    """Mean Huber loss: e^2 / 2 near zero, |e| - 1/2 beyond 1 (DQN's error clipping)."""
    small = error.clip(-1.0, 1.0)
    # With small = clip(e), the product small * (e - small / 2) gives both branches at once.
    return small.mul(error.sub(small.mul(0.5))).mean()


def run(ctx: RunContext) -> Iterator[Frame]:
    p, rng = ctx.params, ctx.rng()
    env = CartPole()
    sizes = [env.obs_dim, p.i("hidden"), p.i("hidden"), env.n_actions]
    q_net, target = MLP(sizes, rng), MLP(sizes, rng)
    copy_params(target.params, q_net.params)
    opt = Adam(q_net.params, p.f("lr"), max_norm=10.0)
    buffer = ReplayBuffer(p.i("buffer"), env.obs_dim, 1)
    batch_size, gamma = p.i("batch"), p.f("gamma")

    # Value of a policy that never falls, the reference for the learned values.
    fall_only = p.s("reward") == "fall"
    perfect_q = 0.0 if fall_only or gamma == 1.0 else 1.0 / (1.0 - gamma)

    obs = scaled(env.reset(rng))
    ret, updates, loss, mean_q = 0.0, 0, 0.0, 0.0
    poses = env.pose()
    for step in range(1, p.i("steps") + 1):
        epsilon = max(p.f("eps_end"), 1.0 - (1.0 - p.f("eps_end")) * step / p.i("eps_decay"))
        if rng.uniform() < epsilon:
            action = rng.integer(env.n_actions)
        else:
            action = int(np.argmax(q_net.predict([obs])[0]))
        out = env.step([float(action)])
        reward = (-1.0 if out.terminated else 0.0) if fall_only else out.reward
        next_obs = scaled(out.obs)
        slot = buffer.add(obs, [float(action)], reward, next_obs, out.terminated)
        obs = next_obs
        ret += out.reward
        poses += env.pose()

        if step >= p.i("warmup") and step % p.i("train_every") == 0:
            if p.b("use_replay"):
                batch = buffer.sample(batch_size, rng)
            else:  # ablation: the latest, strongly correlated transitions
                n = min(batch_size, buffer.size)
                batch = buffer.gather([(slot - k) % buffer.capacity for k in range(n)])
            frozen = target if p.b("use_target") else q_net
            best_next = frozen.predict(batch.next_obs).max(axis=1, keepdims=True)
            y = batch.rew + gamma * (1.0 - batch.done) * best_next
            q = q_net(Tensor(batch.obs)).gather([int(a) for a in batch.act[:, 0]])
            objective = huber(q.sub(Tensor(y)))
            if p.b("lr_decay"):
                opt.lr = p.f("lr") * (1.0 - step / p.i("steps"))
            opt.step(objective)
            loss, mean_q = objective.item(), float(q.data.mean())
            updates += 1
            if updates % p.i("target_every") == 0:
                copy_params(target.params, q_net.params)

        if out.over:
            yield Frame(
                t=step,
                metrics={
                    "return": ret, "epsilon": epsilon, "loss": loss,
                    "mean_q": mean_q, "perfect_q": perfect_q,
                },
                arrays={"poses": poses},
            )
            obs, ret = scaled(env.reset(rng)), 0.0
            poses = env.pose()
