"""Advantage actor-critic with parallel environments (the synchronous form of Mnih et al.,
2016) and generalized advantage estimation (Schulman et al., 2016), on cart-pole."""

from __future__ import annotations

from collections.abc import Iterator

from rl.core.frame import Frame, RunContext
from rl.envs.control import CartPole
from rl.nn.optim import Adam
from rl.nn.tensor import Tensor
from rl.policy_gradient.common import (
    Collector,
    Policy,
    make_critic,
    mean,
    value_loss,
)


def run(ctx: RunContext) -> Iterator[Frame]:
    p, rng = ctx.params, ctx.rng()
    envs = [CartPole() for _ in range(p.i("envs"))]
    policy = Policy(envs[0], p.i("hidden"), rng)
    critic = make_critic(envs[0], p.i("hidden"), rng)
    actor_opt = Adam(policy.params, p.f("lr"), max_norm=0.5)
    critic_opt = Adam(critic.params, p.f("critic_lr"))
    collector = Collector(envs, rng, p.f("reward_scale"))
    per_update = p.i("envs") * p.i("horizon")

    for update in range(1, p.i("steps") // per_update + 1):
        batch = collector.rollout(policy, p.i("horizon"))
        adv, target = batch.advantages(critic, p.f("gamma"), p.f("lam"))
        value = float((target - adv).mean()) / p.f("reward_scale")

        # The advantage is a constant here: the actor loss must not train the critic.
        dist = policy.dist(batch.obs)
        entropy = dist.entropy().mean()
        gain = dist.log_prob(batch.act).mul(Tensor(adv)).mean()
        actor_opt.step(gain.add(entropy.mul(p.f("entropy_coef"))).neg())
        critic_opt.step(value_loss(critic, batch.obs, target))

        if collector.returns:
            yield Frame(
                t=update * per_update,
                metrics={
                    "return": mean(collector.returns), "entropy": entropy.item(),
                    "adv_std": float(adv.std()), "value": value,
                },
                arrays={"poses": collector.poses},
            )
