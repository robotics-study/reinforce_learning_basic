"""Proximal policy optimization (Schulman et al., 2017) on cart-pole or the pendulum."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace

import numpy as np

from rl.core.frame import Frame, RunContext
from rl.envs.control import CartPole, ControlEnv, Pendulum
from rl.nn.optim import Adam
from rl.nn.tensor import Tensor
from rl.policy_gradient.common import (
    Collector,
    Policy,
    make_critic,
    mean,
    minibatches,
    normalized,
    value_loss,
)


def clipped_objective(ratio: Tensor, adv: Tensor, clip: float) -> Tensor:
    """min(r A, clip(r) A): moving r past the clip range does not increase the objective."""
    return ratio.mul(adv).minimum(ratio.clip(1.0 - clip, 1.0 + clip).mul(adv))


def adapted(beta: float, kl: float, target: float) -> float:
    """Penalty coefficient for the next update (section 4 of the paper)."""
    if kl > 1.5 * target:
        return beta * 2.0
    return beta / 2.0 if kl < target / 1.5 else beta


def run(ctx: RunContext) -> Iterator[Frame]:
    p, rng = ctx.params, ctx.rng()
    task = CartPole if p.s("env") == "cartpole" else Pendulum
    envs: list[ControlEnv] = [task() for _ in range(p.i("envs"))]
    policy = Policy(envs[0], p.i("hidden"), rng)
    critic = make_critic(envs[0], p.i("hidden"), rng)
    actor_opt = Adam(policy.params, p.f("lr"), max_norm=0.5)
    critic_opt = Adam(critic.params, p.f("lr"))
    collector = Collector(envs, rng, p.f("reward_scale"))
    per_update = p.i("envs") * p.i("horizon")
    objective, clip, beta = p.s("objective"), p.f("clip"), 1.0

    for update in range(1, p.i("steps") // per_update + 1):
        batch = collector.rollout(policy, p.i("horizon"))
        if not p.b("bootstrap_timeout"):  # ablation: treat the time limit as a failure
            ends = zip(batch.terminated, batch.truncated, strict=True)
            batch = replace(batch, terminated=[a or b for a, b in ends])
        # Computed once per batch, before the critic changes.
        adv, target = batch.advantages(critic, p.f("gamma"), p.f("lam"))
        value = float((target - adv).mean()) / p.f("reward_scale")
        old = policy.frozen(batch.obs)
        old_logp = old.log_prob(batch.act).data

        for _ in range(p.i("epochs")):
            for idx in minibatches(per_update, p.i("minibatch"), rng):
                obs, a = batch.obs[idx], adv[idx]
                weight = Tensor(normalized(a) if p.b("normalize_adv") else a)
                dist = policy.dist(obs)
                ratio = dist.log_prob(batch.act[idx]).sub(Tensor(old_logp[idx])).exp()
                if objective == "clip":
                    gain = clipped_objective(ratio, weight, clip).mean()
                else:
                    gain = ratio.mul(weight).mean()
                    if objective == "kl_penalty":
                        gain = gain.sub(dist.kl_from(old.rows(idx)).mean().mul(beta))
                bonus = dist.entropy().mean().mul(p.f("entropy_coef"))
                actor_opt.step(gain.add(bonus).neg())
                critic_opt.step(value_loss(critic, obs, target[idx]))

        new = policy.frozen(batch.obs)
        kl = new.kl_from(old).mean().item()
        ratios = np.exp(new.log_prob(batch.act).data - old_logp)
        beta = adapted(beta, kl, p.f("target_kl"))
        if collector.returns:
            yield Frame(
                t=update * per_update,
                metrics={
                    "return": mean(collector.returns), "kl": kl,
                    "clip_fraction": float((np.abs(ratios - 1.0) > clip).mean()),
                    "entropy": old.entropy().mean().item(), "value": value,
                },
                arrays={"poses": collector.poses},
            )
