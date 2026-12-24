"""REINFORCE (Williams, 1992) with reward-to-go and a learned baseline, on cart-pole."""

from __future__ import annotations

from collections.abc import Iterator, Sequence

import numpy as np

from rl.core.frame import Frame, RunContext
from rl.core.returns import discounted_returns
from rl.envs.control import CartPole
from rl.nn.optim import Adam
from rl.nn.tensor import Tensor
from rl.policy_gradient.common import Policy, fit_critic, make_critic, mean


def surrogate(policy: Policy, obs: np.ndarray, act: np.ndarray, weight: np.ndarray) -> Tensor:
    """Scalar whose gradient is minus the sum of weight * grad log pi (Adam minimizes)."""
    return policy.dist(obs).log_prob(act).mul(Tensor(weight)).sum().neg()


def gradient(loss: Tensor, params: Sequence[Tensor]) -> np.ndarray:
    for p in params:
        p.grad = None
    loss.backward()
    return np.concatenate([p.grad.ravel() for p in params if p.grad is not None])


def gradient_noise(grads: Sequence[np.ndarray]) -> float:
    """Root of the total variance of one episode's gradient, summed over all weights."""
    stack = np.stack(grads)
    return float(np.sqrt(stack.var(axis=0, ddof=1).sum()))


def run(ctx: RunContext) -> Iterator[Frame]:
    p, rng = ctx.params, ctx.rng()
    env = CartPole()
    policy = Policy(env, p.i("hidden"), rng)
    critic = make_critic(env, p.i("hidden"), rng)
    opt = Adam(policy.params, p.f("lr"))
    critic_opt = Adam(critic.params, p.f("critic_lr"))
    gamma, n_episodes = p.f("gamma"), p.i("episodes")

    steps = 0
    for _ in range(p.i("updates")):
        episodes: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        returns, poses = [], []
        for _ in range(n_episodes):
            obs_list, act_list, rewards = [], [], []
            obs, over, poses = env.reset(rng), False, env.pose()
            while not over:
                action = policy.frozen([obs]).sample(rng)[0]
                out = env.step(action)
                obs_list.append(obs)
                act_list.append(action)
                rewards.append(out.reward)
                poses += env.pose()
                obs, over = out.obs, out.over
            to_go = discounted_returns(rewards, gamma)
            episodes.append((np.array(obs_list), np.array(act_list), np.array(to_go)[:, None]))
            returns.append(sum(rewards))
            steps += len(rewards)

        obs_all, act_all, to_go_all = (np.concatenate(x) for x in zip(*episodes, strict=True))
        weights = []
        for obs_arr, _, g in episodes:
            weight = g if p.b("reward_to_go") else np.full_like(g, g[0, 0])
            weights.append(weight - critic.predict(obs_arr) if p.b("baseline") else weight)
        noise = gradient_noise([
            gradient(surrogate(policy, e[0], e[1], w), policy.params)
            for e, w in zip(episodes, weights, strict=True)
        ])
        entropy = policy.frozen(obs_all).entropy().mean().item()
        loss = surrogate(policy, obs_all, act_all, np.concatenate(weights)).mul(1.0 / n_episodes)
        norm = opt.step(loss)

        # The baseline is fitted after its use: a baseline fitted to these same returns
        # would depend on the actions it is compared with.
        if p.b("baseline"):
            fit_critic(
                critic, critic_opt, obs_all, to_go_all, p.i("critic_epochs"), p.i("batch"), rng
            )
        yield Frame(
            t=steps,
            metrics={
                "return": mean(returns), "grad_noise": noise, "grad_norm": norm,
                "entropy": entropy,
            },
            arrays={"poses": poses},
        )
