"""Trust region policy optimization (Schulman et al., 2015) with GAE, on cart-pole."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Sequence

import numpy as np

from rl.core.frame import Frame, RunContext
from rl.envs.control import CartPole
from rl.nn.layers import MLP
from rl.nn.optim import Adam
from rl.nn.tensor import Tensor
from rl.policy_gradient.common import (
    Collector,
    Distribution,
    Policy,
    fit_critic,
    make_critic,
    mean,
    normalized,
)

BACKTRACKS = 10  # the line search halves the step at most this many times


def flatten(arrays: Sequence[np.ndarray]) -> np.ndarray:
    return np.concatenate([a.ravel() for a in arrays])


def assign(params: Sequence[Tensor], flat: np.ndarray) -> None:
    at = 0
    for p in params:
        p.data = flat[at : at + p.data.size].reshape(p.shape).copy()
        at += p.data.size


def gradient(scalar: Tensor, params: Sequence[Tensor]) -> np.ndarray:
    for p in params:
        p.grad = None
    scalar.backward()
    return flatten([p.grad if p.grad is not None else np.zeros(p.shape) for p in params])


def jvp(net: MLP, x: np.ndarray, v: np.ndarray) -> np.ndarray:
    """J v: how the outputs of a tanh network move when its weights move along v."""
    h, dh, at = x, np.zeros_like(x), 0
    last = len(net.weights) - 1
    for k, (w, b) in enumerate(zip(net.weights, net.biases, strict=True)):
        dw = v[at : at + w.data.size].reshape(w.shape)
        at += w.data.size
        db = v[at : at + b.data.size].reshape(b.shape)
        at += b.data.size
        h, dh = h @ w.data + b.data, dh @ w.data + h @ dw + db
        if k < last:
            h = np.tanh(h)
            dh = (1.0 - h * h) * dh
    return dh


def fisher_vector_product(policy: Policy, obs: np.ndarray, v: np.ndarray) -> np.ndarray:
    """F v = mean over states of J^T M J v, with M = diag(p) - p p^T for a softmax.

    The autograd is first order, so the Hessian of the KL divergence cannot be obtained by
    differentiating twice. At the current policy that Hessian equals this product exactly:
    the term with second derivatives of the network is multiplied by the gradient of the KL
    with respect to the logits, which is zero there. J v is a forward pass, J^T u a backward one.
    """
    p = Tensor(policy.net.predict(obs)).softmax().data
    dz = jvp(policy.net, obs, v)
    u = p * (dz - (p * dz).sum(axis=1, keepdims=True)) / len(obs)
    return gradient(policy.net(Tensor(obs)).mul(Tensor(u)).sum(), policy.params)


def conjugate_gradient(
    product: Callable[[np.ndarray], np.ndarray], b: np.ndarray, iters: int
) -> np.ndarray:
    """Approximate solution of A x = b that needs only products A v."""
    x, r, d = np.zeros_like(b), b.copy(), b.copy()
    rr = float(r @ r)
    for _ in range(iters):
        if rr < 1e-10:
            break
        ad = product(d)
        alpha = rr / float(d @ ad)
        x = x + alpha * d
        r = r - alpha * ad
        rr_new = float(r @ r)
        d = r + (rr_new / rr) * d
        rr = rr_new
    return x


def run(ctx: RunContext) -> Iterator[Frame]:
    p, rng = ctx.params, ctx.rng()
    envs = [CartPole() for _ in range(p.i("envs"))]
    policy = Policy(envs[0], p.i("hidden"), rng)
    critic = make_critic(envs[0], p.i("hidden"), rng)
    critic_opt = Adam(critic.params, p.f("critic_lr"))
    collector = Collector(envs, rng, p.f("reward_scale"))
    max_kl = p.f("max_kl")

    for update in range(1, p.i("updates") + 1):
        batch = collector.rollout(policy, p.i("horizon"))
        raw_adv, target = batch.advantages(critic, p.f("gamma"), p.f("lam"))
        adv = Tensor(normalized(raw_adv))
        old = policy.frozen(batch.obs)
        old_logp = old.log_prob(batch.act)

        def surrogate(dist: Distribution) -> Tensor:
            ratio = dist.log_prob(batch.act).sub(old_logp).exp()  # noqa: B023
            return ratio.mul(adv).mean()  # noqa: B023

        def damped_fisher(v: np.ndarray) -> np.ndarray:
            return fisher_vector_product(policy, batch.obs, v) + p.f("damping") * v  # noqa: B023

        g = gradient(surrogate(policy.dist(batch.obs)), policy.params)
        direction = conjugate_gradient(damped_fisher, g, p.i("cg_iters")) if p.b("natural") else g
        # The quadratic model of the KL reaches max_kl at exactly this length.
        curvature = float(direction @ damped_fisher(direction))
        full_step = math.sqrt(2.0 * max_kl / (curvature + 1e-12)) * direction

        theta = flatten([w.data for w in policy.params])
        before = surrogate(old).item()
        fraction, accepted = 1.0, False
        gain, kl = 0.0, 0.0
        for _ in range(BACKTRACKS):
            assign(policy.params, theta + fraction * full_step)
            new = policy.frozen(batch.obs)
            gain = surrogate(new).item() - before
            kl = new.kl_from(old).mean().item()
            accepted = not p.b("line_search") or (gain > 0.0 and kl <= max_kl)
            if accepted:
                break
            fraction *= 0.5
        if not accepted:
            assign(policy.params, theta)
            fraction, gain, kl = 0.0, 0.0, 0.0

        fit_critic(
            critic, critic_opt, batch.obs, target, p.i("critic_epochs"), p.i("minibatch"), rng
        )
        if collector.returns:
            yield Frame(
                t=update * len(batch.rew),
                metrics={
                    "return": mean(collector.returns), "kl": kl, "gain": gain,
                    "fraction": fraction, "entropy": old.entropy().mean().item(),
                },
                arrays={"poses": collector.poses},
            )
