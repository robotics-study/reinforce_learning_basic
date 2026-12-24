"""Quantile regression DQN (Dabney et al., 2018) on a crossing with a risky short cut."""

from __future__ import annotations

import math
from collections.abc import Iterator

import numpy as np

from rl.core.frame import Frame, RunContext
from rl.core.replay import ReplayBuffer
from rl.core.rng import Rng
from rl.envs.narrow_gap import NarrowGap
from rl.nn.layers import MLP, copy_params
from rl.nn.optim import Adam
from rl.nn.tensor import Tensor


def quantile_huber(theta: Tensor, target: np.ndarray, kappa: float) -> Tensor:
    """Quantile Huber loss between (B, N) predictions and (B, M) target samples.

    Every prediction i is compared with every target j. An error counts tau_i when the
    target is above the prediction and 1 - tau_i when it is below. The gradient is written
    out by hand, since a graph over all B * N * M pairs would dominate the training time.
    """
    b, n = theta.shape
    m = target.shape[1]
    tau = ((np.arange(n) + 0.5) / n)[None, :, None]
    error = target[:, None, :] - theta.data[:, :, None]  # (B, N, M)
    weight = np.abs(tau - (error < 0.0)) / kappa
    small = np.minimum(np.maximum(error, -kappa), kappa)  # derivative of the Huber loss
    # small * (e - small / 2) is e^2 / 2 inside [-kappa, kappa] and linear outside.
    loss = float((weight * small * (error - 0.5 * small)).sum()) / (b * m)
    grad = -(weight * small).sum(axis=2) / (b * m)
    return Tensor(loss, (theta,), lambda g: theta._accumulate(g * grad))


def action_scores(quantiles: np.ndarray, n: int, risk: float) -> np.ndarray:
    """Mean of the lowest `risk` share of the quantiles, for each action in (B, A * n)."""
    k = max(1, math.ceil(risk * n))
    scores: np.ndarray = quantiles.reshape(len(quantiles), -1, n)[:, :, :k].mean(axis=2)
    return scores


def rollout(
    q_net: MLP, envs: list[NarrowGap], n: int, risk: float, gamma: float, rng: Rng
) -> tuple[list[float], int, list[list[float]]]:
    """Greedy episodes from the start: discounted returns, number of falls, and paths."""
    obs = [env.reset_to(*env.START) for env in envs]
    returns, paths, falls = [0.0] * len(envs), [env.pose() for env in envs], 0
    alive, discount = list(range(len(envs))), 1.0
    while alive:
        scores = action_scores(q_net.predict([obs[i] for i in alive]), n, risk)
        still = []
        for i, a in zip(alive, scores.argmax(axis=1), strict=True):
            out = envs[i].step([float(a)], rng)
            obs[i] = out.obs
            returns[i] += discount * out.reward
            paths[i] += envs[i].pose()
            falls += envs[i].in_pit(envs[i].x, envs[i].y)
            if not out.over:
                still.append(i)
        alive = still
        discount *= gamma
    return returns, falls, paths


def run(ctx: RunContext) -> Iterator[Frame]:
    p, rng = ctx.params, ctx.rng()
    noise, pit_cost = p.f("noise"), p.f("pit_cost")
    env = NarrowGap(noise, pit_cost)
    n, risk, gamma = p.i("quantiles"), p.f("risk"), p.f("gamma")
    sizes = [env.obs_dim, p.i("hidden"), p.i("hidden"), env.n_actions * n]
    q_net, target = MLP(sizes, rng), MLP(sizes, rng)
    copy_params(target.params, q_net.params)
    opt = Adam(q_net.params, p.f("lr"), max_norm=10.0)
    buffer = ReplayBuffer(p.i("buffer"), env.obs_dim, 1)
    batch_size = p.i("batch")
    probes = [NarrowGap(noise, pit_cost) for _ in range(p.i("rollouts"))]

    def evaluate(step: int) -> Frame:
        start = q_net.predict([env.observe(*env.START)])
        best = int(action_scores(start, n, risk)[0].argmax())
        learned = start[0, best * n : (best + 1) * n]
        returns, falls, paths = rollout(q_net, probes, n, risk, gamma, rng)
        returns.sort()
        # W1 distance: match both quantile functions level by level.
        m = len(returns)
        gaps = [abs(g - learned[int((k + 0.5) * n / m)]) for k, g in enumerate(returns)]
        worst = returns[: max(1, m // 4)]
        shown = paths[:12]
        return Frame(
            t=step,
            metrics={
                "return": sum(returns) / m,
                "predicted": float(learned.mean()),
                "worst_quarter": sum(worst) / len(worst),
                "falls": falls / m,
                "w1": float(sum(gaps)) / m,
            },
            arrays={
                "quantiles": learned.tolist(),
                "returns": returns,
                "paths": [v for path in shown for v in path],
                "path_sizes": [float(len(path)) for path in shown],
            },
        )

    yield evaluate(0)
    obs = env.reset(rng)
    for step in range(1, p.i("steps") + 1):
        epsilon = max(p.f("eps_end"), 1.0 - (1.0 - p.f("eps_end")) * step / p.i("eps_decay"))
        if rng.uniform() < epsilon:
            action = rng.integer(env.n_actions)
        else:
            action = int(action_scores(q_net.predict([obs]), n, risk)[0].argmax())
        out = env.step([float(action)], rng)
        buffer.add(obs, [float(action)], out.reward, out.obs, out.terminated)
        obs = env.reset(rng) if out.over else out.obs

        if step >= p.i("warmup") and step % p.i("train_every") == 0:
            batch = buffer.sample(batch_size, rng)
            following = target.predict(batch.next_obs)
            best = action_scores(following, n, risk).argmax(axis=1)
            chosen = following.reshape(batch_size, -1, n)[np.arange(batch_size), best]
            y = batch.rew + gamma * (1.0 - batch.done) * chosen  # shift and scale every quantile
            rows = [i * env.n_actions + int(a) for i, a in enumerate(batch.act[:, 0])]
            theta = q_net(Tensor(batch.obs)).reshape(batch_size * env.n_actions, n).rows(rows)
            opt.lr = p.f("lr") * (1.0 - step / p.i("steps"))
            opt.step(quantile_huber(theta, y, p.f("kappa")))
            if step // p.i("train_every") % p.i("target_every") == 0:
                copy_params(target.params, q_net.params)

        if step % p.i("eval_every") == 0:
            yield evaluate(step)
