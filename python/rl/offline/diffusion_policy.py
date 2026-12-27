"""Diffusion Policy (Chi et al., 2023): action sequences sampled by DDPM (Ho et al., 2020)."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator

import numpy as np

from rl.core.frame import Frame, RunContext
from rl.core.rng import Rng
from rl.envs.pillar import Pillar
from rl.nn.layers import MLP, copy_params, soft_update
from rl.nn.optim import Adam
from rl.nn.tensor import Tensor
from rl.offline.common import decayed, one_hot, pack, stack

SHOWN = 12  # action sequences drawn from the start state for the picture of the denoising steps


def demonstration(
    env: Pillar, rng: Rng
) -> tuple[list[list[float]], list[list[float]], list[float]]:
    """One demonstration: a random side, then waypoint steering with a little noise."""
    y_pass = 5.2 if rng.uniform() < 0.5 else 0.8
    route = [(4.3, y_pass), (5.7, y_pass), env.GOAL]
    obs = [env.reset_to(env.START[0], env.START[1] + rng.uniform(-0.1, 0.1))]
    actions: list[list[float]] = []
    points = env.pose()
    while True:
        while len(route) > 1 and env.x > route[0][0] - 0.2:
            route.pop(0)
        tx, ty = route[0]
        dx, dy = tx - env.x, ty - env.y
        dist = math.sqrt(dx * dx + dy * dy) + 1e-9
        a = [0.9 * dx / dist + rng.gaussian(0.0, 0.05), 0.9 * dy / dist + rng.gaussian(0.0, 0.05)]
        out = env.step(a)
        actions.append(a)
        points += env.pose()
        if out.over:
            return obs, actions, points
        obs.append(out.obs)


def noise_schedule(levels: int) -> np.ndarray:
    """alpha_bar for k = 0..levels, the cosine schedule of Nichol & Dhariwal (2021)."""
    f = [math.cos((k / levels + 0.008) / 1.008 * math.pi / 2) ** 2 for k in range(levels + 1)]
    bar = [1.0]
    for k in range(1, levels + 1):
        bar.append(bar[-1] * max(f[k] / f[k - 1], 0.001))  # beta is capped at 0.999
    return np.array(bar)


def gaussians(rows: int, cols: int, rng: Rng) -> np.ndarray:
    return stack([[rng.gaussian() for _ in range(cols)] for _ in range(rows)])


def denoise(
    net: MLP, obs: np.ndarray, size: int, alpha_bar: np.ndarray, rng: Rng
) -> list[np.ndarray]:
    """Reverse process. Returns the action sequences at every level, pure noise first."""
    levels = len(alpha_bar) - 1
    x = gaussians(len(obs), size, rng)
    history = [x]
    for k in range(levels, 0, -1):
        ab, ab_prev = alpha_bar[k], alpha_bar[k - 1]
        alpha = ab / ab_prev
        eps = net.predict(np.concatenate([obs, x, one_hot([k - 1] * len(obs), levels)], axis=1))
        # Commands lie in [-1, 1], so the estimate of the clean sequence is clipped too.
        clean = np.clip((x - math.sqrt(1.0 - ab) * eps) / math.sqrt(ab), -1.0, 1.0)
        mean = (
            math.sqrt(ab_prev) * (1.0 - alpha) * clean + math.sqrt(alpha) * (1.0 - ab_prev) * x
        ) / (1.0 - ab)
        std = math.sqrt((1.0 - ab_prev) / (1.0 - ab) * (1.0 - alpha))
        x = mean + std * gaussians(len(obs), size, rng) if k > 1 else mean
        history.append(x)
    return history


def rollout_all(
    predict: Callable[[np.ndarray], np.ndarray], starts: list[float], execute: int
) -> tuple[list[list[float]], list[bool]]:
    """Receding horizon control: predict a sequence, execute its first actions, repeat."""
    envs = [Pillar() for _ in starts]
    obs = [env.reset_to(env.START[0], y) for env, y in zip(envs, starts, strict=True)]
    points = [env.pose() for env in envs]
    success = [False] * len(envs)
    active = list(range(len(envs)))
    while active:
        sequences = predict(stack([obs[i] for i in active]))
        still = []
        for i, sequence in zip(active, sequences, strict=True):
            over = False
            for j in range(execute):
                out = envs[i].step([float(sequence[2 * j]), float(sequence[2 * j + 1])])
                obs[i], over = out.obs, out.over
                points[i] += envs[i].pose()
                if over:
                    success[i] = out.reward > 0.0
                    break
            if not over:
                still.append(i)
        active = still
    return points, success


def run(ctx: RunContext) -> Iterator[Frame]:
    p, rng = ctx.params, ctx.rng()
    env = Pillar()
    size, levels, batch = 2 * p.i("horizon"), p.i("levels"), p.i("batch")
    execute = min(p.i("execute"), p.i("horizon"))
    diffusion = p.s("policy") == "diffusion"

    all_obs: list[list[float]] = []
    all_sequences: list[list[float]] = []
    demos: list[list[float]] = []
    for _ in range(p.i("demos")):
        obs, actions, path = demonstration(env, rng)
        demos.append(path)
        padded = [min(1.0, max(-1.0, v)) for a in actions for v in a] + [0.0] * size
        all_obs += obs
        all_sequences += [padded[2 * t : 2 * t + size] for t in range(len(obs))]
    x_obs, x_seq = stack(all_obs), stack(all_sequences)

    h = p.i("hidden")
    inputs = env.obs_dim + (size + levels if diffusion else 0)
    net = MLP([inputs, h, h, size], rng)
    # Samples come from a running average of the weights, which moves less than the last iterate.
    smooth = MLP([inputs, h, h, size], rng)
    copy_params(smooth.params, net.params)
    opt = Adam(net.params, p.f("lr"))
    alpha_bar = noise_schedule(levels)
    starts = [env.START[1] + rng.uniform(-0.1, 0.1) for _ in range(p.i("tests"))]
    here = stack([env.reset_to(*env.START)] * SHOWN)
    demo_points, demo_lengths = pack(demos)

    def predict(obs: np.ndarray) -> np.ndarray:
        return denoise(smooth, obs, size, alpha_bar, rng)[-1] if diffusion else smooth.predict(obs)

    for step in range(1, p.i("updates") + 1):
        idx = [rng.integer(len(x_obs)) for _ in range(batch)]
        obs_b, seq_b = x_obs[idx], x_seq[idx]
        if diffusion:
            ks = [1 + rng.integer(levels) for _ in range(batch)]
            eps = gaussians(batch, size, rng)
            ab = alpha_bar[ks][:, None]
            noisy = np.sqrt(ab) * seq_b + np.sqrt(1.0 - ab) * eps
            level = one_hot([k - 1 for k in ks], levels)
            guess, want = net(Tensor(np.concatenate([obs_b, noisy, level], axis=1))), eps
        else:
            guess, want = net(Tensor(obs_b)), seq_b
        loss = guess.sub(Tensor(want)).square().mean()
        opt.lr = decayed(p.f("lr"), step, p.i("updates"))
        opt.step(loss)
        soft_update(smooth.params, net.params, p.f("averaging"))

        if step % p.i("eval_every") == 0:
            points, success = rollout_all(predict, starts, execute)
            trails, lengths = pack(points)
            history = denoise(smooth, here, size, alpha_bar, rng) if diffusion else [predict(here)]
            above = [max(t[1::2]) - 3.0 > 3.0 - min(t[1::2]) for t in points]
            passed = [a for a, ok in zip(above, success, strict=True) if ok]
            yield Frame(
                t=step,
                metrics={
                    "success": float(np.mean(success)),
                    "above": float(np.mean(passed)) if passed else 0.5,
                    "loss": loss.item(),
                },
                arrays={
                    "trails": trails,
                    "lengths": lengths,
                    "success": [float(ok) for ok in success],
                    "demos": demo_points,
                    "demo_lengths": demo_lengths,
                    "denoise": [float(v) for x in history for v in x.ravel()],
                },
            )
