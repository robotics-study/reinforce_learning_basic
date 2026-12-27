"""Conservative Q-Learning, CQL(H) (Kumar et al., 2020), with eight headings on a fixed dataset."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from rl.core.frame import Frame, RunContext
from rl.envs.control import PointNav
from rl.nn.layers import MLP, copy_params, soft_update
from rl.nn.optim import Adam
from rl.nn.tensor import Tensor
from rl.offline.common import (
    DOCK,
    HEADINGS,
    Point,
    behaviour_episodes,
    decayed,
    discounted_success,
    draw_near,
    pack,
    rollout,
    stack,
    transitions,
)


def cql_regularizer(q: Tensor, actions: list[int], temperature: float) -> Tensor:
    """Mean of T logsumexp_a(Q(s, a) / T) - Q(s, a_data).

    This is T times the cross-entropy between the logged action and the policy softmax(Q / T).
    """
    return q.mul(1.0 / temperature).log_softmax().gather(actions).mean().mul(-temperature)


def softmax(q: np.ndarray, temperature: float) -> np.ndarray:
    return Tensor(q / temperature).softmax().data


def run(ctx: RunContext) -> Iterator[Frame]:
    p, rng = ctx.params, ctx.rng()
    env = PointNav()
    data = behaviour_episodes(rng, p.f("noise"), p.i("episodes"))
    buffer = transitions(data)
    logged, logged_lengths = pack([ep.points for ep in data])
    starts = [draw_near(DOCK, rng) for _ in range(p.i("tests"))]

    sizes = [env.obs_dim, p.i("hidden"), p.i("hidden"), len(HEADINGS)]
    q_net, target = MLP(sizes, rng), MLP(sizes, rng)
    copy_params(target.params, q_net.params)
    opt = Adam(q_net.params, p.f("lr"), max_norm=10.0)
    alpha, gamma, temperature = p.f("alpha"), p.f("gamma"), p.f("temperature")

    def greedy(obs: list[float]) -> Point:
        return HEADINGS[int(np.argmax(q_net.predict([obs])[0]))]

    def state_value(net: MLP, obs: np.ndarray) -> np.ndarray:
        """V(s) = sum_a pi(a | s) Q(s, a), one row per state."""
        q = net.predict(obs)
        value: np.ndarray = (softmax(q, temperature) * q).sum(axis=1, keepdims=True)
        return value

    for step in range(1, p.i("updates") + 1):
        batch = buffer.sample(p.i("batch"), rng)
        actions = [int(a) for a in batch.act[:, 0]]
        # The average runs over all headings, including those never logged in this state.
        y = batch.rew + gamma * (1.0 - batch.done) * state_value(target, batch.next_obs)
        q = q_net(Tensor(batch.obs))
        bellman = q.gather(actions).sub(Tensor(y)).square().mean().mul(0.5)
        regularizer = cql_regularizer(q, actions, temperature)
        opt.lr = decayed(p.f("lr"), step, p.i("updates"))
        opt.step(bellman.add(regularizer.mul(alpha)))
        soft_update(target.params, q_net.params, p.f("tau"))

        if step % p.i("eval_every") == 0:
            tests = [rollout(env, s, greedy) for s in starts]
            trails, lengths = pack([ep.points for ep in tests])
            predicted = state_value(q_net, stack([ep.obs[0] for ep in tests]))
            yield Frame(
                t=step,
                metrics={
                    "success": float(np.mean([ep.success for ep in tests])),
                    "actual": float(np.mean([discounted_success(ep, gamma) for ep in tests])),
                    "predicted": float(predicted.mean()),
                    "bellman": bellman.item(),
                    "regularizer": regularizer.item(),
                    "data_success": float(np.mean([ep.success for ep in data])),
                },
                arrays={
                    "trails": trails,
                    "lengths": lengths,
                    "success": [float(ep.success) for ep in tests],
                    "logged": logged,
                    "logged_lengths": logged_lengths,
                },
            )
