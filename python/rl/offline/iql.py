"""Implicit Q-Learning (Kostrikov, Nair & Levine, 2022) on walks that must be stitched together."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from rl.core.frame import Frame, RunContext
from rl.envs.gridworld import GridWorld
from rl.nn.layers import MLP, copy_params, soft_update
from rl.nn.optim import Adam
from rl.nn.tensor import Tensor
from rl.offline.common import CROSSING, JUNCTION, crossing_walks, greedy_walk, one_hot

MAX_WEIGHT = 100.0  # one very good action must not dominate a minibatch


def expectile_loss(diff: Tensor, tau: float) -> Tensor:
    """Mean of |tau - 1(diff < 0)| * diff^2."""
    weight = np.where(diff.data < 0.0, 1.0 - tau, tau)
    return diff.square().mul(Tensor(weight)).mean()


def run(ctx: RunContext) -> Iterator[Frame]:
    p, rng = ctx.params, ctx.rng()
    world = GridWorld(CROSSING)
    n = world.n_states
    walks = crossing_walks(rng, p.f("noise"), p.i("episodes"))
    # (state, action, reward, next state, terminal) for every logged move
    steps = [
        (s, a, float(world.cells[s2] == "G"), s2, float(world.is_terminal(s2)))
        for w in walks
        for s, a, s2 in zip(w.states[:-1], w.actions, w.states[1:], strict=True)
    ]
    visits = np.bincount([step[0] for step in steps], minlength=n)

    h, lr = p.i("hidden"), p.f("lr")
    q_net, q_target = MLP([n, h, 4], rng), MLP([n, h, 4], rng)
    copy_params(q_target.params, q_net.params)
    v_net, policy = MLP([n, h, 1], rng), MLP([n, h, 4], rng)
    q_opt, v_opt, pi_opt = (Adam(net.params, lr) for net in (q_net, v_net, policy))
    tau, beta, gamma = p.f("tau"), p.f("beta"), p.f("gamma")
    everywhere = one_hot(range(n), n)

    for step in range(1, p.i("updates") + 1):
        batch = [steps[rng.integer(len(steps))] for _ in range(p.i("batch"))]
        states, actions, rewards, following, done = zip(*batch, strict=True)
        obs, next_obs = one_hot(states, n), one_hot(following, n)
        rew, live = np.array(rewards)[:, None], 1.0 - np.array(done)[:, None]

        # Both value updates read Q at the logged action only; no other action is evaluated.
        q_logged = Tensor(q_target.predict(obs)).gather(actions).data
        v_opt.step(expectile_loss(Tensor(q_logged).sub(v_net(Tensor(obs))), tau))
        y = rew + gamma * live * v_net.predict(next_obs)
        q_opt.step(q_net(Tensor(obs)).gather(actions).sub(Tensor(y)).square().mean())
        soft_update(q_target.params, q_net.params, p.f("polyak"))

        advantage = q_logged - v_net.predict(obs)
        weight = np.minimum(np.exp(beta * advantage), MAX_WEIGHT)
        log_p = policy(Tensor(obs)).log_softmax().gather(actions)
        pi_opt.step(log_p.mul(Tensor(weight)).mean().neg())

        if step % p.i("eval_every") == 0:
            path = greedy_walk(world, policy.predict(everywhere).tolist())
            solved = world.cells[path[-1]] == "G"
            values = v_net.predict(everywhere)[:, 0]
            yield Frame(
                t=step,
                metrics={
                    "return": gamma ** (len(path) - 2) if solved else 0.0,
                    "moves": float(len(path) - 1),
                    "v_start": float(values[world.start]),
                    "v_crossing": float(values[JUNCTION]),
                },
                arrays={
                    # States that never occur in the data have no meaningful value.
                    "values": np.where(visits > 0, values, 0.0).tolist(),
                    "path": [float(s) for s in path],
                },
            )
