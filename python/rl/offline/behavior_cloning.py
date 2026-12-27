"""Behavior cloning (Pomerleau, 1988) and DAgger (Ross, Gordon & Bagnell, 2011)."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from rl.core.frame import Frame, RunContext
from rl.envs.control import PointNav
from rl.nn.layers import MLP
from rl.nn.optim import Adam
from rl.nn.tensor import Tensor
from rl.offline.common import (
    DOCK,
    Episode,
    Point,
    decayed,
    draw_near,
    pack,
    rollout,
    stack,
    steer,
)


def expert_labels(ep: Episode, clearance: float) -> list[Point]:
    """What the expert would have done in every state where a decision was made."""
    xs, ys = ep.points[0:-2:2], ep.points[1:-2:2]
    return [steer(x, y, PointNav.GOAL, clearance) for x, y in zip(xs, ys, strict=True)]


def squared_action_error(policy: MLP, episodes: list[Episode], clearance: float) -> float:
    """Mean squared distance to the expert's action over the states of these episodes."""
    obs = stack([o for ep in episodes for o in ep.obs[:-1]])
    want = stack([a for ep in episodes for a in expert_labels(ep, clearance)])
    return float(((policy.predict(obs) - want) ** 2).sum(axis=1).mean())


def run(ctx: RunContext) -> Iterator[Frame]:
    p, rng = ctx.params, ctx.rng()
    env, clearance = PointNav(), p.f("clearance")
    policy = MLP([env.obs_dim, p.i("hidden"), p.i("hidden"), env.act_dim], rng, "tanh")
    opt = Adam(policy.params, p.f("lr"))
    starts = [draw_near(DOCK, rng) for _ in range(p.i("tests"))]

    def expert(_: list[float]) -> Point:
        return steer(env.x, env.y, env.GOAL, clearance)

    def learner(obs: list[float]) -> list[float]:
        return [float(v) for v in policy.predict([obs])[0]]

    reference = [rollout(env, s, expert) for s in starts]

    states: list[list[float]] = []
    labels: list[Point] = []
    for episode in range(1, p.i("episodes") + 1):
        # The first episode is always the expert's; an untrained learner visits nothing useful.
        learner_drives = p.b("dagger") and episode > 1
        driver = learner if learner_drives else expert
        demo = rollout(env, draw_near(DOCK, rng), driver)
        states += demo.obs[:-1]
        labels += expert_labels(demo, clearance)

        loss, opt.lr = 0.0, decayed(p.f("lr"), episode - 1, p.i("episodes"))
        x, y = stack(states), stack(labels)
        for _ in range(p.i("updates")):
            idx = [rng.integer(len(states)) for _ in range(p.i("batch"))]
            error = policy(Tensor(x[idx])).sub(Tensor(y[idx]))
            objective = error.square().sum(axis=1).mean()
            opt.step(objective)
            loss = objective.item()

        tests = [rollout(env, s, learner) for s in starts]
        trails, lengths = pack([ep.points for ep in tests])
        yield Frame(
            t=episode,
            metrics={
                "success": float(np.mean([ep.success for ep in tests])),
                "expert_state_error": squared_action_error(policy, reference, clearance),
                "learner_state_error": squared_action_error(policy, tests, clearance),
                "labels": float(len(states)),
                "loss": loss,
            },
            arrays={
                "trails": trails,
                "lengths": lengths,
                "success": [float(ep.success) for ep in tests],
                "demo": demo.points,
            },
        )
