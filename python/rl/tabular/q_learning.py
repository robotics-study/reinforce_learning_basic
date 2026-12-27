"""Q-learning (Watkins, 1989; Watkins & Dayan, 1992) and Double Q-learning (van Hasselt, 2010)."""

from __future__ import annotations

from collections.abc import Iterator

from rl.core.frame import Frame, RunContext
from rl.core.policy import argmax, epsilon_greedy
from rl.tabular.common import flatten, greedy_path, make_grid


def run(ctx: RunContext) -> Iterator[Frame]:
    p, rng, world = ctx.params, ctx.rng(), make_grid(ctx)
    alpha, gamma, epsilon = p.f("alpha"), p.f("gamma"), p.f("epsilon")
    double = p.b("double")
    qa = [[0.0] * world.n_actions for _ in range(world.n_states)]
    # Plain Q-learning selects and evaluates with one table, so both names share it.
    qb = [[0.0] * world.n_actions for _ in range(world.n_states)] if double else qa

    for episode in range(1, p.i("episodes") + 1):
        s = world.reset()
        ret, steps = 0.0, 0
        visits = [0.0] * world.n_states
        for _ in range(p.i("max_steps")):
            visits[s] += 1.0
            a = epsilon_greedy([x + y for x, y in zip(qa[s], qb[s], strict=True)], epsilon, rng)
            s2, r, terminated = world.step(a, rng)

            # Double Q-learning updates each table with probability 1/2. That table picks the
            # next action and the other one scores it, so one overestimated value cannot do both.
            upd, other = (qa, qb) if not double or rng.uniform() < 0.5 else (qb, qa)
            bootstrap = 0.0 if terminated else other[s2][argmax(upd[s2])]
            upd[s][a] += alpha * (r + gamma * bootstrap - upd[s][a])

            ret += r
            steps += 1
            s = s2
            if terminated:
                break

        pairs = zip(qa, qb, strict=True)
        q = [[(x + y) / 2 for x, y in zip(ra, rb, strict=True)] for ra, rb in pairs]
        yield Frame(
            t=episode,
            metrics={"return": ret, "steps": float(steps), "start_value": max(q[world.start])},
            arrays={"q": flatten(q), "path": greedy_path(world, q), "visits": visits},
        )
