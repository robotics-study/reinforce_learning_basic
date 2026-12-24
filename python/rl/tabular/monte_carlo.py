"""Monte Carlo control with epsilon-soft policies, and off-policy evaluation.

Follows Sutton & Barto (2018), sections 5.4 to 5.6.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator

from rl.core.frame import Frame, RunContext
from rl.core.policy import argmax, epsilon_greedy
from rl.core.returns import discounted_returns
from rl.core.rng import Rng
from rl.envs.gridworld import GridWorld
from rl.tabular.common import flatten, greedy_path, make_grid, optimal_q

Episode = tuple[list[int], list[int], list[float]]


def rollout(world: GridWorld, act: Callable[[int], int], rng: Rng, limit: int) -> Episode:
    """States, actions and rewards of one episode."""
    states: list[int] = []
    actions: list[int] = []
    rewards: list[float] = []
    s = world.reset()
    for _ in range(limit):
        a = act(s)
        s2, r, terminated = world.step(a, rng)
        states.append(s)
        actions.append(a)
        rewards.append(r)
        s = s2
        if terminated:
            break
    return states, actions, rewards


def run(ctx: RunContext) -> Iterator[Frame]:
    yield from _control(ctx) if ctx.params.s("task") == "control" else _evaluate(ctx)


def _control(ctx: RunContext) -> Iterator[Frame]:
    p, rng, world = ctx.params, ctx.rng(), make_grid(ctx)
    gamma, epsilon, alpha = p.f("gamma"), p.f("epsilon"), p.f("alpha")
    first_visit, limit = p.b("first_visit"), p.i("max_steps")
    q = [[0.0] * world.n_actions for _ in range(world.n_states)]
    count = [[0] * world.n_actions for _ in range(world.n_states)]

    for episode in range(1, p.i("episodes") + 1):
        states, actions, rewards = rollout(
            world, lambda s: epsilon_greedy(q[s], epsilon, rng), rng, limit
        )
        returns = discounted_returns(rewards, gamma)
        visits = [0.0] * world.n_states
        seen: set[tuple[int, int]] = set()
        for s, a, g in zip(states, actions, returns, strict=True):
            visits[s] += 1.0
            if first_visit and (s, a) in seen:
                continue
            seen.add((s, a))
            count[s][a] += 1
            step = alpha if alpha > 0 else 1.0 / count[s][a]
            q[s][a] += step * (g - q[s][a])

        yield Frame(
            t=episode,
            metrics={
                "return": sum(rewards),
                "steps": float(len(rewards)),
                "start_value": max(q[world.start]),
            },
            arrays={"q": flatten(q), "path": greedy_path(world, q), "visits": visits},
        )


def _evaluate(ctx: RunContext) -> Iterator[Frame]:
    """Value of the start under the optimal policy, from episodes of an epsilon-soft one."""
    p, rng, world = ctx.params, ctx.rng(), make_grid(ctx)
    gamma, epsilon = p.f("gamma"), p.f("epsilon")
    first_visit, limit, runs = p.b("first_visit"), p.i("max_steps"), p.i("runs")
    q_star = optimal_q(world, gamma)
    target = [argmax(row) for row in q_star]
    truth = max(q_star[world.start])

    # Per run: number of returns, sum of rho, sum of rho * G; and count, sum of G on-policy.
    off = [[0.0, 0.0, 0.0] for _ in range(runs)]
    on = [[0.0, 0.0] for _ in range(runs)]

    def behave(s: int) -> int:
        return rng.integer(world.n_actions) if rng.uniform() < epsilon else target[s]

    greedy_prob = 1.0 - epsilon + epsilon / world.n_actions
    for episode in range(1, p.i("episodes") + 1):
        for total, plain in zip(off, on, strict=True):
            states, actions, rewards = rollout(world, behave, rng, limit)
            g, rho = 0.0, 1.0
            for t in range(len(rewards) - 1, -1, -1):
                g = rewards[t] + gamma * g
                # The target policy is deterministic: any other action has probability 0.
                rho *= 1.0 / greedy_prob if actions[t] == target[states[t]] else 0.0
                # The episode starts at `start`, so its first visit is t = 0.
                if t == 0 or (not first_visit and states[t] == world.start):
                    total[0] += 1.0
                    total[1] += rho
                    total[2] += rho * g

            states, _, rewards = rollout(world, lambda s: target[s], rng, limit)
            for t, g in enumerate(discounted_returns(rewards, gamma)):
                if t == 0 or (not first_visit and states[t] == world.start):
                    plain[0] += 1.0
                    plain[1] += g

        ordinary = [rg / n for n, _, rg in off]
        weighted = [rg / w if w > 0 else 0.0 for _, w, rg in off]
        on_policy = [g / n for n, g in on]
        yield Frame(
            t=episode,
            metrics={
                "rms_ordinary": _rms(ordinary, truth),
                "rms_weighted": _rms(weighted, truth),
                "rms_on_policy": _rms(on_policy, truth),
            },
            arrays={"ordinary": ordinary, "weighted": weighted, "on_policy": on_policy,
                    "truth": [truth]},
        )


def _rms(estimates: list[float], truth: float) -> float:
    return math.sqrt(sum((v - truth) ** 2 for v in estimates) / len(estimates))
