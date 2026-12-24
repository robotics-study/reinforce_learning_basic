"""Temporal-difference prediction: n-step TD, lambda-return, TD(lambda), true online TD(lambda).

TD(lambda): Sutton (1988). True online TD(lambda): van Seijen & Sutton (2014).
Tables have an entry for both terminal states. It is never updated and stays 0, so a
bootstrap from a terminal state adds nothing.
"""

from __future__ import annotations

import math
from collections.abc import Iterator

from rl.core.frame import Frame, RunContext
from rl.core.returns import discounted_returns
from rl.envs.random_walk import RandomWalk


def n_step(
    v: list[float], states: list[int], rewards: list[float], alpha: float, gamma: float, n: int
) -> None:
    """The update of S_t needs R_{t+n}, so it happens n - 1 steps late, always in order of t."""
    end = len(rewards)
    for t in range(end):
        stop = min(t + n, end)
        g = gamma ** (stop - t) * v[states[stop]]
        for k in range(t, stop):
            g += gamma ** (k - t) * rewards[k]
        v[states[t]] += alpha * (g - v[states[t]])


def lambda_return(
    v: list[float], states: list[int], rewards: list[float], alpha: float, gamma: float, lam: float
) -> None:
    """Forward view. It needs the whole episode, and all targets use the values before it."""
    old = list(v)
    g = 0.0
    for t in range(len(rewards) - 1, -1, -1):
        g = rewards[t] + gamma * ((1.0 - lam) * old[states[t + 1]] + lam * g)
        v[states[t]] += alpha * (g - old[states[t]])


def td_lambda(
    v: list[float], states: list[int], rewards: list[float], alpha: float, gamma: float, lam: float,
    offline: bool,
) -> list[float]:
    """Backward view with an accumulating trace, which is returned for drawing."""
    z = [0.0] * len(v)
    source = list(v) if offline else v
    for t, r in enumerate(rewards):
        delta = r + gamma * source[states[t + 1]] - source[states[t]]
        z = [gamma * lam * e for e in z]
        z[states[t]] += 1.0
        for s, e in enumerate(z):
            v[s] += alpha * delta * e
    return z


def true_online(
    v: list[float], states: list[int], rewards: list[float], alpha: float, gamma: float, lam: float
) -> list[float]:
    """The dutch trace and two correction terms reproduce the online forward view exactly."""
    z = [0.0] * len(v)
    old = 0.0
    for t, r in enumerate(rewards):
        s = states[t]
        value, nxt = v[s], v[states[t + 1]]
        delta = r + gamma * nxt - value
        z = [gamma * lam * e for e in z]
        z[s] += 1.0 - alpha * z[s]
        for i, e in enumerate(z):
            v[i] += alpha * (delta + value - old) * e
        v[s] -= alpha * (value - old)
        old = nxt
    return z


def run(ctx: RunContext) -> Iterator[Frame]:
    yield from _online(ctx) if ctx.params.s("task") == "online" else _batch(ctx)


def _online(ctx: RunContext) -> Iterator[Frame]:
    p, rng = ctx.params, ctx.rng()
    walk = RandomWalk(p.i("states"))
    method, alpha, gamma, lam = p.s("method"), p.f("alpha"), p.f("gamma"), p.f("lam")
    truth = walk.true_values()
    tables = [[0.0] * len(truth) for _ in range(p.i("runs"))]

    for episode in range(1, p.i("episodes") + 1):
        trace = [0.0] * len(truth)
        for k, v in enumerate(tables):
            # Actions do not depend on v, so a seed gives every method the same episodes.
            states, rewards = walk.episode(rng)
            z = [0.0] * len(truth)
            if method == "n_step":
                n_step(v, states, rewards, alpha, gamma, p.i("n"))
            elif method == "lambda_return":
                lambda_return(v, states, rewards, alpha, gamma, lam)
            elif method == "td_lambda":
                z = td_lambda(v, states, rewards, alpha, gamma, lam, p.b("offline"))
            else:
                z = true_online(v, states, rewards, alpha, gamma, lam)
            if k == 0:
                trace = z
        yield Frame(
            t=episode,
            metrics={"rms": sum(_rms(v, truth) for v in tables) / len(tables)},
            arrays={"v": list(tables[0]), "truth": truth, "trace": trace},
        )


def _batch(ctx: RunContext) -> Iterator[Frame]:
    """Values that TD(0) and Monte Carlo reach when all episodes so far are replayed forever."""
    p, rng = ctx.params, ctx.rng()
    walk = RandomWalk(p.i("states"))
    gamma, runs = p.f("gamma"), p.i("runs")
    truth = walk.true_values()
    size = len(truth)
    td = [[0.0] * size for _ in range(runs)]
    mc = [[0.0] * size for _ in range(runs)]
    # counts[run][s] = [times the walk went left from s, times it went right]
    counts = [[[0, 0] for _ in range(size)] for _ in range(runs)]
    sums = [[0.0] * size for _ in range(runs)]

    for episode in range(1, p.i("episodes") + 1):
        for k in range(runs):
            states, rewards = walk.episode(rng)
            for t, g in enumerate(discounted_returns(rewards, gamma)):
                counts[k][states[t]][1 if states[t + 1] > states[t] else 0] += 1
                sums[k][states[t]] += g
            for s in range(1, walk.n + 1):
                visits = counts[k][s][0] + counts[k][s][1]
                mc[k][s] = sums[k][s] / visits if visits else 0.0
            batch_td(td[k], counts[k], gamma)
        yield Frame(
            t=episode,
            metrics={
                "rms_td": sum(_rms(v, truth) for v in td) / runs,
                "rms_mc": sum(_rms(v, truth) for v in mc) / runs,
            },
            arrays={"v": list(td[0]), "v_mc": list(mc[0]), "truth": truth},
        )


def batch_td(v: list[float], counts: list[list[int]], gamma: float, tol: float = 1e-8) -> None:
    """Repeat the summed TD(0) update over the batch until it stops changing.

    The sum over transitions only depends on how often each one occurred, so a sweep costs
    O(states) however many episodes have been collected.
    """
    n = len(v) - 2
    step = 1.0 / max(left + right for left, right in counts)
    change = 1.0
    while change > tol:
        total = [0.0] * len(v)
        for s in range(1, n + 1):
            left, right = counts[s]
            total[s] = left * ((-1.0 if s == 1 else 0.0) + gamma * v[s - 1] - v[s])
            total[s] += right * ((1.0 if s == n else 0.0) + gamma * v[s + 1] - v[s])
        change = max(abs(d) for d in total) * step
        for s, d in enumerate(total):
            v[s] += step * d


def _rms(v: list[float], truth: list[float]) -> float:
    n = len(truth) - 2
    return math.sqrt(sum((v[s] - truth[s]) ** 2 for s in range(1, n + 1)) / n)
