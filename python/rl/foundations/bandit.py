"""Bernoulli bandits: epsilon-greedy, optimistic values, UCB1, Thompson sampling, gradient bandit.

All five agents play the same arms, each in many independent runs. The curves average over
the runs and the scene shows the first run.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from typing import Protocol

from rl.core.frame import Frame, RunContext
from rl.core.params import Params
from rl.core.policy import argmax, epsilon_greedy
from rl.core.rng import Rng

BEST_MEAN = 0.7
WORST_MEAN = 0.15


class Agent(Protocol):
    def select(self, rng: Rng) -> int: ...

    def update(self, a: int, r: float) -> None: ...

    def view(self) -> tuple[list[float], list[float], list[float]]:
        """What the scene draws per arm: bar height, lower and upper end of the interval."""


class ValueGreedy:
    """Epsilon-greedy on running estimates. `step` 0 means the sample average."""

    def __init__(self, k: int, epsilon: float, q0: float, step: float) -> None:
        self.epsilon, self.step = epsilon, step
        self.q = [q0] * k
        self.n = [0] * k

    def select(self, rng: Rng) -> int:
        return epsilon_greedy(self.q, self.epsilon, rng)

    def update(self, a: int, r: float) -> None:
        self.n[a] += 1
        self.q[a] += (self.step or 1.0 / self.n[a]) * (r - self.q[a])

    def view(self) -> tuple[list[float], list[float], list[float]]:
        return list(self.q), list(self.q), list(self.q)


class UCB1:
    def __init__(self, k: int, rho: float) -> None:
        self.rho = rho
        self.q = [0.0] * k
        self.n = [0] * k
        self.t = 0

    def _index(self) -> list[float]:
        # An arm without data has an infinite bound, so every arm is pulled once first.
        return [
            q + math.sqrt(self.rho * math.log(self.t) / n) if n else math.inf
            for q, n in zip(self.q, self.n, strict=True)
        ]

    def select(self, rng: Rng) -> int:
        return argmax(self._index(), rng)

    def update(self, a: int, r: float) -> None:
        self.t += 1
        self.n[a] += 1
        self.q[a] += (r - self.q[a]) / self.n[a]

    def view(self) -> tuple[list[float], list[float], list[float]]:
        return list(self.q), list(self.q), self._index()


def sample_gamma(shape: int, rng: Rng) -> float:
    """Gamma(shape, 1) for shape >= 1, by rejection (Marsaglia & Tsang, 2000)."""
    d = shape - 1.0 / 3.0
    c = 1.0 / math.sqrt(9.0 * d)
    while True:
        x = rng.gaussian()
        v = (1.0 + c * x) ** 3
        # 1 - u lies in (0, 1], where the logarithm is finite.
        u = 1.0 - rng.uniform()
        if v > 0.0 and math.log(u) < 0.5 * x * x + d - d * v + d * math.log(v):
            return d * v


def sample_beta(a: int, b: int, rng: Rng) -> float:
    x = sample_gamma(a, rng)
    return x / (x + sample_gamma(b, rng))


class Thompson:
    """Beta(1, 1) prior on every success probability."""

    def __init__(self, k: int) -> None:
        self.wins = [1] * k
        self.losses = [1] * k

    def select(self, rng: Rng) -> int:
        return argmax([sample_beta(a, b, rng) for a, b in zip(self.wins, self.losses, strict=True)])

    def update(self, a: int, r: float) -> None:
        if r > 0.0:
            self.wins[a] += 1
        else:
            self.losses[a] += 1

    def view(self) -> tuple[list[float], list[float], list[float]]:
        mean, low, high = [], [], []
        for a, b in zip(self.wins, self.losses, strict=True):
            m = a / (a + b)
            sd = math.sqrt(m * (1.0 - m) / (a + b + 1))
            mean.append(m)
            low.append(max(0.0, m - 2.0 * sd))
            high.append(min(1.0, m + 2.0 * sd))
        return mean, low, high


class GradientBandit:
    """Stochastic gradient ascent on the expected reward of a softmax policy."""

    def __init__(self, k: int, step: float, baseline: bool) -> None:
        self.step, self.baseline = step, baseline
        self.h = [0.0] * k
        self.pi = [1.0 / k] * k
        self.mean = 0.0
        self.t = 0

    def select(self, rng: Rng) -> int:
        return rng.categorical(self.pi)

    def update(self, a: int, r: float) -> None:
        # The baseline holds earlier rewards only, so it does not depend on the action taken now.
        advantage = r - self.mean if self.baseline else r
        for i, p in enumerate(self.pi):
            self.h[i] += self.step * advantage * ((1.0 if i == a else 0.0) - p)
        self.t += 1
        self.mean += (r - self.mean) / self.t
        top = max(self.h)
        weights = [math.exp(h - top) for h in self.h]
        total = sum(weights)
        self.pi = [w / total for w in weights]

    def view(self) -> tuple[list[float], list[float], list[float]]:
        return list(self.pi), list(self.pi), list(self.pi)


def make_agents(p: Params) -> dict[str, Callable[[], Agent]]:
    k = p.i("arms")
    return {
        "epsilon_greedy": lambda: ValueGreedy(k, p.f("epsilon"), 0.0, 0.0),
        "optimistic": lambda: ValueGreedy(k, 0.0, p.f("q0"), p.f("optimistic_step")),
        "ucb1": lambda: UCB1(k, p.f("rho")),
        "thompson": lambda: Thompson(k),
        "gradient": lambda: GradientBandit(k, p.f("gradient_step"), p.b("baseline")),
    }


def draw_means(k: int, gap: float, rng: Rng) -> list[float]:
    """One best arm, one arm exactly `gap` below it, the others further down, shuffled."""
    second = BEST_MEAN - gap
    means = [BEST_MEAN, second]
    means += [rng.uniform(min(WORST_MEAN, second), second) for _ in range(k - 2)]
    return [means[i] for i in rng.permutation(k)]


def bernoulli_kl(p: float, q: float) -> float:
    """Relative entropy kl(p, q) between two coins with success probabilities in (0, 1)."""
    return p * math.log(p / q) + (1.0 - p) * math.log((1.0 - p) / (1.0 - q))


def lai_robbins_constant(means: list[float]) -> float:
    best = max(means)
    return sum((best - m) / bernoulli_kl(m, best) for m in means if m < best)


def run(ctx: RunContext) -> Iterator[Frame]:
    p, master = ctx.params, ctx.rng()
    runs, k = p.i("runs"), p.i("arms")
    means = draw_means(k, p.f("gap"), master)
    best = max(means)
    constant = lai_robbins_constant(means)

    makers = make_agents(p)
    # Every run owns its generator. Changing one agent then leaves the curves of the others alone.
    lanes = {
        name: [(make(), Rng(master.next_u32())) for _ in range(runs)]
        for name, make in makers.items()
    }
    pulls = {name: [0] * k for name in makers}  # summed over the runs
    first_pulls = {name: [0] * k for name in makers}  # in the run that the scene shows

    every = p.i("frame_every")
    for t in range(every, p.i("steps") + 1, every):
        metrics: dict[str, float] = {"lai_robbins": constant * math.log(t)}
        for name, lane in lanes.items():
            optimal = 0
            for i, (agent, rng) in enumerate(lane):
                for _ in range(every):
                    a = agent.select(rng)
                    agent.update(a, 1.0 if rng.uniform() < means[a] else 0.0)
                    pulls[name][a] += 1
                    optimal += means[a] == best
                    if i == 0:
                        first_pulls[name][a] += 1
            # Regret counts means, not sampled rewards, which removes the noise of the coins.
            regret = sum((best - m) * n for m, n in zip(means, pulls[name], strict=True)) / runs
            metrics[f"regret_{name}"] = regret
            metrics[f"optimal_{name}"] = optimal / (runs * every)

        views = [lane[0][0].view() for lane in lanes.values()]
        yield Frame(
            t=t,
            metrics=metrics,
            arrays={
                "means": list(means),
                "height": [x for v in views for x in v[0]],
                "low": [x for v in views for x in v[1]],
                "high": [x for v in views for x in v[2]],
                "pulls": [float(n) for name in makers for n in first_pulls[name]],
            },
        )
