"""Dyna-Q and Dyna-Q+ (Sutton, 1990) and prioritized sweeping (Moore & Atkeson, 1993).

All follow the tabular versions in Sutton & Barto (2018), chapter 8, for deterministic
environments: the model stores the last observed outcome of each state-action pair.
"""

from __future__ import annotations

import math
from collections.abc import Iterator

from rl.core.frame import Frame, RunContext
from rl.core.policy import argmax, epsilon_greedy
from rl.core.rng import Rng
from rl.envs.changing_maze import ChangingMaze
from rl.envs.gridworld import GridWorld
from rl.tabular.common import flatten, greedy_path, make_grid

Transition = tuple[float, int, bool]  # reward, next state, terminated


class Dyna:
    def __init__(self, ctx: RunContext, world: GridWorld, rng: Rng, kappa: float = 0.0) -> None:
        p = ctx.params
        self.alpha, self.gamma, self.epsilon = p.f("alpha"), p.f("gamma"), p.f("epsilon")
        self.planning, self.theta, self.kappa = p.i("planning"), p.f("theta"), kappa
        self.prioritized = p.b("prioritized")
        self.rng = rng
        self.n_actions = world.n_actions
        self.q = [[0.0] * world.n_actions for _ in range(world.n_states)]
        self.model: list[dict[int, Transition]] = [{} for _ in range(world.n_states)]
        self.known: list[int] = []  # states with at least one modelled action, oldest first
        self.time = 0
        self.last_try = [[0] * world.n_actions for _ in range(world.n_states)]
        self.priority = [0.0] * (world.n_states * world.n_actions)
        self.predecessors: list[set[int]] = [set() for _ in range(world.n_states)]
        self.updates = 0

    def act(self, s: int) -> int:
        return epsilon_greedy(self.q[s], self.epsilon, self.rng)

    def learn(self, s: int, a: int, r: float, s2: int, terminated: bool) -> None:
        self.time += 1
        self.last_try[s][a] = self.time
        if not self.model[s]:
            self.known.append(s)
        if a in self.model[s]:
            self.predecessors[self.model[s][a][1]].discard(s * self.n_actions + a)
        self.model[s][a] = (r, s2, terminated)
        self.predecessors[s2].add(s * self.n_actions + a)
        if self.prioritized:
            self._sweep(s, a)
        else:
            self._update(s, a, r, s2, terminated)
            for _ in range(self.planning):
                self._plan_step()

    def _error(self, s: int, a: int, r: float, s2: int, terminated: bool) -> float:
        return r + (0.0 if terminated else self.gamma * max(self.q[s2])) - self.q[s][a]

    def _update(self, s: int, a: int, r: float, s2: int, terminated: bool) -> None:
        self.q[s][a] += self.alpha * self._error(s, a, r, s2, terminated)
        self.updates += 1

    def _plan_step(self) -> None:
        s = self.known[self.rng.integer(len(self.known))]
        if self.kappa == 0.0:
            tried = sorted(self.model[s])
            a = tried[self.rng.integer(len(tried))]
            self._update(s, a, *self.model[s][a])
            return
        # Dyna-Q+ also simulates actions it has never tried. Until it knows better, it
        # assumes that they change nothing, so only the bonus makes them attractive.
        a = self.rng.integer(self.n_actions)
        r, s2, terminated = self.model[s].get(a, (0.0, s, False))
        bonus = self.kappa * math.sqrt(self.time - self.last_try[s][a])
        self._update(s, a, r + bonus, s2, terminated)

    def _sweep(self, s: int, a: int) -> None:
        self._push(s * self.n_actions + a)
        # One update stands in for the direct one, so the budget equals that of Dyna-Q.
        for _ in range(self.planning + 1):
            pair = argmax(self.priority)
            if self.priority[pair] == 0.0:
                return
            self.priority[pair] = 0.0
            s, a = divmod(pair, self.n_actions)
            self._update(s, a, *self.model[s][a])
            for before in sorted(self.predecessors[s]):
                self._push(before)

    def _push(self, pair: int) -> None:
        s, a = divmod(pair, self.n_actions)
        size = abs(self._error(s, a, *self.model[s][a]))
        if size > self.theta:
            self.priority[pair] = max(self.priority[pair], size)


def run(ctx: RunContext) -> Iterator[Frame]:
    yield from _fixed(ctx) if ctx.params.s("task") == "fixed" else _changing(ctx)


def _fixed(ctx: RunContext) -> Iterator[Frame]:
    p, rng, world = ctx.params, ctx.rng(), make_grid(ctx)
    agent = Dyna(ctx, world, rng)
    for episode in range(1, p.i("episodes") + 1):
        s = world.reset()
        ret, steps = 0.0, 0
        for _ in range(p.i("max_steps")):
            a = agent.act(s)
            s2, r, terminated = world.step(a, rng)
            agent.learn(s, a, r, s2, terminated)
            ret += r
            steps += 1
            s = s2
            if terminated:
                break
        yield Frame(
            t=episode,
            metrics={"return": ret, "steps": float(steps), "updates": float(agent.updates)},
            arrays={"q": flatten(agent.q), "path": greedy_path(world, agent.q)},
        )


def _changing(ctx: RunContext) -> Iterator[Frame]:
    """Dyna-Q and Dyna-Q+ side by side, each averaged over independent runs."""
    p, rng = ctx.params, ctx.rng()
    task, runs = p.s("task"), p.i("runs")
    kappas = {"dyna_q": 0.0, "dyna_q_plus": p.f("kappa")}
    pairs = {}
    for name, kappa in kappas.items():
        mazes = [ChangingMaze(task) for _ in range(runs)]
        pairs[name] = [(m, Dyna(ctx, m.world, rng, kappa)) for m in mazes]
    states = {name: [m.reset() for m, _ in group] for name, group in pairs.items()}
    total = dict.fromkeys(kappas, 0.0)

    for t in range(1, p.i("steps") + 1):
        for name, group in pairs.items():
            for k, (maze, agent) in enumerate(group):
                s = states[name][k]
                a = agent.act(s)
                s2, r, terminated = maze.step(a, rng)
                agent.learn(s, a, r, s2, terminated)
                total[name] += r
                states[name][k] = maze.reset() if terminated else s2
        if t % p.i("report_every") == 0:
            world = pairs["dyna_q"][0][0].world
            arrays = {
                f"path_{name}": greedy_path(world, group[0][1].q) for name, group in pairs.items()
            }
            arrays["walls"] = [1.0 if world.is_wall(s) else 0.0 for s in range(world.n_states)]
            yield Frame(
                t=t,
                metrics={f"reward_{name}": v / runs for name, v in total.items()},
                arrays=arrays,
            )
