"""Decision Transformer (Chen et al., 2021): actions predicted from a desired return."""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np

from rl.core.frame import Frame, RunContext
from rl.core.policy import argmax
from rl.core.returns import discounted_returns
from rl.core.rng import Rng
from rl.envs.gridworld import GridWorld
from rl.nn.layers import MLP, uniform_param
from rl.nn.optim import Adam
from rl.nn.tensor import Tensor, concat
from rl.offline.common import (
    CROSSING,
    ROUTES,
    ROUTES_WITH_SHORTCUT,
    Walk,
    crossing_walks,
    decayed,
)

DEAD_END = -30.0  # extra reward for ending in the dead end; every move costs 1
RETURN_SCALE = 20.0
MAX_MOVES = 40
# Desired returns: the short way, the long way, and the dead end.
TARGETS = (-13.0, -19.0, -41.0)


@dataclass(frozen=True)
class Window:
    """Consecutive steps of one walk. While acting, `actions` is one shorter than `states`."""

    returns: Sequence[float]
    states: Sequence[int]
    actions: Sequence[int]
    first: int  # time step of the first entry


def returns_to_go(walk: Walk) -> list[float]:
    rewards = [-1.0] * len(walk.actions)
    if not walk.success:
        rewards[-1] += DEAD_END
    return discounted_returns(rewards, 1.0)


def stack_rows(parts: Sequence[Tensor]) -> Tensor:
    return concat([p.transpose() for p in parts]).transpose()


class Block:
    """Causal self-attention followed by a small MLP, both with a residual connection."""

    def __init__(self, width: int, rng: Rng) -> None:
        bound = math.sqrt(3.0 / width)
        self.q, self.k, self.v, self.out = (
            uniform_param(width, width, bound, rng) for _ in range(4)
        )
        self.mlp = MLP([width, 2 * width, width], rng)
        self.scale = 1.0 / math.sqrt(width)

    @property
    def params(self) -> list[Tensor]:
        return [self.q, self.k, self.v, self.out, *self.mlp.params]

    def __call__(self, x: Tensor, lengths: Sequence[int]) -> tuple[Tensor, np.ndarray]:
        """`x` holds the tokens of all windows below each other; attention stays inside one."""
        q, k, v = x.matmul(self.q), x.matmul(self.k), x.matmul(self.v)
        mixed, weights, at = [], np.zeros((0, 0)), 0
        for n in lengths:
            own = range(at, at + n)
            at += n
            scores = q.rows(own).matmul(k.rows(own).transpose()).mul(self.scale)
            # -1e9 above the diagonal: a token must not see the ones after it.
            attention = scores.add(Tensor(np.triu(np.full((n, n), -1e9), 1))).softmax()
            mixed.append(attention.matmul(v.rows(own)))
            weights = attention.data
        x = x.add(stack_rows(mixed).matmul(self.out))
        return x.add(self.mlp(x)), weights


class DecisionTransformer:
    def __init__(self, n_states: int, width: int, layers: int, rng: Rng) -> None:
        self.n_states = n_states
        bound = math.sqrt(3.0 / width)
        self.embed_return = uniform_param(1, width, bound, rng)
        self.embed_state = uniform_param(n_states, width, bound, rng)
        self.embed_action = uniform_param(4, width, bound, rng)
        self.embed_time = uniform_param(MAX_MOVES, width, bound, rng)
        self.blocks = [Block(width, rng) for _ in range(layers)]
        self.head = MLP([width, 4], rng)

    @property
    def params(self) -> list[Tensor]:
        tables = [self.embed_return, self.embed_state, self.embed_action, self.embed_time]
        return tables + [p for b in self.blocks for p in b.params] + self.head.params

    def __call__(self, windows: Sequence[Window]) -> tuple[Tensor, np.ndarray]:
        """Action logits for every state token, and the last block's attention weights."""
        returns = [[r / RETURN_SCALE] for w in windows for r in w.returns]
        states = [s for w in windows for s in w.states]
        times = [min(w.first + i, MAX_MOVES - 1) for w in windows for i in range(len(w.states))]
        # A missing last action gets the embedding of action 0; the token is dropped below.
        actions = [a for w in windows for a in [*w.actions, 0][: len(w.states)]]
        n = len(states)
        time = self.embed_time.rows(times)
        by_kind = stack_rows([
            Tensor(np.array(returns)).matmul(self.embed_return).add(time),
            self.embed_state.rows(states).add(time),
            self.embed_action.rows(actions).add(time),
        ])

        order: list[int] = []  # R, s, a, R, s, a, ... window by window
        lengths: list[int] = []
        state_tokens: list[int] = []
        at = 0
        for w in windows:
            size = len(w.states) + len(w.actions) + len(w.returns)
            tokens = [kind * n + at + i for i in range(len(w.states)) for kind in range(3)][:size]
            state_tokens += range(len(order) + 1, len(order) + size, 3)
            order += tokens
            lengths.append(size)
            at += len(w.states)
        x, weights = by_kind.rows(order), np.zeros((0, 0))
        for block in self.blocks:
            x, weights = block(x, lengths)
        return self.head(x.rows(state_tokens)), weights


def act_with_target(
    model: DecisionTransformer, world: GridWorld, target: float, context: int, condition: bool
) -> tuple[list[int], np.ndarray]:
    """Ask for `target`, follow the most likely moves, and lower the target by every reward."""
    states, actions, returns = [world.start], list[int](), [target if condition else 0.0]
    weights = np.zeros((0, 0))
    while len(actions) < MAX_MOVES and not world.is_terminal(states[-1]):
        first = max(0, len(states) - context)
        logits, weights = model([Window(returns[first:], states[first:], actions[first:], first)])
        a = argmax(logits.data[-1].tolist())
        states.append(world.outcomes(states[-1], a)[0].state)
        actions.append(a)
        returns.append(returns[-1] + (1.0 if condition else 0.0))
    return states, weights


def run(ctx: RunContext) -> Iterator[Frame]:
    p, rng = ctx.params, ctx.rng()
    world = GridWorld(CROSSING)
    routes = ROUTES_WITH_SHORTCUT if p.b("shortcut") else ROUTES
    walks = crossing_walks(rng, p.f("noise"), p.i("episodes"), routes)
    context, condition = p.i("context"), p.b("condition")
    togo = [returns_to_go(w) if condition else [0.0] * len(w.actions) for w in walks]
    model = DecisionTransformer(world.n_states, p.i("width"), p.i("layers"), rng)
    opt = Adam(model.params, p.f("lr"), max_norm=1.0)

    for step in range(1, p.i("updates") + 1):
        windows = []
        for _ in range(p.i("batch")):
            k = rng.integer(len(walks))
            end = 1 + rng.integer(len(walks[k].actions))
            first = max(0, end - context)
            states, actions = walks[k].states[first:end], walks[k].actions[first:end]
            windows.append(Window(togo[k][first:end], states, actions, first))
        logits, _ = model(windows)
        loss = logits.log_softmax().gather([a for w in windows for a in w.actions]).mean().neg()
        opt.lr = decayed(p.f("lr"), step, p.i("updates"))
        opt.step(loss)

        if step % p.i("eval_every") == 0:
            metrics = {"loss": loss.item()}
            arrays: dict[str, list[float]] = {}
            for name, target in zip(("short", "long", "dead"), TARGETS, strict=True):
                path, weights = act_with_target(model, world, target, context, condition)
                achieved = -float(len(path) - 1)
                if world.cells[path[-1]] == "X":
                    achieved += DEAD_END
                metrics[f"return_{name}"] = achieved
                arrays[f"path_{name}"] = [float(s) for s in path]
                arrays[f"attention_{name}"] = [float(x) for x in weights[-1]]
            yield Frame(t=step, metrics=metrics, arrays=arrays)
