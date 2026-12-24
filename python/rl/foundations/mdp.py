"""Iterative evaluation of a fixed policy, measured against the exact linear solution."""

from __future__ import annotations

import math
from collections.abc import Iterator

from rl.core.frame import Frame, RunContext
from rl.foundations.common import (
    Model,
    decided,
    evaluate_exactly,
    make_model,
    max_distance,
    solve_optimal,
)

RIGHT = 1
# The logarithm needs a floor once the error reaches zero.
FLOOR = 1e-12


def make_policy(model: Model, name: str, epsilon: float) -> tuple[list[list[float]], list[float]]:
    """Probabilities pi(a | s), and the main action per cell for drawing (-1 for none)."""
    k = model.n_actions
    if name == "uniform":
        return [[1.0 / k] * k for _ in range(model.n_states)], [-1.0] * model.n_states
    actions = [RIGHT] * model.n_states if name == "right" else solve_optimal(model)[1]
    policy = [
        [epsilon / k + (1.0 - epsilon if a == main else 0.0) for a in range(k)] for main in actions
    ]
    return policy, decided(model, actions)


def run(ctx: RunContext) -> Iterator[Frame]:
    p, model = ctx.params, make_model(ctx)
    policy, arrows = make_policy(model, p.s("policy"), p.f("epsilon"))
    exact = evaluate_exactly(model, policy)
    v = [0.0] * model.n_states
    first_error = max_distance(model, v, exact)

    def frame(sweep: int) -> Frame:
        error = max_distance(model, v, exact)
        bound = model.gamma**sweep * first_error
        return Frame(
            t=sweep,
            metrics={
                "log_error": math.log10(max(error, FLOOR)),
                "log_bound": math.log10(max(bound, FLOOR)),
                "error": error,
                "start_value": v[model.start],
                "exact_start": exact[model.start],
            },
            arrays={"v": list(v), "exact": list(exact), "arrows": arrows},
        )

    yield frame(0)
    for sweep in range(1, p.i("max_sweeps") + 1):
        new = list(v)
        for s in model.states:
            # Only the old vector is read, so the result does not depend on the order of the states.
            new[s] = sum(
                pi * model.backup(v, s, a) for a, pi in enumerate(policy[s]) if pi > 0.0
            )
        change = max_distance(model, new, v)
        v = new
        yield frame(sweep)
        if change <= p.f("tol"):
            return
