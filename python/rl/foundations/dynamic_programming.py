"""Value iteration, Gauss-Seidel value iteration, modified policy iteration, policy iteration.

All four alternate greedy sweeps and evaluation sweeps. They differ in how many evaluation
sweeps follow a greedy one, and in whether a sweep reads values it has just written.
"""

from __future__ import annotations

import math
from collections.abc import Iterator

from rl.core.frame import Frame, RunContext
from rl.foundations.common import (
    decided,
    evaluate_exactly,
    greedy_action,
    greedy_policy,
    make_model,
    max_distance,
    one_hot,
    solve_optimal,
)

# Smaller distances are drawn at this level, because log 0 does not exist.
FLOOR = 1e-6


def run(ctx: RunContext) -> Iterator[Frame]:
    p, model = ctx.params, make_model(ctx)
    method, tol, gamma = p.s("method"), p.f("tol"), model.gamma
    in_place = method == "gauss_seidel"
    order = model.states[::-1] if in_place and p.b("reverse") else model.states
    limit = {"modified": p.i("eval_sweeps"), "policy_iteration": p.i("max_sweeps")}.get(method, 0)
    best, _ = solve_optimal(model)

    v = [0.0] * model.n_states
    actions = [0] * model.n_states
    sweeps = improvements = backups = 0

    def greedy_sweep() -> tuple[float, bool]:
        """v = T v. Returns the largest change and whether the policy stayed the same."""
        nonlocal v, backups, sweeps, improvements
        new = v if in_place else list(v)
        change, stable = 0.0, True
        for s in order:
            q = [model.backup(v, s, a) for a in range(model.n_actions)]
            a = greedy_action(q, actions[s])
            stable = stable and a == actions[s]
            actions[s] = a
            change = max(change, abs(q[a] - v[s]))
            new[s] = q[a]
            backups += model.n_actions
        v = new
        sweeps += 1
        improvements += 1
        return change, stable

    def evaluation_sweep() -> float:
        """v = T_pi v for the current policy, one backup per state."""
        nonlocal v, backups, sweeps
        new = list(v)
        for s in order:
            new[s] = model.backup(v, s, actions[s])
            backups += 1
        change = max_distance(model, new, v)
        v = new
        sweeps += 1
        return change

    def frame() -> Frame:
        error = max_distance(model, v, best)
        # The policy a robot would run if planning stopped here.
        policy = greedy_policy(model, v, actions)
        loss = max_distance(model, evaluate_exactly(model, one_hot(model, policy)), best)
        bound = 2.0 * gamma * error / (1.0 - gamma)
        return Frame(
            t=backups,
            metrics={
                "log_error": math.log10(max(error, FLOOR)),
                "log_loss": math.log10(max(loss, FLOOR)),
                "log_bound": math.log10(max(bound, FLOOR)),
                "sweeps": float(sweeps),
                "improvements": float(improvements),
                "start_value": v[model.start],
            },
            arrays={"v": list(v), "arrows": decided(model, policy), "best": list(best)},
        )

    yield frame()
    while sweeps < p.i("max_sweeps"):
        change, stable = greedy_sweep()
        yield frame()
        # Policy iteration has just evaluated the old policy. If the greedy step keeps every
        # action, that policy is greedy for its own values and therefore optimal.
        if (method == "policy_iteration" and stable and improvements > 1) or change <= tol:
            return
        for _ in range(limit):
            change = evaluation_sweep()
            yield frame()
            if change <= tol:
                break
