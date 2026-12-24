from __future__ import annotations

import pytest
from conftest import Train

from rl.core.frame import RunContext
from rl.core.params import load_config, resolve
from rl.envs.gridworld import GridSpec
from rl.foundations.common import (
    evaluate_exactly,
    greedy_action,
    make_model,
    max_distance,
    one_hot,
    solve_optimal,
)
from rl.foundations.mdp import run


def context(grid: GridSpec | None = None, **overrides: object) -> RunContext:
    return RunContext(resolve(load_config("foundations", "mdp"), overrides), grid=grid)


def test_corridor_values_by_hand() -> None:
    corridor = GridSpec(rows=("S..G",), step_reward=0.0, goal_reward=1.0)
    ctx = context(corridor, policy="right", gamma=0.5, slip=0.0)
    last = list(run(ctx))[-1]
    assert last.arrays["exact"] == pytest.approx([0.25, 0.5, 1.0, 0.0])
    assert last.arrays["v"] == pytest.approx([0.25, 0.5, 1.0, 0.0])


def test_exact_values_satisfy_the_bellman_equation() -> None:
    model = make_model(context())
    policy = [[0.1, 0.2, 0.3, 0.4]] * model.n_states
    v = evaluate_exactly(model, policy)
    for s in model.states:
        backup = sum(pi * model.backup(v, s, a) for a, pi in enumerate(policy[s]))
        assert v[s] == pytest.approx(backup)


def test_optimal_policy_is_greedy_for_its_own_values_and_beats_every_one_state_change() -> None:
    model = make_model(context())
    v, actions = solve_optimal(model)
    for s in model.states:
        assert v[s] == pytest.approx(max(model.backup(v, s, a) for a in range(4)))
        for a in range(4):
            other = list(actions)
            other[s] = a
            u = evaluate_exactly(model, one_hot(model, other))
            assert all(u[x] <= v[x] + 1e-9 for x in model.states)


def test_ties_keep_the_current_action() -> None:
    assert greedy_action([1.0, 1.0 + 1e-12, 0.0], 0) == 0
    assert greedy_action([1.0, 1.1, 1.1], 0) == 1


@pytest.mark.parametrize("policy", ["uniform", "right", "optimal"])
def test_sweeps_converge_within_the_bound(train: Train, policy: str) -> None:
    frames = train("mdp", policy=policy, epsilon=0.1)
    assert frames[0].metrics["error"] > 0.1
    assert frames[-1].metrics["error"] < 1e-5
    # Both logarithms stop at -12, so rounding noise cannot break the comparison.
    assert all(f.metrics["log_error"] <= f.metrics["log_bound"] + 1e-9 for f in frames)


def test_mixing_in_random_actions_lowers_the_value(train: Train) -> None:
    starts = [
        train("mdp", frames=1, policy="optimal", epsilon=e)[0].metrics["exact_start"]
        for e in (0.0, 0.2, 0.5, 1.0)
    ]
    assert starts == sorted(starts, reverse=True)
    uniform = train("mdp", frames=1, policy="uniform")[0].metrics["exact_start"]
    assert starts[-1] == pytest.approx(uniform)


def test_sweep_limit(train: Train) -> None:
    assert train("mdp", max_sweeps=3)[-1].t == 3


def test_start_cut_off_from_the_goal_still_has_a_value() -> None:
    sealed = GridSpec(rows=("S#G", ".#."), step_reward=-1.0)
    model = make_model(context(sealed, gamma=0.9))
    v, _ = solve_optimal(model)
    # Walking forever costs 1 / (1 - gamma).
    assert v[model.start] == pytest.approx(-10.0)
    assert max_distance(model, v, v) == 0.0
