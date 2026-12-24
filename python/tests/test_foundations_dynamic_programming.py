from __future__ import annotations

import pytest
from conftest import Train

from rl.core.frame import Frame

METHODS = ["value_iteration", "gauss_seidel", "modified", "policy_iteration"]


def policy_ready(frames: list[Frame]) -> int:
    """Index of the frame after which the greedy policy stays optimal."""
    late = [i for i, f in enumerate(frames) if f.metrics["log_loss"] > -6.0]
    return late[-1] + 1 if late else 0


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("grid", ["classic", "maze", "cliff"])
def test_every_method_finds_the_optimal_values(train: Train, method: str, grid: str) -> None:
    frames = train("dynamic_programming", method=method, grid=grid)
    last = frames[-1]
    assert last.arrays["v"] == pytest.approx(last.arrays["best"], abs=1e-4)
    assert last.metrics["log_loss"] == -6.0
    assert frames[0].metrics["log_error"] > last.metrics["log_error"] + 3
    assert all(f.metrics["log_loss"] <= f.metrics["log_bound"] + 1e-9 for f in frames)


def test_modified_without_evaluation_is_value_iteration(train: Train) -> None:
    a = train("dynamic_programming", method="modified", eval_sweeps=0)
    b = train("dynamic_programming", method="value_iteration")
    assert [f.arrays["v"] for f in a] == [f.arrays["v"] for f in b]


def test_backups_and_sweeps(train: Train) -> None:
    runs = {m: train("dynamic_programming", method=m)[-1] for m in METHODS}
    vi, mpi, pi = (runs[m] for m in ("value_iteration", "modified", "policy_iteration"))
    n = 35  # free cells of the maze, the goal excluded
    assert vi.t == 4 * n * vi.metrics["sweeps"]
    evaluations = mpi.metrics["sweeps"] - mpi.metrics["improvements"]
    assert mpi.t == 4 * n * mpi.metrics["improvements"] + n * evaluations
    # More sweeps than value iteration, but cheaper ones.
    assert mpi.metrics["sweeps"] > vi.metrics["sweeps"] and mpi.t < vi.t
    assert pi.metrics["improvements"] < vi.metrics["improvements"]
    assert runs["gauss_seidel"].t < vi.t


def test_sweep_order_matters_in_place(train: Train) -> None:
    kw = {"method": "gauss_seidel", "grid": "open", "slip": 0.0}
    forward = train("dynamic_programming", **kw)[-1].metrics["sweeps"]
    # The goal is the last state, so the reverse order carries its value across in one sweep.
    assert train("dynamic_programming", reverse=True, **kw)[-1].metrics["sweeps"] < forward


def test_policy_is_optimal_before_the_values_are(train: Train) -> None:
    frames = train("dynamic_programming")
    ready = policy_ready(frames)
    assert ready < 0.6 * len(frames)
    assert frames[ready].metrics["log_error"] > -2


def test_sweep_limit(train: Train) -> None:
    assert train("dynamic_programming", max_sweeps=4)[-1].metrics["sweeps"] == 4
