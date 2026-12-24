from __future__ import annotations

from conftest import Train


def test_learns_the_optimal_cliff_path(train: Train) -> None:
    last = train("q_learning", grid="cliff")[-1]
    # 11 moves along the edge plus one up and one down.
    assert len(last.arrays["path"]) == 14
    assert abs(last.metrics["start_value"] + 13.0) < 1e-6


def test_double_q_learning_also_solves_the_maze(train: Train) -> None:
    last = train("q_learning", grid="maze", double=True, gamma=0.98)[-1]
    assert last.arrays["path"][-1] == 55.0
