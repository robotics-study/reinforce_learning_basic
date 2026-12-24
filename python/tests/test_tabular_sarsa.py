from __future__ import annotations

import pytest
from conftest import Train

from rl.tabular.common import policy_probs
from rl.tabular.sarsa import bootstrap


def late(frames: list, name: str) -> float:  # type: ignore[type-arg]
    return sum(f.metrics[name] for f in frames[-100:]) / 100


def test_policy_probabilities_share_ties() -> None:
    assert policy_probs([1.0, 0.0, 1.0, 0.0], 0.2) == pytest.approx([0.45, 0.05, 0.45, 0.05])


def test_targets_by_hand() -> None:
    row = [2.0, 0.0, -2.0, 4.0]
    assert bootstrap("sarsa", row, 2, 0.4) == -2.0
    assert bootstrap("expected", row, 2, 0.4) == pytest.approx(0.6 * 4.0 + 0.1 * 4.0)
    assert bootstrap("q_learning", row, 2, 0.4) == 4.0


def test_expected_sarsa_target_is_the_mean_of_the_sarsa_target() -> None:
    row = [2.0, 0.0, -2.0, 4.0]
    mean = sum(p * bootstrap("sarsa", row, a, 0.4) for a, p in enumerate(policy_probs(row, 0.4)))
    assert bootstrap("expected", row, 0, 0.4) == pytest.approx(mean)


def test_on_policy_methods_avoid_the_cliff(train: Train) -> None:
    frames = train("sarsa", runs=10)
    q, sarsa, expected = (late(frames, f"return_{m}") for m in ("q_learning", "sarsa", "expected"))
    assert q < sarsa < expected
    assert len(frames[-1].arrays["path_q_learning"]) == 14
    assert len(frames[-1].arrays["path_expected"]) > 14
    assert frames[0].metrics["return_expected"] < expected - 100


def test_large_step_size_hurts_only_sarsa(train: Train) -> None:
    frames = train("sarsa", runs=5, alpha=1.0, episodes=300)
    assert late(frames, "return_sarsa") < 2 * late(frames, "return_expected")


def test_decaying_exploration_reaches_the_optimal_path(train: Train) -> None:
    frames = train("sarsa", runs=5, decay=True, episodes=300)
    assert len(frames[-1].arrays["path_expected"]) == 14
    assert late(frames, "return_expected") > -15


def test_step_limit_ends_an_episode(train: Train) -> None:
    assert train("sarsa", runs=1, frames=1, max_steps=3, grid="open")[0].metrics[
        "return_sarsa"
    ] == pytest.approx(-0.03)
