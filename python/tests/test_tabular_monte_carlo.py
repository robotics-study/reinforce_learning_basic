from __future__ import annotations

import pytest
from conftest import Train

from rl.core.policy import argmax
from rl.core.rng import Rng
from rl.envs.gridworld import GridSpec, GridWorld, load_grid
from rl.tabular.common import optimal_q
from rl.tabular.monte_carlo import rollout


def test_optimal_q_matches_a_hand_computed_corridor() -> None:
    q = optimal_q(GridWorld(GridSpec(("S..G",), step_reward=-1.0, goal_reward=5.0)), 0.5)
    assert max(q[2]) == pytest.approx(5.0)
    assert max(q[1]) == pytest.approx(-1.0 + 0.5 * 5.0)
    assert max(q[0]) == pytest.approx(-1.0 + 0.5 * 1.5)
    assert q[3] == [0.0] * 4


def test_rollout_stops_at_the_limit_or_at_the_end() -> None:
    world = GridWorld(GridSpec(("S.G",)))
    assert rollout(world, lambda s: 1, Rng(0), 10) == ([0, 1], [1, 1], [-0.01, 1.0])
    assert rollout(world, lambda s: 3, Rng(0), 4)[0] == [0, 0, 0, 0]


def test_control_finds_the_shortest_path_through_the_maze(train: Train) -> None:
    frames = train("monte_carlo", seed=1, episodes=100)
    assert len(frames[-1].arrays["path"]) == 18
    assert frames[-1].arrays["path"][-1] == 55.0
    late = sum(f.metrics["return"] for f in frames[-30:]) / 30
    assert late > 0.7 > frames[0].metrics["return"]


def test_first_and_every_visit_differ_only_when_a_pair_repeats(train: Train) -> None:
    first = train("monte_carlo", frames=1, grid="open")[0]
    every = train("monte_carlo", frames=1, grid="open", first_visit=False)[0]
    assert first.metrics["return"] == every.metrics["return"]
    assert first.arrays["visits"] == every.arrays["visits"]
    assert first.arrays["q"] != every.arrays["q"]


def test_constant_step_size_moves_a_fraction_of_the_way(train: Train) -> None:
    average = train("monte_carlo", frames=1, grid="open")[0].arrays["q"]
    constant = train("monte_carlo", frames=1, grid="open", alpha=0.1)[0].arrays["q"]
    assert constant == pytest.approx([0.1 * v for v in average])


def test_importance_sampling_agrees_with_the_true_value(train: Train) -> None:
    world = GridWorld(load_grid("classic"))
    truth = max(optimal_q(world, 0.99)[world.start])
    last = train("monte_carlo", task="evaluate", grid="classic", episodes=150, epsilon=0.3)[-1]
    assert last.arrays["truth"] == [truth]
    for name in ("ordinary", "weighted", "on_policy"):
        values = last.arrays[name]
        assert abs(sum(values) / len(values) - truth) < 0.05
    m = last.metrics
    assert m["rms_on_policy"] < m["rms_weighted"] < m["rms_ordinary"]


def test_without_exploration_the_ratios_are_one(train: Train) -> None:
    frames = train(
        "monte_carlo", task="evaluate", grid="classic", episodes=5, runs=4, epsilon=0.0,
        first_visit=False,
    )
    for f in frames:
        assert f.arrays["ordinary"] == pytest.approx(f.arrays["weighted"])


def test_weighted_estimate_after_one_episode_is_a_return(train: Train) -> None:
    f = train("monte_carlo", task="evaluate", grid="classic", frames=1, epsilon=0.5)[0]
    kept = [(o, w) for o, w in zip(f.arrays["ordinary"], f.arrays["weighted"], strict=True) if o]
    assert kept
    # The ratio multiplies the ordinary estimate and cancels in the weighted one.
    assert all(abs(o) > abs(w) and abs(w) <= 1.5 for o, w in kept)


def test_target_policy_of_the_classic_world_goes_up_first() -> None:
    world = GridWorld(load_grid("classic"))
    assert argmax(optimal_q(world, 0.99)[world.start]) == 0
