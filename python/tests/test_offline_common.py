from __future__ import annotations

import math

import numpy as np
import pytest

from rl.core.rng import Rng
from rl.envs.control import PointNav
from rl.envs.gridworld import GridWorld
from rl.offline.common import (
    CROSSING,
    DOCK,
    JUNCTION,
    ROUTES,
    ROUTES_WITH_SHORTCUT,
    behaviour_episodes,
    crossing_walks,
    decayed,
    discounted_success,
    draw_near,
    greedy_walk,
    nearest_heading,
    next_moves,
    one_hot,
    pack,
    rollout,
    steer,
    transitions,
)


def test_pack_keeps_values_and_lengths() -> None:
    assert pack([[1, 2, 3, 4], [5, 6]]) == ([1, 2, 3, 4, 5, 6], [4, 2])


def test_learning_rate_falls_to_five_percent() -> None:
    assert decayed(0.1, 0, 10) == pytest.approx(0.1)
    assert decayed(0.1, 5, 10) == pytest.approx(0.0525)
    assert decayed(0.1, 10, 10) == pytest.approx(0.005)


def test_steering_is_straight_in_free_space_and_reaches_the_goal() -> None:
    assert steer(1.0, 1.0, (1.0, 2.0)) == pytest.approx((0.0, 1.0))
    env, rng = PointNav(), Rng(0)
    for _ in range(20):
        ep = rollout(env, draw_near(DOCK, rng), lambda _: steer(env.x, env.y, env.GOAL, 0.12))
        assert ep.success and ep.terminated


def test_steering_follows_the_tangent_of_the_nearest_obstacle() -> None:
    ox, oy, rad = PointNav.OBSTACLES[0]
    x, y = ox - 2.0, oy
    ux, uy = steer(x, y, (ox + 1.5, oy), 0.1)
    distance = abs(ux * (oy - y) - uy * (ox - x))
    assert math.hypot(ux, uy) == pytest.approx(1.0)
    assert distance == pytest.approx(rad + PointNav.RADIUS + 0.1)


def test_nearest_heading() -> None:
    assert nearest_heading((1.0, 0.1)) == 0
    assert nearest_heading((-0.1, 1.0)) == 2


def test_logged_trajectories_become_transitions_with_a_sparse_reward() -> None:
    data = behaviour_episodes(Rng(1), 0.1, 30)
    successes = sum(ep.success for ep in data)
    assert 0 < successes < 30
    buffer = transitions(data)
    size = sum(len(ep) for ep in data)
    assert buffer.rew[:size].sum() == successes
    assert buffer.done[:size].sum() == sum(ep.terminated for ep in data)
    ep = next(ep for ep in data if ep.success)
    assert discounted_success(ep, 0.9) == pytest.approx(0.9 ** (len(ep) - 1))
    assert discounted_success(next(e for e in data if not e.success), 0.9) == 0.0


def test_routes_without_noise_have_the_documented_lengths() -> None:
    walks = crossing_walks(Rng(0), 0.0, 100, ROUTES_WITH_SHORTCUT)
    kinds = {(w.states[0], w.success, len(w.actions)) for w in walks}
    assert kinds == {(66, True, 19), (66, False, 11), (33, True, 10), (66, True, 13)}


def test_the_short_way_is_never_logged_unless_asked_for() -> None:
    for seed in range(5):
        for walk in crossing_walks(Rng(seed), 0.1, 200, ROUTES):
            short = walk.states[0] == 66 and walk.success and JUNCTION in walk.states
            assert not short


def test_shortest_paths_and_greedy_walk() -> None:
    world = GridWorld(CROSSING)
    moves = next_moves(world, 7)
    path = greedy_walk(world, one_hot(moves, 4).tolist())
    assert path[-1] == 7 and len(path) == 14 and JUNCTION in path
    stuck = greedy_walk(world, np.eye(4)[[2] * world.n_states].tolist(), limit=5)
    assert len(stuck) == 6
