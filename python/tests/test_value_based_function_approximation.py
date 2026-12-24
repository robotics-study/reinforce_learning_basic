from __future__ import annotations

import numpy as np
import pytest
from conftest import Train

from rl.core.rng import Rng
from rl.value_based.function_approximation import TileCoder, baird_features


def test_tile_coder_activates_one_tile_per_tiling() -> None:
    coder = TileCoder(8, 4, [0.0, -1.0], [1.0, 1.0])
    per_tiling = coder.size // 8
    rng = Rng(0)
    for s in [[0.0, -1.0], [1.0, 1.0], [rng.uniform(), rng.uniform(-1.0, 1.0)]]:
        assert [i // per_tiling for i in coder.active(s)] == list(range(8))

    def shared(a: list[float], b: list[float]) -> int:
        return len(set(coder.active(a)) & set(coder.active(b)))

    # One tile is 0.25 wide; the overlap falls with distance and ends beyond one tile.
    assert shared([0.5, 0.0], [0.5, 0.0]) == 8
    assert 0 < shared([0.5, 0.0], [0.6, 0.0]) < 8
    assert shared([0.5, 0.0], [0.76, 0.0]) == 0


def test_expected_baird_update_is_unstable_only_for_large_gamma() -> None:
    x = baird_features(True)
    to_seven = np.zeros((7, 7))
    to_seven[:, 6] = 1.0

    def growth(gamma: float) -> float:
        a = x.T @ (np.eye(7) / 7) @ (gamma * to_seven - np.eye(7)) @ x
        return float(np.linalg.eigvals(a).real.max())

    assert growth(0.95) > 0.05
    assert growth(0.8) < 1e-9


def test_td_fixed_point_respects_the_bound() -> None:
    """On-policy random walk with 20 states aggregated into 4 groups."""
    n, gamma = 20, 0.95
    p = np.zeros((n, n))
    for s in range(n):
        p[s, max(0, s - 1)] += 0.5
        p[s, min(n - 1, s + 1)] += 0.5
    r = np.linspace(-1.0, 1.0, n) ** 3
    d = np.eye(n) / n  # the walk is doubly stochastic, so its stationary law is uniform
    x = np.repeat(np.eye(4), 5, axis=0)
    v = np.linalg.solve(np.eye(n) - gamma * p, r)
    a = x.T @ d @ (np.eye(n) - gamma * p) @ x
    td = x @ np.linalg.solve(a, x.T @ d @ r)
    best = x @ np.linalg.solve(x.T @ d @ x, x.T @ d @ v)
    error, floor = np.linalg.norm(td - v), np.linalg.norm(best - v)
    assert floor < error <= floor / np.sqrt(1 - gamma**2)


@pytest.mark.parametrize("seed", [0, 1])
def test_removing_one_leg_of_the_triad_stops_the_divergence(train: Train, seed: int) -> None:
    def last_error(**switches: bool) -> float:
        frames = train("function_approximation", seed, problem="baird", alpha=0.01,
                       gamma=0.95, steps=20000, **switches)
        assert frames[0].metrics["error"] < 100
        return frames[-1].metrics["error"]

    start = np.sqrt((6 * 9 + 144) / 7)
    assert last_error() > 1e5
    assert last_error(off_policy=False) < 1e-6
    assert last_error(bootstrap=False) < 1e-6
    assert last_error(approximate=False) < start
    assert last_error(correction=True) < start


def test_mountain_car_learns_the_way_out(train: Train) -> None:
    frames = train("function_approximation", episodes=80)
    steps = [f.metrics["steps"] for f in frames]
    assert steps[0] > 400
    assert np.mean(steps[-20:]) < 200
    assert len(frames[0].arrays["cost"]) == 24 * 24
    assert frames[-1].arrays["path"][-2] >= 0.5
