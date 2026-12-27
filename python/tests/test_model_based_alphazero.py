from __future__ import annotations

import math

import numpy as np
import pytest
from conftest import Train

from rl.core.rng import Rng
from rl.model_based.alphazero import N, Node, Sample, encode, evaluate, loss_fn, puct, score, search
from rl.nn.layers import MLP

EMPTY = [0] * 9


def small_net() -> MLP:
    return MLP([18, 8, 8, N + 1], Rng(0))


def test_encoding_follows_the_player_to_move() -> None:
    x = encode([1, 0, 0, 0, 0, 0, 0, 0, 0])  # the second player is to move
    assert x[0] == 0.0 and x[9] == 1.0 and sum(x) == 1.0


def test_puct_by_hand() -> None:
    parent, child = Node(1.0), Node(0.3)
    parent.visits = 9
    assert puct(parent, child, 2.0) == pytest.approx(2.0 * 0.3 * 3.0)
    child.visits, child.total = 2, 1.0
    assert puct(parent, child, 2.0) == pytest.approx(0.5 + 2.0 * 0.3 * 3.0 / 3)


def test_search_finds_a_win_with_an_untrained_network() -> None:
    root = search(small_net(), [1, 1, 0, -1, -1, 0, 0, 0, 0], 100, 1.5, 0.0, Rng(0))
    assert max(root.children, key=lambda a: root.children[a].visits) == 2
    assert root.children[2].mean() == 1.0
    assert sum(ch.visits for ch in root.children.values()) == 100


def test_noise_keeps_the_prior_normalized() -> None:
    net = small_net()
    root = search(net, EMPTY, 1, 1.5, 0.5, Rng(0))
    priors = [ch.prior for ch in root.children.values()]
    assert sum(priors) == pytest.approx(1.0)
    assert not np.allclose(priors, evaluate(net, EMPTY)[0])


def test_loss_by_hand() -> None:
    net = small_net()
    policy = [1.0] + [0.0] * 8
    sample = Sample(encode(EMPTY), policy, [0.0] * 9, 1.0)
    priors, value = evaluate(net, EMPTY)
    want = (1.0 - value) ** 2 - math.log(priors[0])
    decay = sum(float((w.data**2).sum()) for w in net.weights)
    assert loss_fn(net, [sample], 0.0).item() == pytest.approx(want)
    assert loss_fn(net, [sample], 0.1).item() == pytest.approx(want + 0.1 * decay)


def test_score_counts_both_sides() -> None:
    def first_free(cells: list[int]) -> int:
        return cells.index(0)

    assert score(first_free, first_free, 2) == 0.5  # the first player wins both games


def test_self_play_improves_the_network(train: Train) -> None:
    frames = train("alphazero", iterations=30, eval_games=40)
    first, last = frames[0].metrics, frames[-1].metrics
    assert last["optimal"] > first["optimal"] + 0.15
    assert last["vs_random"] > first["vs_random"] + 0.2
    assert last["vs_perfect"] > first["vs_perfect"] + 0.1
    tail = frames[1:]
    assert np.mean([f.metrics["search_optimal"] - f.metrics["prior_optimal"] for f in tail]) > 0.02


def test_move_targets_ablation_runs(train: Train) -> None:
    frames = train("alphazero", iterations=1, games=2, updates=2, search_targets=False)
    assert len(frames) == 2
    assert len(frames[-1].arrays["weights"]) == 19 * 64 + 65 * 64 + 65 * 10
