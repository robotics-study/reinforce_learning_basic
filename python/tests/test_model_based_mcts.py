from __future__ import annotations

import math

import pytest
from conftest import Train

from rl.core.rng import Rng
from rl.envs.boardgame import GAMES
from rl.model_based.mcts import Node, simulate, top_nodes, ucb


def test_ucb_by_hand() -> None:
    node = Node(GAMES["tictactoe"], [1, 0, 0, 0, 0, 0, 0, 0, 0], 0)
    node.visits, node.score = 4, 3.0
    assert ucb(node, 16, 2.0) == pytest.approx(0.75 + 2.0 * math.sqrt(math.log(16) / 4))


def test_backup_alternates_between_the_players() -> None:
    game, rng = GAMES["tictactoe"], Rng(0)
    # X completes the top row with move 2, the only empty cell that ends the game at once.
    root = Node(game, [1, 1, 0, -1, -1, 0, 0, 0, 0])
    for _ in range(200):
        simulate(game, root, 1.4, True, rng)
    win = next(ch for ch in root.children if ch.action == 2)
    assert win.mover == 1 and win.mean() == 1.0
    assert win.visits == max(ch.visits for ch in root.children)
    assert root.visits == 200 == sum(ch.visits for ch in root.children)
    assert root.mean() == pytest.approx(1.0 - sum(ch.score for ch in root.children) / 200)


def test_top_nodes_lists_parents_first() -> None:
    game, rng = GAMES["tictactoe"], Rng(1)
    root = Node(game, game.start())
    for _ in range(100):
        simulate(game, root, 1.4, True, rng)
    nodes, parents = top_nodes(root, 20)
    assert len(nodes) == 20 and parents[0] == -1
    assert all(nodes[k] in nodes[parents[k]].children for k in range(1, 20))


def test_tree_overturns_the_verdict_of_random_play(train: Train) -> None:
    """Random play prefers a losing move here; only the growing tree corrects it."""
    for seed in range(3):
        grown = train("mcts", seed, position="edges", c=0.5, simulations=3000, tree_nodes=1)
        flat = train("mcts", seed, position="edges", grow=False, simulations=3000, tree_nodes=1)
        assert grown[-1].metrics["optimal_visit_fraction"] > 0.8
        assert flat[-1].metrics["optimal_visit_fraction"] < 0.4
        assert flat[-1].metrics["depth"] == 1
        assert grown[-1].metrics["value"] == pytest.approx(0.5, abs=0.06)


def test_runs_on_connect_four(train: Train) -> None:
    last = train("mcts", position="connect4", simulations=100)[-1]
    assert sum(last.arrays["visits"]) == 100
    assert last.metrics["exact"] == 0.5
