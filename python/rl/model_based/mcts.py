"""Monte Carlo tree search with UCT (Kocsis & Szepesvari, 2006) on small board games."""

from __future__ import annotations

import math
from collections.abc import Iterator

from rl.core.frame import Frame, RunContext
from rl.core.rng import Rng
from rl.envs.boardgame import GAMES, BoardGame, Cells, Solver

# Positions with a known answer. In the first two, random play rates a losing move highest.
POSITIONS: dict[str, tuple[str, Cells]] = {
    "corners": ("tictactoe", [1, 0, 0, 0, -1, 0, 0, 0, 1]),
    "edges": ("tictactoe", [0, 1, 0, -1, 0, 1, 0, 0, 0]),
    "empty": ("tictactoe", [0] * 9),
    "connect4": ("connect4", [0] * 16),
}


class Node:
    def __init__(self, game: BoardGame, cells: Cells, action: int = -1) -> None:
        self.cells = cells
        self.action = action  # move that led here
        self.mover = -game.to_move(cells)  # player who made that move
        self.result = game.result(cells)
        self.children: list[Node] = []
        self.untried = [] if self.result is not None else game.legal(cells)
        self.visits = 0
        self.score = 0.0  # sum of results for `mover`: win 1, draw 1/2, loss 0

    def mean(self) -> float:
        return self.score / self.visits if self.visits else 0.0


def ucb(child: Node, parent_visits: int, c: float) -> float:
    return child.mean() + c * math.sqrt(math.log(parent_visits) / child.visits)


def simulate(game: BoardGame, root: Node, c: float, grow: bool, rng: Rng) -> list[Node]:
    """One simulation. Returns the nodes it passed through, root first."""
    # 1. selection: descend while every move of the node has been tried
    path = [root]
    node = root
    while not node.untried and node.children:
        parent = node
        node = max(parent.children, key=lambda ch: ucb(ch, parent.visits, c))
        path.append(node)

    # 2. expansion: add one child
    if node.untried and (grow or node is root):
        action = node.untried.pop(rng.integer(len(node.untried)))
        child = Node(game, game.play(node.cells, action), action)
        node.children.append(child)
        path.append(child)
        node = child

    # 3. rollout: uniformly random moves to the end of the game
    cells, result = node.cells, node.result
    while result is None:
        legal = game.legal(cells)
        cells = game.play(cells, legal[rng.integer(len(legal))])
        result = game.result(cells)

    # 4. backup: each node counts the result for the player who moved into it
    for n in path:
        n.visits += 1
        n.score += 0.5 * (1 + n.mover * result)
    return path


def top_nodes(root: Node, limit: int) -> tuple[list[Node], list[int]]:
    """The most visited nodes and the index of each one's parent, parents always first."""
    nodes, parents = [root], [-1]
    frontier = [(child, 0) for child in root.children]
    while frontier and len(nodes) < limit:
        k = max(range(len(frontier)), key=lambda i: frontier[i][0].visits)
        node, parent = frontier.pop(k)
        nodes.append(node)
        parents.append(parent)
        frontier += [(child, len(nodes) - 1) for child in node.children]
    return nodes, parents


def run(ctx: RunContext) -> Iterator[Frame]:
    p, rng = ctx.params, ctx.rng()
    name, cells = POSITIONS[p.s("position")]
    game = GAMES[name]
    exact = Solver(game).action_values(cells)  # only for judging the search
    best = max(exact.values())
    root = Node(game, cells)
    n_nodes, deepest = 1, 0
    for sim in range(1, p.i("simulations") + 1):
        path = simulate(game, root, p.f("c"), p.b("grow"), rng)
        n_nodes += path[-1].visits == 1
        deepest = max(deepest, len(path) - 1)

        visits, means = [0.0] * game.n_actions, [0.0] * game.n_actions
        for child in root.children:
            visits[child.action] = float(child.visits)
            means[child.action] = child.mean()
        chosen = max(root.children, key=lambda ch: ch.visits)
        nodes, parents = top_nodes(root, p.i("tree_nodes"))
        on_path = {id(n) for n in path}
        yield Frame(
            t=sim,
            metrics={
                "value": chosen.mean(),
                "exact": 0.5 * (1 + best),
                "optimal_visit_fraction": sum(visits[a] for a in exact if exact[a] == best) / sim,
                "nodes": n_nodes,
                "depth": deepest,
            },
            arrays={
                "cells": [float(x) for x in cells],
                "visits": visits,
                "means": means,
                "exact": [0.5 * (1 + exact[a]) if a in exact else -1.0
                          for a in range(game.n_actions)],
                "parent": [float(k) for k in parents],
                "action": [float(n.action) for n in nodes],
                "node_visits": [float(n.visits) for n in nodes],
                "node_mean": [n.mean() for n in nodes],
                "on_path": [float(id(n) in on_path) for n in nodes],
            },
        )
