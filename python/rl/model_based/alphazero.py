"""AlphaZero (Silver et al., 2018) on tic-tac-toe, with exact minimax play as the reference."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass

import numpy as np

from rl.core.frame import Frame, RunContext
from rl.core.policy import argmax
from rl.core.rng import Rng
from rl.envs.boardgame import GAMES, Cells, Solver
from rl.nn.layers import MLP
from rl.nn.optim import Adam
from rl.nn.tensor import Tensor

GAME = GAMES["tictactoe"]
N = GAME.n_actions


def encode(cells: Cells) -> list[float]:
    """Two planes, always from the side of the player to move: own stones, then the others."""
    me = GAME.to_move(cells)
    return [float(x == me) for x in cells] + [float(x == -me) for x in cells]


def softmax(logits: np.ndarray) -> np.ndarray:
    e = np.exp(logits - logits.max())
    out: np.ndarray = e / e.sum()
    return out


def evaluate(net: MLP, cells: Cells) -> tuple[np.ndarray, float]:
    """Policy over the legal moves (same order as `legal`) and value for the player to move."""
    out = net.predict([encode(cells)])[0]
    return softmax(out[GAME.legal(cells)]), math.tanh(out[N])


class Node:
    def __init__(self, prior: float) -> None:
        self.prior = prior
        self.children: dict[int, Node] = {}
        self.visits = 0
        self.total = 0.0  # sum of values for the player who moved into this node

    def mean(self) -> float:
        return self.total / self.visits if self.visits else 0.0


def puct(parent: Node, child: Node, c: float) -> float:
    return child.mean() + c * child.prior * math.sqrt(parent.visits) / (1 + child.visits)


def simulate(net: MLP, root: Node, cells: Cells, c: float) -> None:
    """One simulation: select with PUCT, expand with the network, back up its value."""
    path, node = [root], root
    while node.children:
        parent = node
        action = max(parent.children, key=lambda a: puct(parent, parent.children[a], c))
        node = parent.children[action]
        cells = GAME.play(cells, action)
        path.append(node)

    result = GAME.result(cells)
    if result is None:
        priors, value = evaluate(net, cells)
        node.children = {
            a: Node(float(q)) for a, q in zip(GAME.legal(cells), priors, strict=True)
        }
    else:
        value = -float(abs(result))  # the player to move has just lost, or it is a draw

    # `value` belongs to the player to move at the leaf, so each node up the path flips it.
    for n in reversed(path):
        value = -value
        n.visits += 1
        n.total += value


def search(net: MLP, cells: Cells, simulations: int, c: float, noise: float, rng: Rng) -> Node:
    root = Node(1.0)
    simulate(net, root, cells, c)  # expands the root
    if noise > 0.0:
        # Normalized exponentials are a Dirichlet(1, ..., 1) sample.
        draws = [-math.log(1.0 - rng.uniform()) for _ in root.children]
        for child, d in zip(root.children.values(), draws, strict=True):
            child.prior = (1.0 - noise) * child.prior + noise * d / sum(draws)
    for _ in range(simulations):
        simulate(net, root, cells, c)
    return root


@dataclass(frozen=True)
class Sample:
    x: list[float]
    policy: list[float]  # search result over all actions
    mask: list[float]  # 0 for legal moves, a large negative number otherwise
    z: float  # final result for the player to move


def loss_fn(net: MLP, batch: list[Sample], weight_decay: float) -> Tensor:
    out = net(Tensor([s.x for s in batch]))
    log_p = out.cols(0, N).add(Tensor([s.mask for s in batch])).log_softmax()
    value_loss = Tensor([[s.z] for s in batch]).sub(out.cols(N, N + 1).tanh()).square()
    policy_loss = log_p.mul(Tensor([s.policy for s in batch])).sum(axis=1).neg()
    decay = net.weights[0].square().sum()
    for w in net.weights[1:]:
        decay = decay.add(w.square().sum())
    return value_loss.add(policy_loss).mean().add(decay.mul(weight_decay))


Player = Callable[[Cells], int]


def play(first: Player, second: Player) -> int:
    cells, result = GAME.start(), None
    while result is None:
        cells = GAME.play(cells, (first if GAME.to_move(cells) == 1 else second)(cells))
        result = GAME.result(cells)
    return result


def score(me: Player, other: Player, games: int) -> float:
    """Average points (win 1, draw 1/2) when both sides start equally often."""
    points = 0.0
    for g in range(games):
        result = play(me, other) if g % 2 == 0 else -play(other, me)
        points += 0.5 * (1 + result)
    return points / games


def run(ctx: RunContext) -> Iterator[Frame]:
    p, rng = ctx.params, ctx.rng()
    net = MLP([2 * GAME.n_cells, p.i("hidden"), p.i("hidden"), N + 1], rng)
    opt = Adam(net.params, p.f("lr"))
    memory: list[Sample] = []

    # Exact answers for every position. They judge the agent and never reach its training.
    solver = Solver(GAME)
    solver.value(GAME.start())
    positions = [list(k) for k in solver.values if GAME.result(k) is None]
    good = [_best_moves(solver, cells) for cells in positions]
    inputs = np.array([encode(cells) for cells in positions])
    illegal = np.array([[-1e9 * abs(x) for x in cells] for cells in positions])

    def greedy(cells: Cells) -> int:
        return GAME.legal(cells)[int(np.argmax(evaluate(net, cells)[0]))]

    def random_player(cells: Cells) -> int:
        legal = GAME.legal(cells)
        return legal[rng.integer(len(legal))]

    def perfect(cells: Cells) -> int:
        best = _best_moves(solver, cells)
        return best[rng.integer(len(best))]

    def report(t: int, training: dict[str, float]) -> Frame:
        choice = np.argmax(net.predict(inputs)[:, :N] + illegal, axis=1)
        right = sum(int(a) in moves for a, moves in zip(choice, good, strict=True))
        return Frame(
            t=t,
            metrics={
                "optimal": right / len(positions),
                "vs_random": score(greedy, random_player, p.i("eval_games")),
                "vs_perfect": score(greedy, perfect, p.i("eval_games")),
                **training,
            },
            arrays={"weights": [float(x) for q in net.params for x in q.data.ravel()]},
        )

    yield report(0, {})  # the untrained network
    n_games = 0
    for _ in range(p.i("iterations")):
        moves, prior_optimal, search_optimal = 0, 0, 0
        for _ in range(p.i("games")):
            cells, record = GAME.start(), list[tuple[Cells, list[float]]]()
            while GAME.result(cells) is None:
                root = search(
                    net, cells, p.i("simulations"), p.f("c_puct"), p.f("noise"), rng
                )
                visits = [root.children[a].visits if a in root.children else 0 for a in range(N)]
                policy = [v / sum(visits) for v in visits]
                best = _best_moves(solver, cells)
                moves += 1
                prior_optimal += greedy(cells) in best
                search_optimal += argmax(visits) in best
                action = rng.categorical(policy)
                if not p.b("search_targets"):  # ablation: imitate the move, ignore the counts
                    policy = [float(a == action) for a in range(N)]
                record.append((cells, policy))
                cells = GAME.play(cells, action)
            result = GAME.result(cells)
            assert result is not None
            for seen, policy in record:
                mask = [-1e9 * abs(x) for x in seen]
                memory.append(
                    Sample(encode(seen), policy, mask, float(result * GAME.to_move(seen)))
                )
            n_games += 1
        memory = memory[-p.i("window"):]

        loss = 0.0
        for _ in range(p.i("updates")):
            batch = [memory[rng.integer(len(memory))] for _ in range(p.i("batch"))]
            objective = loss_fn(net, batch, p.f("weight_decay"))
            opt.step(objective)
            loss = objective.item()
        yield report(n_games, {
            "loss": loss,
            "prior_optimal": prior_optimal / moves,
            "search_optimal": search_optimal / moves,
        })


def _best_moves(solver: Solver, cells: Cells) -> list[int]:
    values = solver.action_values(cells)
    best = max(values.values())
    return [a for a, v in values.items() if v == best]
