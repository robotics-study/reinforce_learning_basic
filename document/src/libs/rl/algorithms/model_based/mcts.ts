import {Frame, RunContext} from "../../core/frame"
import {Rng} from "../../core/rng"
import {BoardGame, Cells, GameName, GAMES, Solver} from "../../envs/boardgame"

// Positions with a known answer. In the first two, random play rates a losing move highest.
export const POSITIONS: Record<string, [GameName, Cells]> = {
    corners: ["tictactoe", [1, 0, 0, 0, -1, 0, 0, 0, 1]],
    edges: ["tictactoe", [0, 1, 0, -1, 0, 1, 0, 0, 0]],
    empty: ["tictactoe", GAMES.tictactoe.start()],
    connect4: ["connect4", GAMES.connect4.start()],
}

export class Node {
    readonly mover: number            // player who made the move that led here
    readonly result: number | null
    readonly children: Node[] = []
    readonly untried: number[]
    visits = 0
    score = 0                         // sum of results for `mover`: win 1, draw 1/2, loss 0

    constructor(game: BoardGame, readonly cells: Cells, readonly action = -1) {
        this.mover = -game.toMove(cells)
        this.result = game.result(cells)
        this.untried = this.result !== null ? [] : game.legal(cells)
    }

    mean(): number {
        return this.visits ? this.score / this.visits : 0
    }
}

export const ucb = (child: Node, parentVisits: number, c: number): number =>
    child.mean() + c * Math.sqrt(Math.log(parentVisits) / child.visits)

// First item with the largest score, like Python's max(key=...).
export function maxBy<T>(items: T[], score: (item: T) => number): T {
    let best = items[0]
    let high = score(best)
    for (const item of items) {
        const s = score(item)
        if (s > high) [best, high] = [item, s]
    }
    return best
}

// One simulation. Returns the nodes it passed through, root first.
export function simulate(game: BoardGame, root: Node, c: number, grow: boolean, rng: Rng): Node[] {
    // 1. selection: descend while every move of the node has been tried
    const path = [root]
    let node = root
    while (!node.untried.length && node.children.length) {
        const n = node.visits
        node = maxBy(node.children, (ch) => ucb(ch, n, c))
        path.push(node)
    }

    // 2. expansion: add one child
    if (node.untried.length && (grow || node === root)) {
        const [action] = node.untried.splice(rng.integer(node.untried.length), 1)
        const child = new Node(game, game.play(node.cells, action), action)
        node.children.push(child)
        path.push(child)
        node = child
    }

    // 3. rollout: uniformly random moves to the end of the game
    let cells = node.cells
    let result = node.result
    while (result === null) {
        const legal = game.legal(cells)
        cells = game.play(cells, legal[rng.integer(legal.length)])
        result = game.result(cells)
    }

    // 4. backup: each node counts the result for the player who moved into it
    for (const n of path) {
        n.visits++
        n.score += 0.5 * (1 + n.mover * result)
    }
    return path
}

// The most visited nodes and the index of each one's parent, parents always first.
export function topNodes(root: Node, limit: number): {nodes: Node[]; parents: number[]} {
    const nodes = [root]
    const parents = [-1]
    const frontier = root.children.map((child): [Node, number] => [child, 0])
    while (frontier.length && nodes.length < limit) {
        const next = maxBy(frontier, ([n]) => n.visits)
        frontier.splice(frontier.indexOf(next), 1)
        nodes.push(next[0])
        parents.push(next[1])
        for (const child of next[0].children) frontier.push([child, nodes.length - 1])
    }
    return {nodes, parents}
}

// Mirrors python/rl/model_based/mcts.py.
export function* run(ctx: RunContext): Generator<Frame, void, void> {
    const p = ctx.params
    const rng = ctx.rng
    const [name, cells] = POSITIONS[p.s("position")]
    const game = GAMES[name]
    const exact = new Solver(game).actionValues(cells)      // only for judging the search
    const best = Math.max(...exact.values())
    const root = new Node(game, cells)
    let nNodes = 1
    let deepest = 0
    for (let sim = 1; sim <= p.n("simulations"); sim++) {
        const path = simulate(game, root, p.n("c"), p.b("grow"), rng)
        if (path[path.length - 1].visits === 1) nNodes++
        deepest = Math.max(deepest, path.length - 1)

        const visits = new Array<number>(game.nActions).fill(0)
        const means = new Array<number>(game.nActions).fill(0)
        for (const child of root.children) {
            visits[child.action] = child.visits
            means[child.action] = child.mean()
        }
        const chosen = maxBy(root.children, (ch) => ch.visits)
        const {nodes, parents} = topNodes(root, p.n("tree_nodes"))
        const onPath = new Set(path)
        let good = 0
        for (const [a, v] of exact) if (v === best) good += visits[a]
        yield {
            t: sim,
            metrics: {
                value: chosen.mean(), exact: 0.5 * (1 + best), optimal_visit_fraction: good / sim, nodes: nNodes, depth: deepest,
            },
            arrays: {
                cells, visits, means,
                exact: visits.map((_, a) => (exact.has(a) ? 0.5 * (1 + exact.get(a)!) : -1)),
                parent: parents,
                action: nodes.map((n) => n.action),
                node_visits: nodes.map((n) => n.visits),
                node_mean: nodes.map((n) => n.mean()),
                on_path: nodes.map((n) => (onPath.has(n) ? 1 : 0)),
            },
        }
    }
}
