import {Frame, RunContext} from "../../core/frame"
import {argmax} from "../../core/policy"
import {Rng} from "../../core/rng"
import {Cells, GAMES, Solver} from "../../envs/boardgame"
import {MLP} from "../../nn/layers"
import {Adam} from "../../nn/optim"
import {Tensor} from "../../nn/tensor"

const GAME = GAMES.tictactoe
const N = GAME.nActions

// Two planes, always from the side of the player to move: own stones, then the others.
export function encode(cells: Cells): number[] {
    const me = GAME.toMove(cells)
    return [...cells.map((x) => (x === me ? 1 : 0)), ...cells.map((x) => (x === -me ? 1 : 0))]
}

function softmax(logits: number[]): number[] {
    const max = Math.max(...logits)
    const e = logits.map((x) => Math.exp(x - max))
    const total = e.reduce((s, x) => s + x, 0)
    return e.map((x) => x / total)
}

// Policy over the legal moves (same order as `legal`) and value for the player to move.
export function evaluate(net: MLP, cells: Cells): {priors: number[]; value: number} {
    const out = net.predict(encode(cells)).data
    return {priors: softmax(GAME.legal(cells).map((a) => out[a])), value: Math.tanh(out[N])}
}

export const makeNet = (hidden: number, rng: Rng): MLP => new MLP([2 * GAME.nCells, hidden, hidden, N + 1], rng)

// Rebuilds a network from the flat weights that a frame carries.
export function loadNet(weights: number[], hidden: number): MLP {
    const net = makeNet(hidden, new Rng(0))
    let at = 0
    for (const p of net.params) {
        p.data = Float64Array.from(weights.slice(at, at + p.data.length))
        at += p.data.length
    }
    return net
}

export class Node {
    readonly children = new Map<number, Node>()
    visits = 0
    total = 0                 // sum of values for the player who moved into this node

    constructor(public prior: number) {}

    mean(): number {
        return this.visits ? this.total / this.visits : 0
    }
}

export const puct = (parent: Node, child: Node, c: number): number =>
    child.mean() + c * child.prior * Math.sqrt(parent.visits) / (1 + child.visits)

// One simulation: select with PUCT, expand with the network, back up its value.
export function simulate(net: MLP, root: Node, start: Cells, c: number) {
    const path = [root]
    let node = root
    let cells = start
    while (node.children.size) {
        const parent = node
        let action = -1
        let high = -Infinity
        for (const [a, child] of parent.children) {
            const s = puct(parent, child, c)
            if (s > high) [action, high] = [a, s]
        }
        node = parent.children.get(action)!
        cells = GAME.play(cells, action)
        path.push(node)
    }

    const result = GAME.result(cells)
    let value: number
    if (result === null) {
        const out = evaluate(net, cells)
        value = out.value
        for (const [i, a] of GAME.legal(cells).entries()) node.children.set(a, new Node(out.priors[i]))
    } else {
        value = -Math.abs(result)      // the player to move has just lost, or it is a draw
    }

    // `value` belongs to the player to move at the leaf, so each node up the path flips it.
    for (let k = path.length - 1; k >= 0; k--) {
        value = -value
        path[k].visits++
        path[k].total += value
    }
}

export function search(net: MLP, cells: Cells, simulations: number, c: number, noise: number, rng: Rng): Node {
    const root = new Node(1)
    simulate(net, root, cells, c)      // expands the root
    if (noise > 0) {
        // Normalized exponentials are a Dirichlet(1, ..., 1) sample.
        const children = [...root.children.values()]
        const draws = children.map(() => -Math.log(1 - rng.uniform()))
        const total = draws.reduce((s, x) => s + x, 0)
        children.forEach((child, i) => {
            child.prior = (1 - noise) * child.prior + noise * draws[i] / total
        })
    }
    for (let k = 0; k < simulations; k++) simulate(net, root, cells, c)
    return root
}

interface Sample {
    x: number[]
    policy: number[]          // search result over all actions
    mask: number[]            // 0 for legal moves, a large negative number otherwise
    z: number                 // final result for the player to move
}

export function lossFn(net: MLP, batch: Sample[], weightDecay: number): Tensor {
    const out = net.forward(Tensor.fromRows(batch.map((s) => s.x)))
    const logP = out.selectCols(0, N).add(Tensor.fromRows(batch.map((s) => s.mask))).logSoftmax()
    const valueLoss = Tensor.column(batch.map((s) => s.z)).sub(out.selectCols(N, N + 1).tanh()).square()
    const policyLoss = logP.mul(Tensor.fromRows(batch.map((s) => s.policy))).sum(1).neg()
    const decay = net.weights.map((w) => w.square().sum()).reduce((s, x) => s.add(x))
    return valueLoss.add(policyLoss).mean().add(decay.mul(weightDecay))
}

type Player = (cells: Cells) => number

function play(first: Player, second: Player): number {
    let cells = GAME.start()
    let result: number | null = null
    while (result === null) {
        cells = GAME.play(cells, (GAME.toMove(cells) === 1 ? first : second)(cells))
        result = GAME.result(cells)
    }
    return result
}

// Average points (win 1, draw 1/2) when both sides start equally often.
function score(me: Player, other: Player, games: number): number {
    let points = 0
    for (let g = 0; g < games; g++) {
        const result = g % 2 === 0 ? play(me, other) : -play(other, me)
        points += 0.5 * (1 + result)
    }
    return points / games
}

const maskOf = (cells: Cells): number[] => cells.map((x) => -1e9 * Math.abs(x))

function bestMoves(solver: Solver, cells: Cells): number[] {
    const values = [...solver.actionValues(cells)]
    const best = Math.max(...values.map(([, v]) => v))
    return values.filter(([, v]) => v === best).map(([a]) => a)
}

// Mirrors python/rl/model_based/alphazero.py.
export function* run(ctx: RunContext): Generator<Frame, void, void> {
    const p = ctx.params
    const rng = ctx.rng
    const net = makeNet(p.n("hidden"), rng)
    const opt = new Adam(net.params, p.n("lr"))
    let memory: Sample[] = []

    // Exact answers for every position. They judge the agent and never reach its training.
    const solver = new Solver(GAME)
    solver.value(GAME.start())
    const positions = [...solver.values.keys()].map((k) => k.split(",").map(Number))
        .filter((cells) => GAME.result(cells) === null)
    const good = positions.map((cells) => bestMoves(solver, cells))
    const inputs = Tensor.fromRows(positions.map(encode))

    const greedy = (cells: Cells): number => GAME.legal(cells)[argmax(evaluate(net, cells).priors)]
    const pick = (moves: number[]): number => moves[rng.integer(moves.length)]
    const randomPlayer = (cells: Cells): number => pick(GAME.legal(cells))
    const perfect = (cells: Cells): number => pick(bestMoves(solver, cells))

    const report = (t: number, training: Record<string, number>): Frame => {
        const out = net.predict(inputs)
        let right = 0
        positions.forEach((cells, i) => {
            const mask = maskOf(cells)
            if (good[i].includes(argmax(mask.map((m, a) => out.row(i)[a] + m)))) right++
        })
        return {
            t,
            metrics: {
                optimal: right / positions.length,
                vs_random: score(greedy, randomPlayer, p.n("eval_games")),
                vs_perfect: score(greedy, perfect, p.n("eval_games")),
                ...training,
            },
            arrays: {weights: net.params.flatMap((q) => Array.from(q.data))},
        }
    }

    yield report(0, {})                // the untrained network
    let nGames = 0
    for (let it = 0; it < p.n("iterations"); it++) {
        let moves = 0
        let priorOptimal = 0
        let searchOptimal = 0
        for (let g = 0; g < p.n("games"); g++) {
            let cells = GAME.start()
            const record: Array<[Cells, number[]]> = []
            while (GAME.result(cells) === null) {
                const root = search(net, cells, p.n("simulations"), p.n("c_puct"), p.n("noise"), rng)
                const visits = Array.from({length: N}, (_, a) => root.children.get(a)?.visits ?? 0)
                const total = visits.reduce((s, v) => s + v, 0)
                let policy = visits.map((v) => v / total)
                const best = bestMoves(solver, cells)
                moves++
                if (best.includes(greedy(cells))) priorOptimal++
                if (best.includes(argmax(visits))) searchOptimal++
                const action = rng.categorical(policy)
                // Ablation: imitate the move that was played and ignore the counts.
                if (!p.b("search_targets")) policy = visits.map((_, a) => (a === action ? 1 : 0))
                record.push([cells, policy])
                cells = GAME.play(cells, action)
            }
            const result = GAME.result(cells)!
            for (const [seen, policy] of record) {
                memory.push({x: encode(seen), policy, mask: maskOf(seen), z: result * GAME.toMove(seen)})
            }
            nGames++
        }
        memory = memory.slice(-p.n("window"))

        let loss = 0
        for (let k = 0; k < p.n("updates"); k++) {
            const batch = Array.from({length: p.n("batch")}, () => memory[rng.integer(memory.length)])
            const objective = lossFn(net, batch, p.n("weight_decay"))
            opt.step(objective)
            loss = objective.item()
        }
        yield report(nGames, {loss, prior_optimal: priorOptimal / moves, search_optimal: searchOptimal / moves})
    }
}
