import {Frame, RunContext} from "../../core/frame"
import {argmax} from "../../core/policy"
import {discountedReturns} from "../../core/returns"
import {Rng} from "../../core/rng"
import {GridWorld} from "../../envs/gridworld"
import {MLP, uniformParam} from "../../nn/layers"
import {Adam} from "../../nn/optim"
import {Tensor} from "../../nn/tensor"
import {CROSSING, crossingWalks, decayed, ROUTES, ROUTES_WITH_SHORTCUT, Walk} from "./common"

const DEAD_END = -30        // extra reward for ending in the dead end; every move costs 1
const RETURN_SCALE = 20
const MAX_MOVES = 40
// Desired returns: the short way, the long way, and the dead end.
const TARGETS = {short: -13, long: -19, dead: -41}

// Consecutive steps of one walk. While acting, `actions` is one shorter than `states`.
interface Window {
    returns: number[]
    states: number[]
    actions: number[]
    first: number           // time step of the first entry
}

function returnsToGo(walk: Walk): number[] {
    const rewards = walk.actions.map(() => -1)
    if (!walk.success) rewards[rewards.length - 1] += DEAD_END
    return discountedReturns(rewards, 1)
}

const range = (start: number, n: number): number[] => Array.from({length: n}, (_, i) => start + i)

const stackRows = (parts: Tensor[]): Tensor => Tensor.concat(parts.map((p) => p.transpose())).transpose()

// -1e9 above the diagonal: a token must not see the ones after it.
function causalMask(n: number): Tensor {
    const out = new Tensor(n, n)
    for (let i = 0; i < n; i++) out.data.fill(-1e9, i * n + i + 1, (i + 1) * n)
    return out
}

// Causal self-attention followed by a small MLP, both with a residual connection.
class Block {
    private q: Tensor
    private k: Tensor
    private v: Tensor
    private out: Tensor
    private mlp: MLP
    private scale: number

    constructor(width: number, rng: Rng) {
        const matrix = () => uniformParam(width, width, Math.sqrt(3 / width), rng)
        this.q = matrix()
        this.k = matrix()
        this.v = matrix()
        this.out = matrix()
        this.mlp = new MLP([width, 2 * width, width], rng)
        this.scale = 1 / Math.sqrt(width)
    }

    get params(): Tensor[] {
        return [this.q, this.k, this.v, this.out, ...this.mlp.params]
    }

    // `x` holds the tokens of all windows below each other; attention stays inside one.
    forward(x: Tensor, lengths: number[]): {x: Tensor; weights: Tensor} {
        const [q, k, v] = [this.q, this.k, this.v].map((w) => x.matmul(w))
        let at = 0
        let weights = new Tensor(0, 0)
        const mixed = lengths.map((n) => {
            const own = range(at, n)
            at += n
            const scores = q.selectRows(own).matmul(k.selectRows(own).transpose()).mul(this.scale)
            weights = scores.add(causalMask(n)).softmax()
            return weights.matmul(v.selectRows(own))
        })
        const y = x.add(stackRows(mixed).matmul(this.out))
        return {x: y.add(this.mlp.forward(y)), weights}
    }
}

class DecisionTransformer {
    private embedReturn: Tensor
    private embedState: Tensor
    private embedAction: Tensor
    private embedTime: Tensor
    private blocks: Block[]
    private head: MLP

    constructor(nStates: number, width: number, layers: number, rng: Rng) {
        const bound = Math.sqrt(3 / width)
        this.embedReturn = uniformParam(1, width, bound, rng)
        this.embedState = uniformParam(nStates, width, bound, rng)
        this.embedAction = uniformParam(4, width, bound, rng)
        this.embedTime = uniformParam(MAX_MOVES, width, bound, rng)
        this.blocks = Array.from({length: layers}, () => new Block(width, rng))
        this.head = new MLP([width, 4], rng)
    }

    get params(): Tensor[] {
        const tables = [this.embedReturn, this.embedState, this.embedAction, this.embedTime]
        return [...tables, ...this.blocks.flatMap((b) => b.params), ...this.head.params]
    }

    // Action logits for every state token, and the last block's attention weights.
    forward(windows: Window[]): {logits: Tensor; weights: Tensor} {
        const returns = windows.flatMap((w) => w.returns.map((r) => r / RETURN_SCALE))
        const states = windows.flatMap((w) => w.states)
        const times = windows.flatMap((w) => w.states.map((_, i) => Math.min(w.first + i, MAX_MOVES - 1)))
        // A missing last action gets the embedding of action 0; the token is dropped below.
        const actions = windows.flatMap((w) => [...w.actions, 0].slice(0, w.states.length))
        const n = states.length
        const time = this.embedTime.selectRows(times)
        const byKind = stackRows([
            Tensor.column(returns).matmul(this.embedReturn).add(time),
            this.embedState.selectRows(states).add(time),
            this.embedAction.selectRows(actions).add(time),
        ])

        const order: number[] = []          // R, s, a, R, s, a, ... window by window
        const lengths: number[] = []
        const stateTokens: number[] = []
        let at = 0
        for (const w of windows) {
            const size = w.states.length + w.actions.length + w.returns.length
            w.states.forEach((_, i) => stateTokens.push(order.length + 3 * i + 1))
            order.push(...range(0, size).map((j) => (j % 3) * n + at + Math.floor(j / 3)))
            lengths.push(size)
            at += w.states.length
        }
        let x = byKind.selectRows(order)
        let weights = new Tensor(0, 0)
        for (const block of this.blocks) ({x, weights} = block.forward(x, lengths))
        return {logits: this.head.forward(x.selectRows(stateTokens)), weights}
    }
}

// Ask for `target`, follow the most likely moves, and lower the target by every reward.
function actWithTarget(model: DecisionTransformer, world: GridWorld, target: number, context: number, condition: boolean) {
    const states = [world.start]
    const actions: number[] = []
    const returns = [condition ? target : 0]
    let weights = new Tensor(0, 0)
    while (actions.length < MAX_MOVES && !world.isTerminal(states[states.length - 1])) {
        const first = Math.max(0, states.length - context)
        const out = model.forward([{
            returns: returns.slice(first), states: states.slice(first), actions: actions.slice(first), first,
        }])
        weights = out.weights
        const a = argmax(out.logits.row(out.logits.rows - 1))
        states.push(world.outcomes(states[states.length - 1], a)[0].state)
        actions.push(a)
        returns.push(returns[returns.length - 1] + (condition ? 1 : 0))
    }
    return {path: states, weights}
}

// Mirrors python/rl/offline/decision_transformer.py.
export function* run(ctx: RunContext): Generator<Frame, void, void> {
    const p = ctx.params
    const rng = ctx.rng
    const world = new GridWorld(CROSSING)
    const routes = p.b("shortcut") ? ROUTES_WITH_SHORTCUT : ROUTES
    const walks = crossingWalks(rng, p.n("noise"), p.n("episodes"), routes)
    const context = p.n("context")
    const condition = p.b("condition")
    const togo = walks.map((w) => (condition ? returnsToGo(w) : w.actions.map(() => 0)))
    const model = new DecisionTransformer(world.nStates, p.n("width"), p.n("layers"), rng)
    const opt = new Adam(model.params, p.n("lr"), 1)

    for (let step = 1; step <= p.n("updates"); step++) {
        const windows = Array.from({length: p.n("batch")}, (): Window => {
            const k = rng.integer(walks.length)
            const end = 1 + rng.integer(walks[k].actions.length)
            const first = Math.max(0, end - context)
            return {
                returns: togo[k].slice(first, end), states: walks[k].states.slice(first, end),
                actions: walks[k].actions.slice(first, end), first,
            }
        })
        const {logits} = model.forward(windows)
        const loss = logits.logSoftmax().gather(windows.flatMap((w) => w.actions)).mean().neg()
        opt.lr = decayed(p.n("lr"), step, p.n("updates"))
        opt.step(loss)

        if (step % p.n("eval_every") === 0) {
            const metrics: Record<string, number> = {loss: loss.item()}
            const arrays: Record<string, number[]> = {}
            for (const [name, target] of Object.entries(TARGETS)) {
                const {path, weights} = actWithTarget(model, world, target, context, condition)
                const inDeadEnd = world.cells[path[path.length - 1]] === "X"
                metrics[`return_${name}`] = -(path.length - 1) + (inDeadEnd ? DEAD_END : 0)
                arrays[`path_${name}`] = path
                arrays[`attention_${name}`] = Array.from(weights.row(weights.rows - 1))
            }
            yield {t: step, metrics, arrays}
        }
    }
}
