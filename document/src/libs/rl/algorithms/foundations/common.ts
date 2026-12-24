import {RunContext} from "../../core/frame"
import {GridWorld, loadGrid, Outcome} from "../../envs/gridworld"

// Mirrors python/rl/foundations/common.py: the finite MDP of a grid world as explicit tables.

// Two action values closer than this count as equal. Rounding errors would otherwise decide
// between tied actions, and policy iteration could switch between them forever.
const TIE = 1e-9

export class Model {
    readonly nStates: number
    readonly nActions: number
    readonly start: number
    readonly states: number[]              // where the agent can stand and act
    readonly outcomes: Outcome[][][]       // [state][action]; empty for the other cells

    constructor(world: GridWorld, readonly gamma: number) {
        this.nStates = world.nStates
        this.nActions = world.nActions
        this.start = world.start
        const cells = Array.from({length: world.nStates}, (_, s) => s)
        this.states = cells.filter((s) => "S.".includes(world.cells[s]))
        const live = new Set(this.states)
        this.outcomes = cells.map((s) => (live.has(s) ? [0, 1, 2, 3].map((a) => world.outcomes(s, a)) : []))
    }

    // q(s, a) computed from the values of the next states.
    backup(v: number[], s: number, a: number): number {
        let q = 0
        for (const o of this.outcomes[s][a]) q += o.prob * (o.reward + (o.terminated ? 0 : this.gamma * v[o.state]))
        return q
    }

    actionValues(v: number[], s: number): number[] {
        return this.outcomes[s].map((_, a) => this.backup(v, s, a))
    }
}

export function makeModel(ctx: RunContext): Model {
    const spec = ctx.grid ?? loadGrid(ctx.params.s("grid"))
    return new Model(new GridWorld({...spec, slip: ctx.params.n("slip")}), ctx.params.n("gamma"))
}

// Gaussian elimination with partial pivoting. Overwrites both arguments.
function solveLinear(a: number[][], b: number[]): number[] {
    const n = b.length
    for (let c = 0; c < n; c++) {
        let pivot = c
        for (let r = c + 1; r < n; r++) if (Math.abs(a[r][c]) > Math.abs(a[pivot][c])) pivot = r;
        [a[c], a[pivot]] = [a[pivot], a[c]];
        [b[c], b[pivot]] = [b[pivot], b[c]]
        for (let r = c + 1; r < n; r++) {
            const f = a[r][c] / a[c][c]
            if (f === 0) continue
            for (let j = c; j < n; j++) a[r][j] -= f * a[c][j]
            b[r] -= f * b[c]
        }
    }
    const x = new Array<number>(n).fill(0)
    for (let r = n - 1; r >= 0; r--) {
        let sum = b[r]
        for (let j = r + 1; j < n; j++) sum -= a[r][j] * x[j]
        x[r] = sum / a[r][r]
    }
    return x
}

// Solve (I - gamma P) v = r for the policy probabilities policy[s][a].
export function evaluateExactly(model: Model, policy: number[][]): number[] {
    const index = new Map(model.states.map((s, i) => [s, i]))
    const n = model.states.length
    const a = Array.from({length: n}, (_, i) => Array.from({length: n}, (_, j) => (i === j ? 1 : 0)))
    const b = new Array<number>(n).fill(0)
    model.states.forEach((s, i) => policy[s].forEach((pi, action) => {
        for (const o of model.outcomes[s][action]) {
            b[i] += pi * o.prob * o.reward
            if (!o.terminated) a[i][index.get(o.state)!] -= model.gamma * pi * o.prob
        }
    }))
    const x = solveLinear(a, b)
    const v = new Array<number>(model.nStates).fill(0)
    model.states.forEach((s, i) => { v[s] = x[i] })
    return v
}

// Best action, keeping `current` unless another one is better by more than TIE.
export function greedyAction(q: number[], current = 0): number {
    const best = Math.max(...q)
    return q[current] >= best - TIE ? current : q.findIndex((x) => x >= best - TIE)
}

// Greedy action in every state. Cells without a decision keep their entry.
export function greedyPolicy(model: Model, v: number[], current: number[]): number[] {
    const out = [...current]
    for (const s of model.states) out[s] = greedyAction(model.actionValues(v, s), current[s])
    return out
}

export const oneHot = (model: Model, actions: number[]): number[][] =>
    actions.map((a) => Array.from({length: model.nActions}, (_, b) => (a === b ? 1 : 0)))

// Optimal values and actions by policy iteration with exact evaluation.
export function solveOptimal(model: Model): {v: number[]; actions: number[]} {
    let actions = new Array<number>(model.nStates).fill(0)
    for (;;) {
        const v = evaluateExactly(model, oneHot(model, actions))
        const improved = greedyPolicy(model, v, actions)
        if (improved.every((a, s) => a === actions[s])) return {v, actions}
        actions = improved
    }
}

export const maxDistance = (model: Model, u: number[], v: number[]): number =>
    model.states.reduce((m, s) => Math.max(m, Math.abs(u[s] - v[s])), 0)

// Action per cell for drawing, -1 where there is nothing to decide.
export function decided(model: Model, actions: number[]): number[] {
    const live = new Set(model.states)
    return actions.map((a, s) => (live.has(s) ? a : -1))
}
