import {Frame, RunContext} from "../../core/frame"
import {decided, evaluateExactly, makeModel, maxDistance, Model, solveOptimal} from "./common"

// Mirrors python/rl/foundations/mdp.py.
const RIGHT = 1
// The logarithm needs a floor once the error reaches zero.
const FLOOR = 1e-12

// Probabilities pi(a | s), and the main action per cell for drawing (-1 for none).
function makePolicy(model: Model, name: string, epsilon: number): {policy: number[][]; arrows: number[]} {
    const k = model.nActions
    const cells = new Array<number>(model.nStates).fill(-1)
    if (name === "uniform") return {policy: cells.map(() => new Array<number>(k).fill(1 / k)), arrows: cells}
    const actions = name === "right" ? cells.map(() => RIGHT) : solveOptimal(model).actions
    const policy = actions.map((main) =>
        Array.from({length: k}, (_, a) => epsilon / k + (a === main ? 1 - epsilon : 0)))
    return {policy, arrows: decided(model, actions)}
}

export function* run(ctx: RunContext): Generator<Frame, void, void> {
    const p = ctx.params
    const model = makeModel(ctx)
    const {policy, arrows} = makePolicy(model, p.s("policy"), p.n("epsilon"))
    const exact = evaluateExactly(model, policy)
    let v = new Array<number>(model.nStates).fill(0)
    const firstError = maxDistance(model, v, exact)

    const frame = (sweep: number): Frame => {
        const error = maxDistance(model, v, exact)
        const bound = model.gamma ** sweep * firstError
        return {
            t: sweep,
            metrics: {
                log_error: Math.log10(Math.max(error, FLOOR)),
                log_bound: Math.log10(Math.max(bound, FLOOR)),
                error, start_value: v[model.start], exact_start: exact[model.start],
            },
            arrays: {v: [...v], exact, arrows},
        }
    }

    yield frame(0)
    for (let sweep = 1; sweep <= p.n("max_sweeps"); sweep++) {
        const next = [...v]
        for (const s of model.states) {
            // Only the old vector is read, so the result does not depend on the order of the states.
            next[s] = policy[s].reduce((sum, pi, a) => (pi > 0 ? sum + pi * model.backup(v, s, a) : sum), 0)
        }
        const change = maxDistance(model, next, v)
        v = next
        yield frame(sweep)
        if (change <= p.n("tol")) return
    }
}
