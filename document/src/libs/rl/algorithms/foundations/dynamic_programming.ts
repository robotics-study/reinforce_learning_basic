import {Frame, RunContext} from "../../core/frame"
import {
    decided, evaluateExactly, greedyAction, greedyPolicy, makeModel, maxDistance, oneHot, solveOptimal,
} from "./common"

// Mirrors python/rl/foundations/dynamic_programming.py.
// Smaller distances are drawn at this level, because log 0 does not exist.
const FLOOR = 1e-6

export function* run(ctx: RunContext): Generator<Frame, void, void> {
    const p = ctx.params
    const model = makeModel(ctx)
    const {gamma} = model
    const method = p.s("method")
    const tol = p.n("tol")
    const maxSweeps = p.n("max_sweeps")
    const inPlace = method === "gauss_seidel"
    const order = inPlace && p.b("reverse") ? [...model.states].reverse() : model.states
    const limit = method === "modified" ? p.n("eval_sweeps") : method === "policy_iteration" ? maxSweeps : 0
    const best = solveOptimal(model).v

    let v = new Array<number>(model.nStates).fill(0)
    const actions = new Array<number>(model.nStates).fill(0)
    let sweeps = 0
    let improvements = 0
    let backups = 0

    // v = T v. Returns the largest change and whether the policy stayed the same.
    const greedySweep = (): {change: number; stable: boolean} => {
        const next = inPlace ? v : [...v]
        let change = 0
        let stable = true
        for (const s of order) {
            const q = model.actionValues(v, s)
            const a = greedyAction(q, actions[s])
            stable = stable && a === actions[s]
            actions[s] = a
            change = Math.max(change, Math.abs(q[a] - v[s]))
            next[s] = q[a]
            backups += model.nActions
        }
        v = next
        sweeps++
        improvements++
        return {change, stable}
    }

    // v = T_pi v for the current policy, one backup per state.
    const evaluationSweep = (): number => {
        const next = [...v]
        for (const s of order) {
            next[s] = model.backup(v, s, actions[s])
            backups++
        }
        const change = maxDistance(model, next, v)
        v = next
        sweeps++
        return change
    }

    const frame = (): Frame => {
        const error = maxDistance(model, v, best)
        // The policy a robot would run if planning stopped here.
        const policy = greedyPolicy(model, v, actions)
        const loss = maxDistance(model, evaluateExactly(model, oneHot(model, policy)), best)
        const bound = 2 * gamma * error / (1 - gamma)
        return {
            t: backups,
            metrics: {
                log_error: Math.log10(Math.max(error, FLOOR)),
                log_loss: Math.log10(Math.max(loss, FLOOR)),
                log_bound: Math.log10(Math.max(bound, FLOOR)),
                sweeps, improvements, start_value: v[model.start],
            },
            arrays: {v: [...v], arrows: decided(model, policy), best},
        }
    }

    yield frame()
    while (sweeps < maxSweeps) {
        const greedy = greedySweep()
        yield frame()
        // Policy iteration has just evaluated the old policy. If the greedy step keeps every
        // action, that policy is greedy for its own values and therefore optimal.
        if ((method === "policy_iteration" && greedy.stable && improvements > 1) || greedy.change <= tol) return
        for (let k = 0; k < limit; k++) {
            const change = evaluationSweep()
            yield frame()
            if (change <= tol) break
        }
    }
}
