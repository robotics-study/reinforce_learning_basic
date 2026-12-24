import {Frame, RunContext} from "../../core/frame"
import {epsilonGreedy} from "../../core/policy"
import {Rng} from "../../core/rng"
import {GridWorld} from "../../envs/gridworld"
import {greedyPath, makeGrid, policyProbs, zeros} from "./common"

// Mirrors python/rl/tabular/sarsa.py. Q-learning runs beside Sarsa and Expected Sarsa with
// the same settings. The three differ only in `bootstrap`.
const METHODS = ["sarsa", "expected", "q_learning"] as const
type Method = typeof METHODS[number]

// Value of the next state, given its row of the table and the action chosen there.
function bootstrap(method: Method, row: number[], nextAction: number, epsilon: number): number {
    if (method === "sarsa") return row[nextAction]
    if (method === "expected") {
        const probs = policyProbs(row, epsilon)
        return row.reduce((sum, v, a) => sum + probs[a] * v, 0)
    }
    return Math.max(...row)
}

interface Settings {
    alpha: number
    gamma: number
    epsilon: number
    limit: number
}

function learnEpisode(method: Method, world: GridWorld, q: number[][], rng: Rng, set: Settings): number {
    const {alpha, gamma, epsilon, limit} = set
    let s = world.reset()
    let a = epsilonGreedy(q[s], epsilon, rng)
    let ret = 0
    for (let k = 0; k < limit; k++) {
        const {state: s2, reward, terminated} = world.step(a, rng)
        ret += reward
        // Sarsa has to know the next action before it updates. The others could choose it
        // afterwards; choosing here for all three keeps the comparison to the target alone.
        const a2 = epsilonGreedy(q[s2], epsilon, rng)
        const future = terminated ? 0 : bootstrap(method, q[s2], a2, epsilon)
        q[s][a] += alpha * (reward + gamma * future - q[s][a])
        s = s2
        a = a2
        if (terminated) break
    }
    return ret
}

export function* run(ctx: RunContext): Generator<Frame, void, void> {
    const {params: p, rng} = ctx
    const world = makeGrid(ctx)
    const runs = p.n("runs")
    const tables = Object.fromEntries(METHODS.map((m) =>
        [m, Array.from({length: runs}, () => zeros(world.nStates, world.nActions))]))

    for (let episode = 1; episode <= p.n("episodes"); episode++) {
        const set = {
            alpha: p.n("alpha"), gamma: p.n("gamma"), limit: p.n("max_steps"),
            epsilon: p.b("decay") ? p.n("epsilon") / episode : p.n("epsilon"),
        }
        const metrics: Frame["metrics"] = {}
        const arrays: Frame["arrays"] = {}
        for (const m of METHODS) {
            let total = 0
            for (const q of tables[m]) total += learnEpisode(m, world, q, rng, set)
            metrics[`return_${m}`] = total / runs
            arrays[`q_${m}`] = tables[m][0].flat()
            arrays[`path_${m}`] = greedyPath(world, tables[m][0])
        }
        yield {t: episode, metrics, arrays}
    }
}
