import {Frame, RunContext} from "../../core/frame"
import {argmax, epsilonGreedy} from "../../core/policy"
import {greedyPath, makeGrid, zeros} from "./common"

// Mirrors python/rl/tabular/q_learning.py.
export function* run(ctx: RunContext): Generator<Frame, void, void> {
    const p = ctx.params
    const rng = ctx.rng
    const world = makeGrid(ctx)
    const alpha = p.n("alpha")
    const gamma = p.n("gamma")
    const epsilon = p.n("epsilon")
    const double = p.b("double")
    const qa = zeros(world.nStates, world.nActions)
    // Plain Q-learning selects and evaluates with the same table.
    const qb = double ? zeros(world.nStates, world.nActions) : qa

    for (let episode = 1; episode <= p.n("episodes"); episode++) {
        let s = world.reset()
        let ret = 0
        let steps = 0
        const visits = new Array<number>(world.nStates).fill(0)
        for (let k = 0; k < p.n("max_steps"); k++) {
            visits[s]++
            const a = epsilonGreedy(qa[s].map((x, i) => x + qb[s][i]), epsilon, rng)
            const out = world.step(a, rng)

            // Double Q-learning은 갱신할 표를 동전으로 정한다. 그 표가 다음 행동을 고르고
            // 다른 표가 값을 매기므로, 우연히 큰 추정치 하나가 두 역할을 겸하지 못한다.
            const [upd, other] = !double || rng.uniform() < 0.5 ? [qa, qb] : [qb, qa]
            const bootstrap = out.terminated ? 0 : other[out.state][argmax(upd[out.state])]
            upd[s][a] += alpha * (out.reward + gamma * bootstrap - upd[s][a])

            ret += out.reward
            steps++
            s = out.state
            if (out.terminated) break
        }

        const q = qa.map((row, i) => row.map((x, j) => (x + qb[i][j]) / 2))
        yield {
            t: episode,
            metrics: {return: ret, steps, start_value: Math.max(...q[world.start])},
            arrays: {q: q.flat(), path: greedyPath(world, q), visits},
        }
    }
}
