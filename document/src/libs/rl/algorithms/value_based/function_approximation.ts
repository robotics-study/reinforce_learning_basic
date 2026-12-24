import {Frame, RunContext} from "../../core/frame"
import {epsilonGreedy} from "../../core/policy"
import {MountainCar} from "../../envs/mountain_car"

// Several grids over a box, each shifted by a fraction of a tile.
export class TileCoder {
    readonly size: number
    private side: number

    constructor(readonly tilings: number, private tiles: number, private low: number[], private high: number[]) {
        this.side = tiles + 1       // a shifted grid needs one more tile to cover the box
        this.size = tilings * this.side * this.side
    }

    // Indices of the features that are 1 at s: exactly one per tiling.
    active(s: number[]): number[] {
        const [x, y] = s.map((v, d) => (v - this.low[d]) / (this.high[d] - this.low[d]) * this.tiles)
        return Array.from({length: this.tilings}, (_, k) => {
            // Shifting the axes by 1 and 3 units avoids the diagonal artifacts of equal shifts.
            const i = Math.min(Math.floor(x + k / this.tilings), this.tiles)
            const j = Math.min(Math.floor(y + (3 * k % this.tilings) / this.tilings), this.tiles)
            return (k * this.side + i) * this.side + j
        })
    }
}

// Episodic semi-gradient Sarsa.
function* mountainCar(ctx: RunContext): Generator<Frame, void, void> {
    const p = ctx.params
    const rng = ctx.rng
    const env = new MountainCar(p.n("max_steps"))
    const low = [MountainCar.X_MIN, -MountainCar.V_MAX]
    const high = [MountainCar.X_GOAL, MountainCar.V_MAX]
    const coder = new TileCoder(p.n("tilings"), p.n("tiles"), low, high)
    // Zero is optimistic, because every true value is negative. Untried actions look better.
    const w = Array.from({length: env.nActions}, () => new Float64Array(coder.size))
    const alpha = p.n("alpha") / coder.tilings
    const gamma = p.n("gamma")
    const epsilon = p.n("epsilon")
    const values = (active: number[]) => w.map((row) => active.reduce((sum, i) => sum + row[i], 0))

    const cells = 24
    const centers = low.map((lo, d) => Array.from({length: cells}, (_, k) => lo + (high[d] - lo) * (k + 0.5) / cells))
    for (let episode = 1; episode <= p.n("episodes"); episode++) {
        let x = coder.active(env.reset(rng))
        let a = epsilonGreedy(values(x), epsilon, rng)
        const path = env.pose()
        for (;;) {
            const out = env.step([a])
            path.push(...env.pose())
            const q = values(x)[a]
            let target = out.reward
            let x2 = x
            let a2 = a
            if (!out.terminated) {
                x2 = coder.active(out.obs)
                const q2 = values(x2)
                a2 = epsilonGreedy(q2, epsilon, rng)
                target += gamma * q2[a2]
            }
            // The gradient of q is 1 for active features and 0 elsewhere.
            for (const i of x) w[a][i] += alpha * (target - q)
            if (out.over) break
            x = x2
            a = a2
        }

        const cost = centers[1].flatMap((pv) => centers[0].map((px) => -Math.max(...values(coder.active([px, pv])))))
        yield {t: episode, metrics: {steps: env.t, max_cost: Math.max(...cost)}, arrays: {cost, path}}
    }
}

// Rows are states. With shared weights v(i) = 2 w_i + w_8 for i <= 6, v(7) = w_7 + 2 w_8.
export function bairdFeatures(approximate: boolean): number[][] {
    return Array.from({length: 7}, (_, i) => {
        const row = new Array<number>(approximate ? 8 : 7).fill(0)
        row[i] = approximate && i < 6 ? 2 : 1
        if (approximate) row[7] = i < 6 ? 1 : 2
        return row
    })
}

const dot = (a: number[], b: number[]) => a.reduce((sum, v, i) => sum + v * b[i], 0)

// Semi-gradient TD(0) with importance sampling. Every reward and true value is 0.
// The solid action leads to state 7, the dashed one to a random upper state. The target
// policy always takes solid; the behaviour policy takes it with probability 1/7.
function* baird(ctx: RunContext): Generator<Frame, void, void> {
    const p = ctx.params
    const rng = ctx.rng
    const [alpha, beta, gamma] = [p.n("alpha"), p.n("beta"), p.n("gamma")]
    const offPolicy = p.b("off_policy")
    const x = bairdFeatures(p.b("approximate"))
    // Both feature sets start from the same values: 3 in the upper states, 12 in state 7.
    let w = p.b("approximate") ? [1, 1, 1, 1, 1, 1, 10, 1] : [3, 3, 3, 3, 3, 3, 12]
    let h = w.map(() => 0)          // second weight vector of TDC

    let s = offPolicy ? rng.integer(7) : 6      // the target policy stays in state 7
    for (let step = 1; step <= p.n("steps"); step++) {
        const solid = !offPolicy || rng.uniform() < 1 / 7
        const s2 = solid ? 6 : rng.integer(6)
        const rho = !offPolicy ? 1 : solid ? 7 : 0
        const [now, next] = [x[s], x[s2]]
        if (p.b("bootstrap")) {
            const delta = gamma * dot(next, w) - dot(now, w)
            const guess = dot(now, h)
            const known = p.b("correction") ? guess : 0
            w = w.map((v, i) => v + alpha * rho * (delta * now[i] - gamma * known * next[i]))
            h = h.map((v, i) => v + beta * rho * (delta - guess) * now[i])
        } else {                    // every reward is 0, so the return is 0 under any policy
            const error = 0 - dot(now, w)
            w = w.map((v, i) => v + alpha * error * now[i])
        }
        s = s2

        if (step % 20 === 0) {
            const v = x.map((row) => dot(row, w))
            // Weighted by how often the data visit each state: uniform, or state 7 only.
            const error = offPolicy ? Math.sqrt(dot(v, v) / 7) : Math.abs(v[6])
            yield {
                t: step,
                metrics: {error, log_error: Math.log10(Math.max(error, 1e-12))},
                arrays: {values: v, weights: w},
            }
        }
    }
}

// Mirrors python/rl/value_based/function_approximation.py.
export function* run(ctx: RunContext): Generator<Frame, void, void> {
    yield* ctx.params.s("problem") === "baird" ? baird(ctx) : mountainCar(ctx)
}
