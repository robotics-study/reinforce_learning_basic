import {Frame, RunContext} from "../../core/frame"
import {Params} from "../../core/params"
import {argmax, epsilonGreedy} from "../../core/policy"
import {Rng} from "../../core/rng"

// Mirrors python/rl/foundations/bandit.py.
const BEST_MEAN = 0.7
const WORST_MEAN = 0.15

// Per arm: bar height, lower and upper end of the interval.
type View = [number[], number[], number[]]

interface Agent {
    select(rng: Rng): number
    update(a: number, r: number): void
    view(): View
}

// Epsilon-greedy on running estimates. `step` 0 means the sample average.
class ValueGreedy implements Agent {
    private q: number[]
    private n: number[]

    constructor(k: number, private epsilon: number, q0: number, private step: number) {
        this.q = new Array<number>(k).fill(q0)
        this.n = new Array<number>(k).fill(0)
    }

    select(rng: Rng): number {
        return epsilonGreedy(this.q, this.epsilon, rng)
    }

    update(a: number, r: number) {
        this.n[a]++
        this.q[a] += (this.step || 1 / this.n[a]) * (r - this.q[a])
    }

    view(): View {
        return [[...this.q], [...this.q], [...this.q]]
    }
}

class UCB1 implements Agent {
    private q: number[]
    private n: number[]
    private t = 0

    constructor(k: number, private rho: number) {
        this.q = new Array<number>(k).fill(0)
        this.n = new Array<number>(k).fill(0)
    }

    // An arm without data has an infinite bound, so every arm is pulled once first.
    private index(): number[] {
        return this.q.map((q, a) => (this.n[a] ? q + Math.sqrt(this.rho * Math.log(this.t) / this.n[a]) : Infinity))
    }

    select(rng: Rng): number {
        return argmax(this.index(), rng)
    }

    update(a: number, r: number) {
        this.t++
        this.n[a]++
        this.q[a] += (r - this.q[a]) / this.n[a]
    }

    view(): View {
        return [[...this.q], [...this.q], this.index()]
    }
}

// Gamma(shape, 1) for shape >= 1, by rejection (Marsaglia & Tsang, 2000).
function sampleGamma(shape: number, rng: Rng): number {
    const d = shape - 1 / 3
    const c = 1 / Math.sqrt(9 * d)
    for (;;) {
        const x = rng.gaussian()
        const v = (1 + c * x) ** 3
        // 1 - u lies in (0, 1], where the logarithm is finite.
        const u = 1 - rng.uniform()
        if (v > 0 && Math.log(u) < 0.5 * x * x + d - d * v + d * Math.log(v)) return d * v
    }
}

function sampleBeta(a: number, b: number, rng: Rng): number {
    const x = sampleGamma(a, rng)
    return x / (x + sampleGamma(b, rng))
}

// Beta(1, 1) prior on every success probability.
class Thompson implements Agent {
    private wins: number[]
    private losses: number[]

    constructor(k: number) {
        this.wins = new Array<number>(k).fill(1)
        this.losses = new Array<number>(k).fill(1)
    }

    select(rng: Rng): number {
        return argmax(this.wins.map((w, a) => sampleBeta(w, this.losses[a], rng)))
    }

    update(a: number, r: number) {
        if (r > 0) this.wins[a]++
        else this.losses[a]++
    }

    view(): View {
        const mean = this.wins.map((w, a) => w / (w + this.losses[a]))
        const sd = mean.map((m, a) => Math.sqrt(m * (1 - m) / (this.wins[a] + this.losses[a] + 1)))
        return [mean, mean.map((m, a) => Math.max(0, m - 2 * sd[a])), mean.map((m, a) => Math.min(1, m + 2 * sd[a]))]
    }
}

// Stochastic gradient ascent on the expected reward of a softmax policy.
class GradientBandit implements Agent {
    private h: number[]
    private pi: number[]
    private mean = 0
    private t = 0

    constructor(k: number, private step: number, private baseline: boolean) {
        this.h = new Array<number>(k).fill(0)
        this.pi = new Array<number>(k).fill(1 / k)
    }

    select(rng: Rng): number {
        return rng.categorical(this.pi)
    }

    update(a: number, r: number) {
        // The baseline holds earlier rewards only, so it does not depend on the action taken now.
        const advantage = this.baseline ? r - this.mean : r
        for (let i = 0; i < this.h.length; i++) {
            this.h[i] += this.step * advantage * ((i === a ? 1 : 0) - this.pi[i])
        }
        this.t++
        this.mean += (r - this.mean) / this.t
        const top = Math.max(...this.h)
        const weights = this.h.map((h) => Math.exp(h - top))
        const total = weights.reduce((x, y) => x + y, 0)
        this.pi = weights.map((w) => w / total)
    }

    view(): View {
        return [[...this.pi], [...this.pi], [...this.pi]]
    }
}

const makeAgents = (p: Params): Array<[string, () => Agent]> => {
    const k = p.n("arms")
    return [
        ["epsilon_greedy", () => new ValueGreedy(k, p.n("epsilon"), 0, 0)],
        ["optimistic", () => new ValueGreedy(k, 0, p.n("q0"), p.n("optimistic_step"))],
        ["ucb1", () => new UCB1(k, p.n("rho"))],
        ["thompson", () => new Thompson(k)],
        ["gradient", () => new GradientBandit(k, p.n("gradient_step"), p.b("baseline"))],
    ]
}

// One best arm, one arm exactly `gap` below it, the others further down, shuffled.
function drawMeans(k: number, gap: number, rng: Rng): number[] {
    const second = BEST_MEAN - gap
    const means = [BEST_MEAN, second]
    for (let i = 2; i < k; i++) means.push(rng.uniform(Math.min(WORST_MEAN, second), second))
    return rng.permutation(k).map((i) => means[i])
}

// Relative entropy kl(p, q) between two Bernoulli variables with success probabilities in (0, 1).
const bernoulliKl = (p: number, q: number): number =>
    p * Math.log(p / q) + (1 - p) * Math.log((1 - p) / (1 - q))

function laiRobbinsConstant(means: number[]): number {
    const best = Math.max(...means)
    return means.filter((m) => m < best).reduce((sum, m) => sum + (best - m) / bernoulliKl(m, best), 0)
}

export function* run(ctx: RunContext): Generator<Frame, void, void> {
    const p = ctx.params
    const master = ctx.rng
    const runs = p.n("runs")
    const k = p.n("arms")
    const means = drawMeans(k, p.n("gap"), master)
    const best = Math.max(...means)
    const constant = laiRobbinsConstant(means)

    // Every run owns its generator. Changing one agent then leaves the curves of the others alone.
    const lanes = makeAgents(p).map(([name, make]) => ({
        name,
        lane: Array.from({length: runs}, () => ({agent: make(), rng: new Rng(master.nextU32())})),
        pulls: new Array<number>(k).fill(0),         // summed over the runs
        firstPulls: new Array<number>(k).fill(0),    // in the run that the scene shows
    }))

    const every = p.n("frame_every")
    for (let t = every; t <= p.n("steps"); t += every) {
        const metrics: Record<string, number> = {lai_robbins: constant * Math.log(t)}
        for (const {name, lane, pulls, firstPulls} of lanes) {
            let optimal = 0
            lane.forEach(({agent, rng}, i) => {
                for (let j = 0; j < every; j++) {
                    const a = agent.select(rng)
                    agent.update(a, rng.uniform() < means[a] ? 1 : 0)
                    pulls[a]++
                    if (means[a] === best) optimal++
                    if (i === 0) firstPulls[a]++
                }
            })
            // Regret counts means, not sampled rewards, which removes the sampling noise.
            metrics[`regret_${name}`] = means.reduce((sum, m, a) => sum + (best - m) * pulls[a], 0) / runs
            metrics[`optimal_${name}`] = optimal / (runs * every)
        }

        const views = lanes.map(({lane}) => lane[0].agent.view())
        yield {
            t, metrics,
            arrays: {
                means: [...means],
                height: views.flatMap((v) => v[0]),
                low: views.flatMap((v) => v[1]),
                high: views.flatMap((v) => v[2]),
                pulls: lanes.flatMap((l) => l.firstPulls),
            },
        }
    }
}
