import {Frame, RunContext} from "../../core/frame"
import {discountedReturns} from "../../core/returns"
import {RandomWalk} from "../../envs/random_walk"
import {zeros} from "./common"

// Mirrors python/rl/tabular/td_learning.py. Tables have an entry for both terminal states.
// It is never updated and stays 0, so a bootstrap from a terminal state adds nothing.

// The update of S_t needs R_{t+n}, so it happens n - 1 steps late, always in order of t.
export function nStep(v: number[], states: number[], rewards: number[], alpha: number, gamma: number, n: number) {
    const end = rewards.length
    for (let t = 0; t < end; t++) {
        const stop = Math.min(t + n, end)
        let g = gamma ** (stop - t) * v[states[stop]]
        for (let k = t; k < stop; k++) g += gamma ** (k - t) * rewards[k]
        v[states[t]] += alpha * (g - v[states[t]])
    }
}

// Forward view. It needs the whole episode, and all targets use the values before it.
export function lambdaReturn(
    v: number[], states: number[], rewards: number[], alpha: number, gamma: number, lam: number,
) {
    const old = [...v]
    let g = 0
    for (let t = rewards.length - 1; t >= 0; t--) {
        g = rewards[t] + gamma * ((1 - lam) * old[states[t + 1]] + lam * g)
        v[states[t]] += alpha * (g - old[states[t]])
    }
}

// Backward view with an accumulating trace, which is returned for drawing.
export function tdLambda(
    v: number[], states: number[], rewards: number[], alpha: number, gamma: number, lam: number, offline: boolean,
): number[] {
    const z = new Array<number>(v.length).fill(0)
    const source = offline ? [...v] : v
    rewards.forEach((r, t) => {
        const delta = r + gamma * source[states[t + 1]] - source[states[t]]
        for (let s = 0; s < z.length; s++) z[s] *= gamma * lam
        z[states[t]] += 1
        for (let s = 0; s < z.length; s++) v[s] += alpha * delta * z[s]
    })
    return z
}

// The dutch trace and two correction terms reproduce the online forward view exactly.
export function trueOnline(
    v: number[], states: number[], rewards: number[], alpha: number, gamma: number, lam: number,
): number[] {
    const z = new Array<number>(v.length).fill(0)
    let old = 0
    rewards.forEach((r, t) => {
        const s = states[t]
        const value = v[s]
        const next = v[states[t + 1]]
        const delta = r + gamma * next - value
        for (let i = 0; i < z.length; i++) z[i] *= gamma * lam
        z[s] += 1 - alpha * z[s]
        for (let i = 0; i < z.length; i++) v[i] += alpha * (delta + value - old) * z[i]
        v[s] -= alpha * (value - old)
        old = next
    })
    return z
}

export function* run(ctx: RunContext): Generator<Frame, void, void> {
    yield* ctx.params.s("task") === "online" ? online(ctx) : batch(ctx)
}

function* online(ctx: RunContext): Generator<Frame, void, void> {
    const {params: p, rng} = ctx
    const walk = new RandomWalk(p.n("states"))
    const method = p.s("method")
    const [alpha, gamma, lam] = [p.n("alpha"), p.n("gamma"), p.n("lam")]
    const truth = walk.trueValues()
    const tables = zeros(p.n("runs"), truth.length)

    for (let episode = 1; episode <= p.n("episodes"); episode++) {
        let trace = new Array<number>(truth.length).fill(0)
        tables.forEach((v, k) => {
            // Actions do not depend on v, so a seed gives every method the same episodes.
            const {states, rewards} = walk.episode(rng)
            let z = new Array<number>(truth.length).fill(0)
            if (method === "n_step") nStep(v, states, rewards, alpha, gamma, p.n("n"))
            else if (method === "lambda_return") lambdaReturn(v, states, rewards, alpha, gamma, lam)
            else if (method === "td_lambda") z = tdLambda(v, states, rewards, alpha, gamma, lam, p.b("offline"))
            else z = trueOnline(v, states, rewards, alpha, gamma, lam)
            if (k === 0) trace = z
        })
        yield {
            t: episode,
            metrics: {rms: mean(tables.map((v) => rms(v, truth)))},
            arrays: {v: [...tables[0]], truth, trace},
        }
    }
}

// Values that TD(0) and Monte Carlo reach when all episodes so far are replayed forever.
function* batch(ctx: RunContext): Generator<Frame, void, void> {
    const {params: p, rng} = ctx
    const walk = new RandomWalk(p.n("states"))
    const gamma = p.n("gamma")
    const runs = p.n("runs")
    const truth = walk.trueValues()
    const td = zeros(runs, truth.length)
    const mc = zeros(runs, truth.length)
    // counts[run][s] = [times the walk went left from s, times it went right]
    const counts = Array.from({length: runs}, () => zeros(truth.length, 2))
    const sums = zeros(runs, truth.length)

    for (let episode = 1; episode <= p.n("episodes"); episode++) {
        for (let k = 0; k < runs; k++) {
            const {states, rewards} = walk.episode(rng)
            discountedReturns(rewards, gamma).forEach((g, t) => {
                counts[k][states[t]][states[t + 1] > states[t] ? 1 : 0]++
                sums[k][states[t]] += g
            })
            for (let s = 1; s <= walk.n; s++) {
                const visits = counts[k][s][0] + counts[k][s][1]
                mc[k][s] = visits ? sums[k][s] / visits : 0
            }
            batchTd(td[k], counts[k], gamma)
        }
        yield {
            t: episode,
            metrics: {
                rms_td: mean(td.map((v) => rms(v, truth))),
                rms_mc: mean(mc.map((v) => rms(v, truth))),
            },
            arrays: {v: [...td[0]], v_mc: [...mc[0]], truth},
        }
    }
}

// Repeat the summed TD(0) update over the batch until it stops changing. The sum over
// transitions only depends on how often each one occurred, so a sweep costs O(states)
// however many episodes have been collected.
export function batchTd(v: number[], counts: number[][], gamma: number, tol = 1e-8) {
    const n = v.length - 2
    const step = 1 / Math.max(...counts.map(([left, right]) => left + right))
    let change = 1
    while (change > tol) {
        const total = new Array<number>(v.length).fill(0)
        for (let s = 1; s <= n; s++) {
            const [left, right] = counts[s]
            total[s] = left * ((s === 1 ? -1 : 0) + gamma * v[s - 1] - v[s])
                + right * ((s === n ? 1 : 0) + gamma * v[s + 1] - v[s])
        }
        change = Math.max(...total.map(Math.abs)) * step
        total.forEach((d, s) => { v[s] += step * d })
    }
}

const mean = (xs: number[]): number => xs.reduce((a, b) => a + b, 0) / xs.length

function rms(v: number[], truth: number[]): number {
    const n = truth.length - 2
    let sum = 0
    for (let s = 1; s <= n; s++) sum += (v[s] - truth[s]) ** 2
    return Math.sqrt(sum / n)
}
