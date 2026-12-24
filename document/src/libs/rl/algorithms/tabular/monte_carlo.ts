import {Frame, RunContext} from "../../core/frame"
import {argmax, epsilonGreedy} from "../../core/policy"
import {discountedReturns} from "../../core/returns"
import {Rng} from "../../core/rng"
import {GridWorld} from "../../envs/gridworld"
import {greedyPath, makeGrid, optimalQ, zeros} from "./common"

// Mirrors python/rl/tabular/monte_carlo.py.
interface Episode {
    states: number[]
    actions: number[]
    rewards: number[]
}

function rollout(world: GridWorld, act: (s: number) => number, rng: Rng, limit: number): Episode {
    const out: Episode = {states: [], actions: [], rewards: []}
    let s = world.reset()
    for (let k = 0; k < limit; k++) {
        const a = act(s)
        const {state, reward, terminated} = world.step(a, rng)
        out.states.push(s)
        out.actions.push(a)
        out.rewards.push(reward)
        s = state
        if (terminated) break
    }
    return out
}

export function* run(ctx: RunContext): Generator<Frame, void, void> {
    yield* ctx.params.s("task") === "control" ? control(ctx) : evaluate(ctx)
}

function* control(ctx: RunContext): Generator<Frame, void, void> {
    const {params: p, rng} = ctx
    const world = makeGrid(ctx)
    const gamma = p.n("gamma")
    const epsilon = p.n("epsilon")
    const alpha = p.n("alpha")
    const firstVisit = p.b("first_visit")
    const q = zeros(world.nStates, world.nActions)
    const count = zeros(world.nStates, world.nActions)

    for (let episode = 1; episode <= p.n("episodes"); episode++) {
        const {states, actions, rewards} = rollout(
            world, (s) => epsilonGreedy(q[s], epsilon, rng), rng, p.n("max_steps"))
        const returns = discountedReturns(rewards, gamma)
        const visits = new Array<number>(world.nStates).fill(0)
        const seen = new Set<number>()
        for (let t = 0; t < rewards.length; t++) {
            const [s, a] = [states[t], actions[t]]
            visits[s]++
            const pair = s * world.nActions + a
            if (firstVisit && seen.has(pair)) continue
            seen.add(pair)
            count[s][a]++
            const step = alpha > 0 ? alpha : 1 / count[s][a]
            q[s][a] += step * (returns[t] - q[s][a])
        }

        yield {
            t: episode,
            metrics: {
                return: rewards.reduce((x, y) => x + y, 0),
                steps: rewards.length,
                start_value: Math.max(...q[world.start]),
            },
            arrays: {q: q.flat(), path: greedyPath(world, q), visits},
        }
    }
}

// Value of the start under the optimal policy, from episodes of an epsilon-soft one.
function* evaluate(ctx: RunContext): Generator<Frame, void, void> {
    const {params: p, rng} = ctx
    const world = makeGrid(ctx)
    const gamma = p.n("gamma")
    const epsilon = p.n("epsilon")
    const firstVisit = p.b("first_visit")
    const limit = p.n("max_steps")
    const runs = p.n("runs")
    const qStar = optimalQ(world, gamma)
    const target = qStar.map((row) => argmax(row))
    const truth = Math.max(...qStar[world.start])

    // Per run: number of returns, sum of rho, sum of rho * G; and count, sum of G on-policy.
    const off = zeros(runs, 3)
    const on = zeros(runs, 2)
    const behave = (s: number) => (rng.uniform() < epsilon ? rng.integer(world.nActions) : target[s])
    const greedyProb = 1 - epsilon + epsilon / world.nActions

    for (let episode = 1; episode <= p.n("episodes"); episode++) {
        for (let k = 0; k < runs; k++) {
            const {states, actions, rewards} = rollout(world, behave, rng, limit)
            let g = 0
            let rho = 1
            for (let t = rewards.length - 1; t >= 0; t--) {
                g = rewards[t] + gamma * g
                // The target policy is deterministic: any other action has probability 0.
                rho *= actions[t] === target[states[t]] ? 1 / greedyProb : 0
                // The episode starts at `start`, so its first visit is t = 0.
                if (t === 0 || (!firstVisit && states[t] === world.start)) {
                    off[k][0]++
                    off[k][1] += rho
                    off[k][2] += rho * g
                }
            }

            const plain = rollout(world, (s) => target[s], rng, limit)
            discountedReturns(plain.rewards, gamma).forEach((ret, t) => {
                if (t === 0 || (!firstVisit && plain.states[t] === world.start)) {
                    on[k][0]++
                    on[k][1] += ret
                }
            })
        }

        const ordinary = off.map(([n, , rg]) => rg / n)
        const weighted = off.map(([, w, rg]) => (w > 0 ? rg / w : 0))
        const onPolicy = on.map(([n, g]) => g / n)
        yield {
            t: episode,
            metrics: {
                rms_ordinary: rms(ordinary, truth),
                rms_weighted: rms(weighted, truth),
                rms_on_policy: rms(onPolicy, truth),
            },
            arrays: {ordinary, weighted, on_policy: onPolicy, truth: [truth]},
        }
    }
}

const rms = (estimates: number[], truth: number): number =>
    Math.sqrt(estimates.reduce((sum, v) => sum + (v - truth) ** 2, 0) / estimates.length)
