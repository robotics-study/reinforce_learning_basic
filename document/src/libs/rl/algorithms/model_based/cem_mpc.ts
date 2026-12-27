import {Frame, RunContext} from "../../core/frame"
import {Params} from "../../core/params"
import {argmax} from "../../core/policy"
import {Rng} from "../../core/rng"
import {Pendulum} from "../../envs/control"
import {MLP} from "../../nn/layers"
import {Adam} from "../../nn/optim"
import {noGrad, Tensor} from "../../nn/tensor"

// The state is (angle, angular velocity). Networks predict its change in these units, which
// brings both outputs to a similar size.
const DELTA_SCALE = [0.5, 1.5]
const LOG_VAR_MIN = -10
const LOG_VAR_MAX = 0.5
const OPEN_LOOP_STEPS = 20            // decisions in each open-loop prediction that is compared with reality

const clamp = (x: number, low: number, high: number) => Math.min(high, Math.max(low, x))
const mean = (xs: ArrayLike<number>) => {
    let sum = 0
    for (let i = 0; i < xs.length; i++) sum += xs[i]
    return sum / xs.length
}

// Several states side by side: th[i], w[i].
interface States {
    th: Float64Array
    w: Float64Array
}
// (states of one particle per candidate, actions, step index, particle) -> next states
type Dynamics = (s: States, action: Float64Array, t: number, particle: number) => States

// Network input. Cosine and sine take the same value after a full turn.
const features = (th: number, w: number, action: number): number[] => [Math.cos(th), Math.sin(th), w / 8, action]

// The task's reward, which PETS assumes to be known.
export function reward(th: number, w: number, action: number): number {
    const turn = th / (2 * Math.PI) + 0.5
    const err = (turn - Math.floor(turn)) * 2 * Math.PI - Math.PI
    const u = Pendulum.MAX_TORQUE * action
    return -(err * err + 0.1 * w * w + 0.001 * u * u) / 10
}

// Mean and log variance. Softplus keeps the log variance between its bounds smoothly.
function split(out: Tensor): [Tensor, Tensor] {
    const high = out.selectCols(2, 4).sub(LOG_VAR_MAX).neg().softplus().neg().add(LOG_VAR_MAX)
    return [out.selectCols(0, 2), high.sub(LOG_VAR_MIN).softplus().add(LOG_VAR_MIN)]
}

// Gaussian negative log-likelihood up to a constant.
export function nll(net: MLP, x: Tensor, y: Tensor): Tensor {
    const [mu, logVar] = split(net.forward(x))
    return mu.sub(y).square().mul(logVar.neg().exp()).add(logVar).mean()
}

// Mean next state and standard deviation, in physical units.
export function predict(net: MLP, s: States, action: Float64Array): {next: States; std: States} {
    const n = action.length
    const x = new Float64Array(4 * n)
    for (let i = 0; i < n; i++) x.set(features(s.th[i], s.w[i], action[i]), 4 * i)
    const [mu, logVar] = noGrad(() => split(net.forward(new Tensor(n, 4, x))))
    const std = (i: number) => Math.exp(0.5 * logVar.data[i])
    return {
        next: {
            th: s.th.map((v, i) => v + mu.data[2 * i] * DELTA_SCALE[0]),
            w: s.w.map((v, i) => v + mu.data[2 * i + 1] * DELTA_SCALE[1]),
        },
        std: {
            th: s.th.map((_, i) => std(2 * i) * DELTA_SCALE[0]),
            w: s.w.map((_, i) => std(2 * i + 1) * DELTA_SCALE[1]),
        },
    }
}

// The simulator's own equations, for comparison with a perfect model.
export function trueDynamics(repeat: number): Dynamics {
    return (s, action) => {
        const th = s.th.slice()
        const w = s.w.slice()
        for (let k = 0; k < repeat; k++) {
            for (let i = 0; i < th.length; i++) {
                w[i] = clamp(w[i] + (15 * Math.sin(th[i]) + 6 * action[i]) * 0.05, -8, 8)
                th[i] += w[i] * 0.05
            }
        }
        return {th, w}
    }
}

// Trajectory sampling: each particle keeps its network for the whole rollout. All candidates
// share noise[t][particle], so they are compared with the same random numbers.
function learnedDynamics(nets: MLP[], noise: number[][][]): Dynamics {
    return (s, action, t, particle) => {
        const {next, std} = predict(nets[particle], s, action)
        const [a, b] = noise[t][particle]
        return {th: next.th.map((v, i) => v + std.th[i] * a), w: next.w.map((v, i) => v + std.w[i] * b)}
    }
}

// Predicted return of each action sequence, averaged over the particles.
export function evaluate(dynamics: Dynamics, members: number, start: number[], plans: number[][]): number[] {
    const n = plans.length
    const total = new Array<number>(n).fill(0)
    const actions = plans[0].map((_, t) => Float64Array.from(plans, (row) => row[t]))
    for (let e = 0; e < members; e++) {
        let s: States = {th: new Float64Array(n).fill(start[0]), w: new Float64Array(n).fill(start[1])}
        actions.forEach((action, t) => {
            s = dynamics(s, action, t, e)
            for (let i = 0; i < n; i++) total[i] += reward(s.th[i], s.w[i], action[i]) / members
        })
    }
    return total
}

// Improve an action sequence. `guess` is the previous plan shifted by one decision.
export function plan(p: Params, score: (plans: number[][]) => number[], guess: number[], rng: Rng): number[] {
    const n = p.n("population")
    const kind = p.s("planner")
    let mu = guess
    let std = guess.map(() => p.n("init_std"))
    let bestScore = -Infinity
    for (let it = 0; it < p.n("plan_iters"); it++) {
        const plans = Array.from({length: n}, () => mu.map((m, t) =>
            (kind === "random" ? rng.uniform(-1, 1) : clamp(m + std[t] * rng.gaussian(), -1, 1))))
        const value = score(plans)
        if (kind === "cem") {            // refit the sampling distribution to the best candidates
            const elite = value.map((_, i) => i).sort((i, j) => value[j] - value[i])
                .slice(0, p.n("elites")).map((i) => plans[i])
            const m = mu.map((_, t) => mean(elite.map((row) => row[t])))
            std = m.map((c, t) => Math.sqrt(mean(elite.map((row) => (row[t] - c) ** 2))))
            mu = m
        } else if (kind === "mppi") {    // weight every candidate by its exponentiated return
            const top = Math.max(...value)
            const weight = value.map((v) => Math.exp((v - top) / p.n("temperature")))
            const sum = weight.reduce((s, w) => s + w, 0)
            mu = mu.map((_, t) => plans.reduce((s, row, i) => s + weight[i] * row[t], 0) / sum)
        } else {                         // random shooting: keep the best sequence seen so far
            const k = argmax(value)
            if (value[k] > bestScore) [mu, bestScore] = [plans[k], value[k]]
        }
    }
    return mu
}

// Angles predicted open loop from every OPEN_LOOP_STEPS-th state with the actions really taken, one row
// per (start, member), and the RMS angle error at each step ahead.
function openLoop(nets: MLP[], exact: Dynamics, states: number[][], actions: number[]): {predicted: number[]; error: number[]} {
    const predicted: number[] = []
    const square = new Array<number>(OPEN_LOOP_STEPS + 1).fill(0)
    let rows = 0
    for (let t0 = 0; t0 + OPEN_LOOP_STEPS <= actions.length; t0 += OPEN_LOOP_STEPS) {
        for (let e = 0; e < Math.max(1, nets.length); e++) {
            let s: States = {th: Float64Array.of(states[t0][0]), w: Float64Array.of(states[t0][1])}
            for (let k = 0; k <= OPEN_LOOP_STEPS; k++) {
                predicted.push(s.th[0])
                square[k] += (s.th[0] - states[t0 + k][0]) ** 2
                if (k === OPEN_LOOP_STEPS) break
                const action = Float64Array.of(actions[t0 + k])
                s = nets.length ? predict(nets[e], s, action).next : exact(s, action, k, 0)
            }
            rows++
        }
    }
    return {predicted, error: square.map((x) => Math.sqrt(x / rows))}
}

// Mirrors python/rl/model_based/cem_mpc.py.
export function* run(ctx: RunContext): Generator<Frame, void, void> {
    const p = ctx.params
    const rng = ctx.rng
    const env = new Pendulum()
    const repeat = p.n("repeat")
    const horizon = p.n("horizon")
    const learned = p.s("model") === "learned"
    const members = learned ? p.n("ensemble") : 1
    const nets = Array.from({length: members}, () => new MLP([4, p.n("hidden"), p.n("hidden"), 4], rng))
    const opts = nets.map((net) => new Adam(net.params, p.n("lr")))
    const inputs: number[][] = []
    const targets: number[][] = []
    const resampled: number[][] = nets.map(() => [])       // bootstrap data set of each network

    for (let episode = 0; episode < p.n("episodes"); episode++) {
        // Act for one episode with the models of the previous one.
        env.reset(rng)
        let guess = new Array<number>(horizon).fill(0)
        const states = [[env.th, env.w]]
        const actions: number[] = []
        let poses = env.pose()
        let ret = 0
        let over = false
        while (!over) {
            let action: number
            if (learned && episode === 0) {
                action = rng.uniform(-1, 1)
            } else {
                const dynamics = learned
                    ? learnedDynamics(nets, Array.from({length: horizon},
                        () => nets.map(() => [rng.gaussian(), rng.gaussian()])))
                    : trueDynamics(repeat)
                const start = states[states.length - 1]
                const best = plan(p, (plans) => evaluate(dynamics, members, start, plans), guess, rng)
                action = best[0]                            // execute one action, then plan again
                guess = [...best.slice(1), 0]
            }
            for (let k = 0; k < repeat && !over; k++) {
                const out = env.step([action])
                if (p.n("noise") > 0) env.w = clamp(env.w + p.n("noise") * rng.gaussian(), -8, 8)
                ret += out.reward
                poses = poses.concat(env.pose())
                over = out.over
            }
            states.push([env.th, env.w])
            actions.push(action)
        }

        // Compare open-loop predictions with what happened, before training on it.
        const {predicted, error} = openLoop(learned ? nets : [], trueDynamics(repeat), states, actions)
        const before: States = {
            th: Float64Array.from(actions, (_, i) => states[i][0]), w: Float64Array.from(actions, (_, i) => states[i][1]),
        }
        const oneStep = nets.map((net) => predict(net, before, Float64Array.from(actions)))
        const spread = actions.map((_, i) => {
            const center = mean(oneStep.map((o) => o.next.w[i]))
            return Math.sqrt(mean(oneStep.map((o) => (o.next.w[i] - center) ** 2)))
        })
        yield {
            t: episode + 1,
            metrics: {
                return: ret, error_first: error[1], error_last: error[OPEN_LOOP_STEPS],
                epistemic: learned ? mean(spread) : 0,
                aleatoric: learned ? mean(oneStep.map((o) => mean(o.std.w))) : 0,
            },
            arrays: {poses, angles: states.map(([th]) => th), predicted, error},
        }

        if (!learned) continue
        const base = inputs.length
        actions.forEach((a, i) => {
            const [[th, w], [th2, w2]] = [states[i], states[i + 1]]
            inputs.push(features(th, w, a))
            targets.push([(th2 - th) / DELTA_SCALE[0], (w2 - w) / DELTA_SCALE[1]])
        })
        for (const index of resampled) {
            for (let k = 0; k < actions.length; k++) index.push(base + rng.integer(actions.length))
        }
        nets.forEach((net, e) => {
            for (let k = 0; k < p.n("updates"); k++) {
                const pick = Array.from({length: p.n("batch")}, () => resampled[e][rng.integer(resampled[e].length)])
                const x = Tensor.fromRows(pick.map((i) => inputs[i]))
                opts[e].step(nll(net, x, Tensor.fromRows(pick.map((i) => targets[i]))))
            }
        })
    }
}
