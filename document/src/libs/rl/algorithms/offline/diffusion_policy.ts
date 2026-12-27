import {Frame, RunContext} from "../../core/frame"
import {Rng} from "../../core/rng"
import {Pillar} from "../../envs/pillar"
import {copyParams, MLP, softUpdate} from "../../nn/layers"
import {Adam} from "../../nn/optim"
import {Tensor} from "../../nn/tensor"
import {decayed, mean, oneHot, pack, Point} from "./common"

const SHOWN = 12    // action sequences drawn from the start state for the picture of the denoising steps

const clip = (x: number) => Math.min(1, Math.max(-1, x))

// One demonstration: a random side, then waypoint steering with a little noise.
function demonstration(env: Pillar, rng: Rng): {obs: number[][]; actions: number[][]; points: number[]} {
    const yPass = rng.uniform() < 0.5 ? 5.2 : 0.8
    const route: Point[] = [[4.3, yPass], [5.7, yPass], Pillar.GOAL]
    const obs = [env.resetTo(Pillar.START[0], Pillar.START[1] + rng.uniform(-0.1, 0.1))]
    const actions: number[][] = []
    const points = env.pose()
    for (;;) {
        while (route.length > 1 && env.x > route[0][0] - 0.2) route.shift()
        const [dx, dy] = [route[0][0] - env.x, route[0][1] - env.y]
        const dist = Math.sqrt(dx * dx + dy * dy) + 1e-9
        const a = [0.9 * dx / dist + rng.gaussian(0, 0.05), 0.9 * dy / dist + rng.gaussian(0, 0.05)]
        const out = env.step(a)
        actions.push(a)
        points.push(env.x, env.y)
        if (out.over) return {obs, actions, points}
        obs.push(out.obs)
    }
}

// alpha_bar for k = 0..levels, the cosine schedule of Nichol & Dhariwal (2021).
function noiseSchedule(levels: number): number[] {
    const f = Array.from({length: levels + 1}, (_, k) => Math.cos((k / levels + 0.008) / 1.008 * Math.PI / 2) ** 2)
    const bar = [1]
    for (let k = 1; k <= levels; k++) bar.push(bar[k - 1] * Math.max(f[k] / f[k - 1], 0.001))  // beta <= 0.999
    return bar
}

function gaussians(rows: number, cols: number, rng: Rng): Tensor {
    const out = new Tensor(rows, cols)
    for (let i = 0; i < out.data.length; i++) out.data[i] = rng.gaussian()
    return out
}

// Reverse process. Returns the action sequences at every level, pure noise first.
function denoise(net: MLP, obs: Tensor, size: number, alphaBar: number[], rng: Rng): Tensor[] {
    const levels = alphaBar.length - 1
    let x = gaussians(obs.rows, size, rng)
    const history = [x]
    for (let k = levels; k > 0; k--) {
        const [ab, abPrev] = [alphaBar[k], alphaBar[k - 1]]
        const alpha = ab / abPrev
        const level = oneHot(new Array<number>(obs.rows).fill(k - 1), levels)
        const eps = net.predict(Tensor.concat([obs, x, level])).data
        const std = Math.sqrt((1 - abPrev) / (1 - ab) * (1 - alpha))
        const noise = k > 1 ? gaussians(obs.rows, size, rng).data : null
        x = new Tensor(obs.rows, size, x.data.map((v, i) => {
            // Commands lie in [-1, 1], so the estimate of the clean action sequence is clipped to that range.
            const clean = clip((v - Math.sqrt(1 - ab) * eps[i]) / Math.sqrt(ab))
            const center = (Math.sqrt(abPrev) * (1 - alpha) * clean + Math.sqrt(alpha) * (1 - abPrev) * v) / (1 - ab)
            return center + (noise ? std * noise[i] : 0)
        }))
        history.push(x)
    }
    return history
}

// Receding horizon control: predict an action sequence, execute its first actions, predict again.
function rolloutAll(predict: (obs: Tensor) => Tensor, starts: number[], execute: number) {
    const envs = starts.map(() => new Pillar())
    const obs = envs.map((env, i) => env.resetTo(Pillar.START[0], starts[i]))
    const points = envs.map((env) => env.pose())
    const success = envs.map(() => false)
    let active = envs.map((_, i) => i)
    while (active.length) {
        const sequences = predict(Tensor.fromRows(active.map((i) => obs[i])))
        active = active.filter((i, row) => {
            const sequence = sequences.row(row)
            for (let j = 0; j < execute; j++) {
                const out = envs[i].step([sequence[2 * j], sequence[2 * j + 1]])
                obs[i] = out.obs
                points[i].push(envs[i].x, envs[i].y)
                if (out.over) {
                    success[i] = out.reward > 0
                    return false
                }
            }
            return true
        })
    }
    return {points, success}
}

// Mirrors python/rl/offline/diffusion_policy.py.
export function* run(ctx: RunContext): Generator<Frame, void, void> {
    const p = ctx.params
    const rng = ctx.rng
    const env = new Pillar()
    const [size, levels, batch] = [2 * p.n("horizon"), p.n("levels"), p.n("batch")]
    const execute = Math.min(p.n("execute"), p.n("horizon"))
    const diffusion = p.s("policy") === "diffusion"

    const allObs: number[][] = []
    const allSequences: number[][] = []
    const demos: number[][] = []
    for (let k = 0; k < p.n("demos"); k++) {
        const {obs, actions, points} = demonstration(env, rng)
        demos.push(points)
        const padded = actions.flat().map(clip).concat(new Array<number>(size).fill(0))
        obs.forEach((o, t) => {
            allObs.push(o)
            allSequences.push(padded.slice(2 * t, 2 * t + size))
        })
    }

    const h = p.n("hidden")
    const sizes = [env.obsDim + (diffusion ? size + levels : 0), h, h, size]
    const net = new MLP(sizes, rng)
    // Samples come from a running average of the weights, which moves less than the last iterate.
    const smooth = new MLP(sizes, rng)
    copyParams(smooth.params, net.params)
    const opt = new Adam(net.params, p.n("lr"))
    const alphaBar = noiseSchedule(levels)
    const starts = Array.from({length: p.n("tests")}, () => Pillar.START[1] + rng.uniform(-0.1, 0.1))
    const first = env.resetTo(Pillar.START[0], Pillar.START[1])
    const here = Tensor.fromRows(Array.from({length: SHOWN}, () => first))
    const [demoPoints, demoLengths] = pack(demos)

    const predict = (obs: Tensor): Tensor => {
        if (!diffusion) return smooth.predict(obs)
        return denoise(smooth, obs, size, alphaBar, rng)[levels]
    }

    for (let step = 1; step <= p.n("updates"); step++) {
        const idx = Array.from({length: batch}, () => rng.integer(allObs.length))
        const obsB = Tensor.fromRows(idx.map((i) => allObs[i]))
        const seqB = Tensor.fromRows(idx.map((i) => allSequences[i]))
        let input = obsB
        let want = seqB
        if (diffusion) {
            const ks = idx.map(() => 1 + rng.integer(levels))
            want = gaussians(batch, size, rng)
            const signal = Tensor.column(ks.map((k) => Math.sqrt(alphaBar[k])))
            const spread = Tensor.column(ks.map((k) => Math.sqrt(1 - alphaBar[k])))
            const noisy = seqB.mul(signal).add(want.mul(spread))
            input = Tensor.concat([obsB, noisy, oneHot(ks.map((k) => k - 1), levels)])
        }
        const loss = net.forward(input).sub(want).square().mean()
        opt.lr = decayed(p.n("lr"), step, p.n("updates"))
        opt.step(loss)
        softUpdate(smooth.params, net.params, p.n("averaging"))

        if (step % p.n("eval_every") === 0) {
            const {points, success} = rolloutAll(predict, starts, execute)
            const [trails, lengths] = pack(points)
            const history = diffusion ? denoise(smooth, here, size, alphaBar, rng) : [predict(here)]
            const passed = points.filter((_, i) => success[i]).map((t) => {
                const ys = t.filter((_, j) => j % 2 === 1)
                return Number(Math.max(...ys) - 3 > 3 - Math.min(...ys))
            })
            yield {
                t: step,
                metrics: {
                    success: mean(success.map(Number)),
                    above: passed.length ? mean(passed) : 0.5,
                    loss: loss.item(),
                },
                arrays: {
                    trails, lengths, success: success.map(Number), demos: demoPoints, demo_lengths: demoLengths,
                    denoise: history.flatMap((x) => Array.from(x.data)),
                },
            }
        }
    }
}
