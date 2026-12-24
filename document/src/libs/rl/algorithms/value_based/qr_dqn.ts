import {Frame, RunContext} from "../../core/frame"
import {argmax} from "../../core/policy"
import {ReplayBuffer} from "../../core/replay"
import {Rng} from "../../core/rng"
import {NarrowGap} from "../../envs/narrow_gap"
import {copyParams, MLP} from "../../nn/layers"
import {Adam} from "../../nn/optim"
import {Tensor} from "../../nn/tensor"

const sum = (x: ArrayLike<number>) => {
    let total = 0
    for (let i = 0; i < x.length; i++) total += x[i]
    return total
}

// Quantile Huber loss between (B, N) predictions and (B, M) target samples.
// Every prediction i is compared with every target j. An error counts tau_i when the
// target is above the prediction and 1 - tau_i when it is below. The gradient is written
// out by hand, since a graph over all B * N * M pairs would dominate the training time.
export function quantileHuber(theta: Tensor, target: Tensor, kappa: number): Tensor {
    const [b, n, m] = [theta.rows, theta.cols, target.cols]
    const grad = new Float64Array(b * n)
    let loss = 0
    for (let k = 0; k < b; k++) {
        const y = target.row(k)
        for (let i = 0; i < n; i++) {
            const tau = (i + 0.5) / n
            for (let j = 0; j < m; j++) {
                const e = y[j] - theta.data[k * n + i]
                const weight = Math.abs(tau - (e < 0 ? 1 : 0)) / kappa
                const small = Math.min(Math.max(e, -kappa), kappa)      // derivative of the Huber loss
                // small * (e - small / 2) is e^2 / 2 inside [-kappa, kappa] and linear outside.
                loss += weight * small * (e - small / 2) / (b * m)
                grad[k * n + i] -= weight * small / (b * m)
            }
        }
    }
    // sum(grad * theta) has exactly this gradient; the offset gives it the value of the loss.
    const linear = theta.mul(new Tensor(b, n, grad)).sum()
    return linear.add(loss - linear.item())
}

// Mean of the lowest `risk` share of the n quantiles, for each action in one output row.
export function actionScores(row: Float64Array, n: number, risk: number): number[] {
    const k = Math.max(1, Math.ceil(risk * n))
    return Array.from({length: row.length / n}, (_, a) => sum(row.subarray(a * n, a * n + k)) / k)
}

// Greedy episodes from the start: discounted returns, number of falls, and paths.
function rollout(qNet: MLP, envs: NarrowGap[], n: number, risk: number, gamma: number, rng: Rng) {
    const obs = envs.map((e) => e.resetTo(...NarrowGap.START))
    const returns = envs.map(() => 0)
    const paths = envs.map((e) => e.pose())
    let falls = 0
    let alive = envs.map((_, i) => i)
    let discount = 1
    while (alive.length) {
        const q = qNet.predict(Tensor.fromRows(alive.map((i) => obs[i])))
        alive = alive.filter((i, k) => {
            const out = envs[i].step([argmax(actionScores(q.row(k), n, risk))], rng)
            obs[i] = out.obs
            returns[i] += discount * out.reward
            paths[i].push(...envs[i].pose())
            if (envs[i].inPit(envs[i].x, envs[i].y)) falls++
            return !out.over
        })
        discount *= gamma
    }
    return {returns, falls, paths}
}

// Mirrors python/rl/value_based/qr_dqn.py.
export function* run(ctx: RunContext): Generator<Frame, void, void> {
    const p = ctx.params
    const rng = ctx.rng
    const make = () => new NarrowGap(p.n("noise"), p.n("pit_cost"))
    const world = make()
    const [n, risk, gamma, kappa] = [p.n("quantiles"), p.n("risk"), p.n("gamma"), p.n("kappa")]
    const sizes = [world.obsDim, p.n("hidden"), p.n("hidden"), world.nActions * n]
    const qNet = new MLP(sizes, rng)
    const target = new MLP(sizes, rng)
    copyParams(target.params, qNet.params)
    const opt = new Adam(qNet.params, p.n("lr"), 10)
    const buffer = new ReplayBuffer(p.n("buffer"), world.obsDim, 1)
    const batchSize = p.n("batch")
    const probes = Array.from({length: p.n("rollouts")}, make)

    const evaluate = (step: number): Frame => {
        const start = qNet.predict(NarrowGap.observe(...NarrowGap.START)).data
        const best = argmax(actionScores(start, n, risk))
        const learned = start.slice(best * n, (best + 1) * n)
        const {returns, falls, paths} = rollout(qNet, probes, n, risk, gamma, rng)
        returns.sort((a, b) => a - b)
        // W1 distance: match both quantile functions level by level.
        const m = returns.length
        const gaps = returns.map((g, k) => Math.abs(g - learned[Math.floor((k + 0.5) * n / m)]))
        const worst = returns.slice(0, Math.max(1, Math.floor(m / 4)))
        const shown = paths.slice(0, 12)
        return {
            t: step,
            metrics: {
                return: sum(returns) / m, predicted: sum(learned) / n, worst_quarter: sum(worst) / worst.length,
                falls: falls / m, w1: sum(gaps) / m,
            },
            arrays: {
                quantiles: Array.from(learned), returns, paths: shown.flat(),
                path_sizes: shown.map((path) => path.length),
            },
        }
    }

    yield evaluate(0)
    let obs = world.reset(rng)
    for (let step = 1; step <= p.n("steps"); step++) {
        const epsilon = Math.max(p.n("eps_end"), 1 - (1 - p.n("eps_end")) * step / p.n("eps_decay"))
        const action = rng.uniform() < epsilon
            ? rng.integer(world.nActions) : argmax(actionScores(qNet.predict(obs).data, n, risk))
        const out = world.step([action], rng)
        buffer.add(obs, [action], out.reward, out.obs, out.terminated)
        obs = out.over ? world.reset(rng) : out.obs

        if (step >= p.n("warmup") && step % p.n("train_every") === 0) {
            const batch = buffer.sample(batchSize, rng)
            const following = target.predict(batch.nextObs)
            const y = new Tensor(batchSize, n)
            for (let i = 0; i < batchSize; i++) {
                const row = following.row(i)
                const best = argmax(actionScores(row, n, risk))
                const keep = gamma * (1 - batch.done.data[i])
                // Shift and scale every quantile.
                for (let j = 0; j < n; j++) y.data[i * n + j] = batch.rew.data[i] + keep * row[best * n + j]
            }
            const rows = Array.from(batch.act.data, (a, i) => i * world.nActions + a)
            const theta = qNet.forward(batch.obs).reshape(batchSize * world.nActions, n).selectRows(rows)
            opt.lr = p.n("lr") * (1 - step / p.n("steps"))
            opt.step(quantileHuber(theta, y, kappa))
            if (Math.floor(step / p.n("train_every")) % p.n("target_every") === 0) copyParams(target.params, qNet.params)
        }

        if (step % p.n("eval_every") === 0) yield evaluate(step)
    }
}
