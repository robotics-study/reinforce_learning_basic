import {Frame, RunContext} from "../../core/frame"
import {GridWorld} from "../../envs/gridworld"
import {copyParams, MLP, softUpdate} from "../../nn/layers"
import {Adam} from "../../nn/optim"
import {Tensor} from "../../nn/tensor"
import {CROSSING, crossingWalks, greedyWalk, JUNCTION, oneHot} from "./common"

const MAX_WEIGHT = 100      // one very good action must not dominate a minibatch

// Mean of |tau - 1(diff < 0)| * diff^2.
function expectileLoss(diff: Tensor, tau: number): Tensor {
    const weight = Tensor.column(diff.data.map((d) => (d < 0 ? 1 - tau : tau)))
    return diff.square().mul(weight).mean()
}

// Mirrors python/rl/offline/iql.py.
export function* run(ctx: RunContext): Generator<Frame, void, void> {
    const p = ctx.params
    const rng = ctx.rng
    const world = new GridWorld(CROSSING)
    const n = world.nStates
    const walks = crossingWalks(rng, p.n("noise"), p.n("episodes"))
    const steps = walks.flatMap((w) => w.actions.map((a, k) => {
        const s2 = w.states[k + 1]
        return {s: w.states[k], a, r: Number(world.cells[s2] === "G"), s2, live: world.isTerminal(s2) ? 0 : 1}
    }))
    const visited = new Set(steps.map((step) => step.s))

    const [h, lr] = [p.n("hidden"), p.n("lr")]
    const qNet = new MLP([n, h, 4], rng)
    const qTarget = new MLP([n, h, 4], rng)
    copyParams(qTarget.params, qNet.params)
    const vNet = new MLP([n, h, 1], rng)
    const policy = new MLP([n, h, 4], rng)
    const [qOpt, vOpt, piOpt] = [qNet, vNet, policy].map((net) => new Adam(net.params, lr))
    const [tau, beta, gamma] = [p.n("tau"), p.n("beta"), p.n("gamma")]
    const everywhere = oneHot(Array.from({length: n}, (_, s) => s), n)

    for (let step = 1; step <= p.n("updates"); step++) {
        const batch = Array.from({length: p.n("batch")}, () => steps[rng.integer(steps.length)])
        const actions = batch.map((b) => b.a)
        const obs = oneHot(batch.map((b) => b.s), n)
        const nextObs = oneHot(batch.map((b) => b.s2), n)

        // Both value updates read Q at the logged action only; no other action is evaluated.
        const qLogged = qTarget.predict(obs).gather(actions)
        vOpt.step(expectileLoss(qLogged.sub(vNet.forward(obs)), tau))
        const next = vNet.predict(nextObs).data
        const y = Tensor.column(batch.map((b, i) => b.r + gamma * b.live * next[i]))
        qOpt.step(qNet.forward(obs).gather(actions).sub(y).square().mean())
        softUpdate(qTarget.params, qNet.params, p.n("polyak"))

        const v = vNet.predict(obs).data
        const weight = Tensor.column(qLogged.data.map((q, i) => Math.min(Math.exp(beta * (q - v[i])), MAX_WEIGHT)))
        piOpt.step(policy.forward(obs).logSoftmax().gather(actions).mul(weight).mean().neg())

        if (step % p.n("eval_every") === 0) {
            const path = greedyWalk(world, policy.predict(everywhere))
            const solved = world.cells[path[path.length - 1]] === "G"
            const values = Array.from(vNet.predict(everywhere).data)
            yield {
                t: step,
                metrics: {
                    return: solved ? gamma ** (path.length - 2) : 0,
                    moves: path.length - 1,
                    v_start: values[world.start],
                    v_crossing: values[JUNCTION],
                },
                // States that never occur in the data have no meaningful value.
                arrays: {values: values.map((x, s) => (visited.has(s) ? x : 0)), path},
            }
        }
    }
}
