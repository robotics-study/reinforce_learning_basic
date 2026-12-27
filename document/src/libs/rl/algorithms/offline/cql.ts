import {Frame, RunContext} from "../../core/frame"
import {argmax} from "../../core/policy"
import {PointNav} from "../../envs/control"
import {copyParams, MLP, softUpdate} from "../../nn/layers"
import {Adam} from "../../nn/optim"
import {Tensor} from "../../nn/tensor"
import {decayed, discountedSuccess, DOCK, drawNear, HEADINGS, mean, pack, rollout, transitions, behaviourEpisodes} from "./common"

// Mean of T logsumexp_a(Q(s, a) / T) - Q(s, a_data). This is T times the cross-entropy between
// the logged action and the policy softmax(Q / T).
function cqlRegularizer(q: Tensor, actions: ArrayLike<number>, temperature: number): Tensor {
    return q.mul(1 / temperature).logSoftmax().gather(actions).mean().mul(-temperature)
}

// Mirrors python/rl/offline/cql.py.
export function* run(ctx: RunContext): Generator<Frame, void, void> {
    const p = ctx.params
    const rng = ctx.rng
    const env = new PointNav()
    const data = behaviourEpisodes(rng, p.n("noise"), p.n("episodes"))
    const buffer = transitions(data)
    const [logged, loggedLengths] = pack(data.map((ep) => ep.points))
    const starts = Array.from({length: p.n("tests")}, () => drawNear(DOCK, rng))

    const sizes = [env.obsDim, p.n("hidden"), p.n("hidden"), HEADINGS.length]
    const qNet = new MLP(sizes, rng)
    const target = new MLP(sizes, rng)
    copyParams(target.params, qNet.params)
    const opt = new Adam(qNet.params, p.n("lr"), 10)
    const alpha = p.n("alpha")
    const gamma = p.n("gamma")
    const temperature = p.n("temperature")

    const greedy = (obs: number[]) => HEADINGS[argmax(qNet.predict(obs).data)]
    // V(s) = sum_a pi(a | s) Q(s, a), one value per state.
    const stateValue = (net: MLP, obs: Tensor): Float64Array => {
        const q = net.predict(obs)
        return q.mul(1 / temperature).softmax().mul(q).sum(1).data
    }

    for (let step = 1; step <= p.n("updates"); step++) {
        const batch = buffer.sample(p.n("batch"), rng)
        const actions = batch.act.data
        // The average runs over all headings, including those never logged in this state.
        const next = stateValue(target, batch.nextObs)
        const y = batch.rew.data.map((r, i) => r + gamma * (1 - batch.done.data[i]) * next[i])
        const q = qNet.forward(batch.obs)
        const bellman = q.gather(actions).sub(Tensor.column(y)).square().mean().mul(0.5)
        const regularizer = cqlRegularizer(q, actions, temperature)
        opt.lr = decayed(p.n("lr"), step, p.n("updates"))
        opt.step(bellman.add(regularizer.mul(alpha)))
        softUpdate(target.params, qNet.params, p.n("tau"))

        if (step % p.n("eval_every") === 0) {
            const tests = starts.map((s) => rollout(env, s, greedy))
            const success = tests.map((ep) => Number(ep.success))
            const [trails, lengths] = pack(tests.map((ep) => ep.points))
            const first = Tensor.fromRows(tests.map((ep) => ep.obs[0]))
            yield {
                t: step,
                metrics: {
                    success: mean(success),
                    actual: mean(tests.map((ep) => discountedSuccess(ep, gamma))),
                    predicted: mean(Array.from(stateValue(qNet, first))),
                    bellman: bellman.item(),
                    regularizer: regularizer.item(),
                    data_success: mean(data.map((ep) => Number(ep.success))),
                },
                arrays: {trails, lengths, success, logged, logged_lengths: loggedLengths},
            }
        }
    }
}
