import {Frame, RunContext} from "../../core/frame"
import {ReplayBuffer} from "../../core/replay"
import {Pendulum} from "../../envs/control"
import {copyParams, MLP, softUpdate} from "../../nn/layers"
import {Adam} from "../../nn/optim"
import {Tensor} from "../../nn/tensor"
import {clip, evaluatePendulum, frozen, pendulumMap, Policy, randomAction} from "./common"

// Mirrors python/rl/continuous/td3.py. With twin_critics off, policy_delay 1 and
// target_noise 0 this is DDPG.
export function* run(ctx: RunContext): Generator<Frame, void, void> {
    const p = ctx.params
    const rng = ctx.rng
    const env = new Pendulum()
    const hidden = p.n("hidden")
    const gamma = p.n("gamma")
    const tau = p.n("tau")
    const noiseClip = p.n("noise_clip")
    const actorSizes = [env.obsDim, hidden, hidden, env.actDim]
    const criticSizes = [env.obsDim + env.actDim, hidden, hidden, 1]
    const actor = new MLP(actorSizes, rng, "relu", 0.01)
    const actorTarget = new MLP(actorSizes, rng)
    const nCritics = p.b("twin_critics") ? 2 : 1
    const makeCritics = () => Array.from({length: nCritics}, () => new MLP(criticSizes, rng))
    const critics = makeCritics()
    const criticTargets = makeCritics()
    copyParams(actorTarget.params, actor.params)
    criticTargets.forEach((target, k) => copyParams(target.params, critics[k].params))
    const actorOpt = new Adam(actor.params, p.n("lr"))
    const criticOpts = critics.map((critic) => new Adam(critic.params, p.n("lr")))
    const buffer = new ReplayBuffer(p.n("buffer"), env.obsDim, env.actDim)

    const policy: Policy = (o) => actor.predict(o).tanh()

    const frame = (t: number, loss: number): Frame => {
        const ev = evaluatePendulum(policy, critics[0], gamma)
        return {
            t,
            metrics: {
                return: ev.ret, predicted: ev.predicted, observed: ev.observed,
                bias: ev.predicted - ev.observed, loss,
            },
            arrays: {poses: ev.poses, policy: pendulumMap(policy)},
        }
    }

    yield frame(0, 0)
    let obs = env.reset(rng)
    let loss = 0
    let updates = 0
    for (let step = 1; step <= p.n("steps"); step++) {
        const action = step <= p.n("warmup")
            ? randomAction(env.actDim, rng)
            : Array.from(policy(Tensor.fromRows([obs])).data,
                (m) => clip(m + p.n("noise") * rng.gaussian(), -1, 1))
        const out = env.step(action)
        buffer.add(obs, action, out.reward, out.obs, out.terminated)
        obs = out.over ? env.reset(rng) : out.obs

        if (step > p.n("warmup")) {
            const batch = buffer.sample(p.n("batch"), rng)
            // Target policy smoothing: average the critic over actions near the target action.
            const nextAct = actorTarget.predict(batch.nextObs).tanh()
            nextAct.data = nextAct.data.map((a) =>
                clip(a + clip(p.n("target_noise") * rng.gaussian(), -noiseClip, noiseClip), -1, 1))
            // Clipped double Q: both critics regress toward the smaller of two estimates.
            const xNext = Tensor.concat([batch.nextObs, nextAct])
            const nextQ = criticTargets.map((target) => target.predict(xNext)).reduce((a, b) => a.minimum(b)).data
            const y = Tensor.column(batch.rew.data.map((r, i) =>
                r + gamma * (1 - batch.done.data[i]) * nextQ[i]))
            const x = Tensor.concat([batch.obs, batch.act])
            critics.forEach((critic, k) => {
                const criticLoss = critic.forward(x).sub(y).square().mean()
                criticOpts[k].step(criticLoss)
                loss = criticLoss.item()
            })
            updates++

            // Delayed updates: the actor and all targets move once per `policy_delay` updates.
            if (updates % p.n("policy_delay") === 0) {
                const mu = actor.forward(batch.obs).tanh()
                actorOpt.step(frozen(critics[0], Tensor.concat([batch.obs, mu])).mean().neg())
                softUpdate(actorTarget.params, actor.params, tau)
                criticTargets.forEach((target, k) => softUpdate(target.params, critics[k].params, tau))
            }
        }

        if (step % p.n("eval_every") === 0) yield frame(step, loss)
    }
}
