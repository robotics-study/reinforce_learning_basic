import {Frame, RunContext} from "../../core/frame"
import {ReplayBuffer} from "../../core/replay"
import {Rng} from "../../core/rng"
import {Pendulum} from "../../envs/control"
import {copyParams, MLP, softUpdate} from "../../nn/layers"
import {Adam} from "../../nn/optim"
import {Tensor} from "../../nn/tensor"
import {clip, evaluatePendulum, frozen, pendulumMap, Policy, randomAction} from "./common"

// Fraction of the noise forgotten per step, theta in the paper.
const PULL = 0.15

// Exploration noise with standard deviation `sigma` at every step. "ou" is the
// Ornstein-Uhlenbeck process of the paper. Its step is scaled so that its long-run spread
// equals that of "gaussian"; the two then differ only in correlation.
export class Noise {
    private keep: number
    private scale: number
    private x: number[]

    constructor(kind: string, sigma: number, dim: number) {
        this.keep = kind === "ou" ? 1 - PULL : 0
        this.scale = sigma * Math.sqrt(1 - this.keep * this.keep)
        this.x = Array<number>(dim).fill(0)
    }

    reset() {
        this.x = this.x.map(() => 0)
    }

    sample(rng: Rng): number[] {
        this.x = this.x.map((x) => this.keep * x + this.scale * rng.gaussian())
        return this.x
    }
}

// Mirrors python/rl/continuous/ddpg.py.
export function* run(ctx: RunContext): Generator<Frame, void, void> {
    const p = ctx.params
    const rng = ctx.rng
    const env = new Pendulum()
    const hidden = p.n("hidden")
    const gamma = p.n("gamma")
    const tau = p.n("tau")
    const actorSizes = [env.obsDim, hidden, hidden, env.actDim]
    const criticSizes = [env.obsDim + env.actDim, hidden, hidden, 1]
    const actor = new MLP(actorSizes, rng, "relu", 0.01)
    const actorTarget = new MLP(actorSizes, rng)
    const critic = new MLP(criticSizes, rng)
    const criticTarget = new MLP(criticSizes, rng)
    copyParams(actorTarget.params, actor.params)
    copyParams(criticTarget.params, critic.params)
    const actorOpt = new Adam(actor.params, p.n("actor_lr"))
    const criticOpt = new Adam(critic.params, p.n("critic_lr"))
    const buffer = new ReplayBuffer(p.n("buffer"), env.obsDim, env.actDim)
    const noise = new Noise(p.s("noise_kind"), p.n("noise"), env.actDim)

    const policy: Policy = (o) => actor.predict(o).tanh()

    const frame = (t: number, loss: number): Frame => {
        const ev = evaluatePendulum(policy, critic, gamma)
        return {
            t,
            metrics: {return: ev.ret, predicted: ev.predicted, observed: ev.observed, loss},
            arrays: {poses: ev.poses, policy: pendulumMap(policy)},
        }
    }

    yield frame(0, 0)
    let obs = env.reset(rng)
    let loss = 0
    for (let step = 1; step <= p.n("steps"); step++) {
        let action: number[]
        if (step <= p.n("warmup")) action = randomAction(env.actDim, rng)
        else {
            const mean = policy(Tensor.fromRows([obs])).data
            action = noise.sample(rng).map((n, i) => clip(mean[i] + n, -1, 1))
        }
        const out = env.step(action)
        buffer.add(obs, action, out.reward, out.obs, out.terminated)
        obs = out.obs
        if (out.over) {
            obs = env.reset(rng)
            noise.reset()
        }

        if (step > p.n("warmup") && step % p.n("train_every") === 0) {
            const batch = buffer.sample(p.n("batch"), rng)
            const nextAct = actorTarget.predict(batch.nextObs).tanh()
            const nextQ = criticTarget.predict(Tensor.concat([batch.nextObs, nextAct])).data
            const y = batch.rew.data.map((r, i) => r + gamma * (1 - batch.done.data[i]) * nextQ[i])
            const q = critic.forward(Tensor.concat([batch.obs, batch.act]))
            const criticLoss = q.sub(Tensor.column(y)).square().mean()
            criticOpt.step(criticLoss)
            loss = criticLoss.item()

            // Ascend Q(s, mu(s)): the chain rule carries dQ/da into the actor.
            const mu = actor.forward(batch.obs).tanh()
            actorOpt.step(frozen(critic, Tensor.concat([batch.obs, mu])).mean().neg())

            softUpdate(actorTarget.params, actor.params, tau)
            softUpdate(criticTarget.params, critic.params, tau)
        }

        if (step % p.n("eval_every") === 0) yield frame(step, loss)
    }
}
