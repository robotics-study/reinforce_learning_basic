import {Frame, RunContext} from "../../core/frame"
import {Params} from "../../core/params"
import {Rng} from "../../core/rng"
import {Catch} from "../../envs/catch"
import {categoricalEntropy} from "../../nn/distributions"
import {MLP} from "../../nn/layers"
import {Adam} from "../../nn/optim"
import {noGrad, Tensor} from "../../nn/tensor"

const UNIMIX = 0.01       // share of a uniform distribution in every latent, keeps the KL finite
const CONTEXT = 2         // images shown before the open-loop prediction starts; two reveal the drift

interface Episode {
    obs: number[][]       // T + 1 images
    act: number[][]       // one-hot action that led to each image, 0 at the start
    rew: number[]         // reward received on arriving at each image
}

// h is the deterministic memory, z a sampled summary of what h could not predict.
export class WorldModel {
    readonly deter: number
    readonly groups: number
    readonly classes: number
    readonly stoch: number
    readonly featDim: number
    private stochastic: boolean
    private recurrent: boolean
    private gates: MLP
    private candidate: MLP
    readonly prior: MLP
    private posterior: MLP
    readonly decoder: MLP
    readonly reward: MLP

    constructor(p: Params, obsDim: number, nActions: number, rng: Rng) {
        this.deter = p.n("deter")
        this.groups = p.n("groups")
        this.classes = p.n("classes")
        this.stochastic = p.b("stochastic")
        this.recurrent = p.b("recurrent")
        this.stoch = this.groups * this.classes
        this.featDim = this.deter + this.stoch
        const hidden = p.n("hidden")
        const xDim = this.stoch + nActions + this.deter
        this.gates = new MLP([xDim, 2 * this.deter], rng)
        this.candidate = new MLP([xDim, this.deter], rng)
        this.prior = new MLP([this.deter, hidden, this.stoch], rng)
        this.posterior = new MLP([this.deter + obsDim, hidden, this.stoch], rng)
        this.decoder = new MLP([this.featDim, hidden, obsDim], rng)
        this.reward = new MLP([this.featDim, hidden, 1], rng)
    }

    get params(): Tensor[] {
        return [this.gates, this.candidate, this.prior, this.posterior, this.decoder, this.reward]
            .flatMap((part) => part.params)
    }

    // GRU cell: h_t from h_{t-1}, z_{t-1} and a_{t-1}.
    private step(h: Tensor, z: Tensor, action: Tensor): Tensor {
        const memory = this.recurrent ? h : new Tensor(h.rows, h.cols)   // ablation: no memory
        const gates = this.gates.forward(Tensor.concat([z, action, memory])).sigmoid()
        const reset = gates.selectCols(0, this.deter)
        const update = gates.selectCols(this.deter, 2 * this.deter)
        const next = this.candidate.forward(Tensor.concat([z, action, reset.mul(memory)])).tanh()
        return update.mul(next).add(update.neg().add(1).mul(memory))
    }

    // (batch, stoch) logits -> (batch * groups, classes) log probabilities.
    logProbs(logits: Tensor): Tensor {
        const p = logits.reshape(logits.rows * this.groups, this.classes).softmax()
        return p.mul(1 - UNIMIX).add(UNIMIX / this.classes).log()
    }

    // One-hot sample whose gradient is that of the probabilities (straight-through).
    private sample(logP: Tensor, rng: Rng): Tensor {
        const p = logP.exp()
        const rows = logP.rows / this.groups
        if (!this.stochastic) return p.reshape(rows, this.stoch)         // ablation: a deterministic latent
        const hot = new Tensor(p.rows, p.cols)
        for (let i = 0; i < p.rows; i++) hot.data[i * p.cols + rng.categorical(p.row(i))] = 1
        return hot.add(p.sub(p.detach())).reshape(rows, this.stoch)
    }

    initial(rows: number): [Tensor, Tensor] {
        return [new Tensor(rows, this.deter), new Tensor(rows, this.stoch)]
    }

    // Advance with a real image. Also returns the posterior log probabilities.
    observe(h: Tensor, z: Tensor, action: Tensor, obs: Tensor, rng: Rng): [Tensor, Tensor, Tensor] {
        const next = this.step(h, z, action)
        const logP = this.logProbs(this.posterior.forward(Tensor.concat([next, obs])))
        return [next, this.sample(logP, rng), logP]
    }

    // Advance without an image: z comes from the prior.
    imagine(h: Tensor, z: Tensor, action: Tensor, rng: Rng): [Tensor, Tensor] {
        const next = this.step(h, z, action)
        return [next, this.sample(this.logProbs(this.prior.forward(next)), rng)]
    }
}

// KL(p || q) per state, summed over the categorical variables of the state.
export function kl(logP: Tensor, logQ: Tensor, groups: number): Tensor {
    const each = logP.exp().mul(logP.sub(logQ)).sum(1)
    return each.reshape(each.rows / groups, groups).sum(1)
}

const averageOf = (x: Tensor): number => x.data.reduce((s, v) => s + v, 0) / x.data.length

// Loss averaged over the steps, its parts, and every posterior state (h, z) as a row.
function modelLoss(model: WorldModel, batch: Episode[], p: Params, rng: Rng) {
    let [h, z] = model.initial(batch.length)
    const free = p.n("free_nats")
    const steps = batch[0].obs.length
    let total = Tensor.scalar(0)
    const parts = {image_loss: 0, kl: 0, reward_loss: 0}
    const states: Float64Array[] = []
    for (let t = 0; t < steps; t++) {
        const obs = Tensor.fromRows(batch.map((ep) => ep.obs[t]))
        const act = Tensor.fromRows(batch.map((ep) => ep.act[t]))
        const rew = Tensor.column(batch.map((ep) => ep.rew[t]))
        let post: Tensor
        [h, z, post] = model.observe(h, z, act, obs, rng)
        const prior = model.logProbs(model.prior.forward(h))
        const feat = Tensor.concat([h, z])
        const logits = model.decoder.forward(feat)
        const image = logits.softplus().sub(obs.mul(logits)).sum(1).mean()       // Bernoulli NLL
        const reward = model.reward.forward(feat).sub(rew).square().mean()
        // The prior learns to predict the posterior quickly; the posterior moves toward the
        // prior slowly. Values below `free` give no gradient.
        const dyn = kl(post.detach(), prior, model.groups)
        const rep = kl(post, prior.detach(), model.groups)
        const penalty = dyn.sub(free).relu().add(rep.sub(free).relu().mul(p.n("rep_scale"))).mean()
        total = total.add(image.add(reward).add(penalty))
        parts.image_loss += image.item() / steps
        parts.reward_loss += reward.item() / steps
        parts.kl += averageOf(dyn) / steps
        for (let i = 0; i < feat.rows; i++) states.push(feat.row(i))
    }
    return {loss: total.mul(1 / steps), parts, states}
}

// R_t = r_{t+1} + gamma * ((1 - lam) * v_{t+1} + lam * R_{t+1}), bootstrapped at the end.
// rewards[t] holds r_{t+1}; values has one row more.
export function lambdaReturns(rewards: ArrayLike<number>[], values: ArrayLike<number>[], gamma: number, lam: number): number[][] {
    const out: number[][] = []
    let acc = Array.from(values[values.length - 1])
    for (let t = rewards.length - 1; t >= 0; t--) {
        acc = acc.map((g, i) => rewards[t][i] + gamma * ((1 - lam) * values[t + 1][i] + lam * g))
        out[t] = acc
    }
    return out
}

const oneHot = (actions: number[], n: number): Tensor => {
    const out = new Tensor(actions.length, n)
    actions.forEach((a, i) => {
        out.data[i * n + a] = 1
    })
    return out
}

// Actor and critic. They only ever see states produced by the world model.
class Behaviour {
    private actor: MLP
    private critic: MLP
    private actorOpt: Adam
    private criticOpt: Adam
    private spread = 0        // running range of the returns

    constructor(private p: Params, featDim: number, private nActions: number, rng: Rng) {
        this.actor = new MLP([featDim, p.n("hidden"), nActions], rng, "relu", 0.01)
        this.critic = new MLP([featDim, p.n("hidden"), 1], rng, "relu", 0.01)
        this.actorOpt = new Adam(this.actor.params, p.n("actor_lr"), 1)
        this.criticOpt = new Adam(this.critic.params, p.n("actor_lr"), 1)
    }

    act(feat: Tensor, rng: Rng): number[] {
        const probs = this.actor.predict(feat).softmax()
        return Array.from({length: feat.rows}, (_, i) => rng.categorical(probs.row(i)))
    }

    // Imagine from `starts`, update both networks, return the mean imagined return.
    train(model: WorldModel, starts: Tensor, rng: Rng): number {
        const p = this.p
        const horizon = p.n("horizon")
        const feats = [starts]
        const chosen: number[] = []
        noGrad(() => {
            let h = starts.selectCols(0, model.deter)
            let z = starts.selectCols(model.deter, model.featDim)
            for (let t = 0; t < horizon; t++) {
                const actions = this.act(feats[t], rng)
                chosen.push(...actions);
                [h, z] = model.imagine(h, z, oneHot(actions, this.nActions), rng)
                feats.push(Tensor.concat([h, z]))
            }
        })

        const rewards = feats.slice(1).map((f) => model.reward.predict(f).data)
        const values = feats.map((f) => this.critic.predict(f).data)
        const returns = lambdaReturns(rewards, values, p.n("gamma"), p.n("lam"))

        // Dividing by the range of returns, but never by less than 1, lets one entropy
        // coefficient suit both small and large rewards.
        const ordered = Float64Array.from(returns.flat()).sort()
        const last = ordered.length - 1
        const now = ordered[Math.floor(0.95 * last)] - ordered[Math.floor(0.05 * last)]
        this.spread = 0.99 * this.spread + 0.01 * now
        const scale = Math.max(1, this.spread)
        const advantage = Tensor.column(returns.flatMap((row, t) => row.map((g, i) => (g - values[t][i]) / scale)))

        const n = starts.rows
        const x = new Tensor(horizon * n, starts.cols)
        for (let t = 0; t < horizon; t++) x.data.set(feats[t].data, t * n * starts.cols)
        const logits = this.actor.forward(x)
        const gain = logits.logSoftmax().gather(chosen).mul(advantage)
        const bonus = categoricalEntropy(logits).mul(p.n("entropy"))
        this.actorOpt.step(gain.add(bonus).mean().neg())
        const error = this.critic.forward(x).sub(Tensor.column(returns.flat()))
        this.criticOpt.step(error.square().mul(0.5).mean())
        return returns[0].reduce((s, g) => s + g, 0) / n
    }
}

// One real episode. The policy acts on the filtered latent state, never on pixels.
function collect(model: WorldModel, behaviour: Behaviour, rng: Rng, explore: boolean): Episode {
    const env = new Catch()
    let obs = env.reset(rng)
    let [h, z] = model.initial(1)
    const ep: Episode = {obs: [obs], act: [new Array<number>(env.nActions).fill(0)], rew: [0]}
    let over = false
    while (!over) {
        let action: number
        if (explore) {
            action = rng.integer(env.nActions)
        } else {
            const before = Tensor.fromRows([ep.act[ep.act.length - 1]])
            const image = Tensor.fromRows([obs]);
            [h, z] = noGrad(() => model.observe(h, z, before, image, rng))
            action = behaviour.act(Tensor.concat([h, z]), rng)[0]
        }
        const out = env.step([action])
        obs = out.obs
        over = out.over
        ep.obs.push(obs)
        ep.act.push(Array.from(oneHot([action], env.nActions).data))
        ep.rew.push(out.reward)
    }
    return ep
}

// Decoded images when the model sees CONTEXT images and afterwards only the actions.
function openLoopPrediction(model: WorldModel, ep: Episode, rng: Rng): Float64Array[] {
    return noGrad(() => {
        let [h, z] = model.initial(1)
        return ep.obs.map((image, t) => {
            const action = Tensor.fromRows([ep.act[t]])
            if (t < CONTEXT) [h, z] = model.observe(h, z, action, Tensor.fromRows([image]), rng)
            else [h, z] = model.imagine(h, z, action, rng)
            return model.decoder.forward(Tensor.concat([h, z])).sigmoid().data
        })
    })
}

// A random stretch of a random episode.
function window(episodes: Episode[], length: number, rng: Rng): Episode {
    const ep = episodes[rng.integer(episodes.length)]
    const at = rng.integer(ep.obs.length - length + 1)
    return {obs: ep.obs.slice(at, at + length), act: ep.act.slice(at, at + length), rew: ep.rew.slice(at, at + length)}
}

// Mirrors python/rl/model_based/world_model.py.
export function* run(ctx: RunContext): Generator<Frame, void, void> {
    const p = ctx.params
    const rng = ctx.rng
    const {obsDim, nActions} = new Catch()
    const model = new WorldModel(p, obsDim, nActions, rng)
    const behaviour = new Behaviour(p, model.featDim, nActions, rng)
    const modelOpt = new Adam(model.params, p.n("model_lr"), 10)
    const episodes: Episode[] = []

    for (let k = 1; k <= p.n("episodes"); k++) {
        const warming = k <= p.n("warmup")
        const episode = collect(model, behaviour, rng, warming)
        episodes.push(episode)
        const imagined = openLoopPrediction(model, episode, rng)
        // Only the first ball counts: two images determine its path.
        let error = 0
        for (let t = CONTEXT; t < Catch.ROWS; t++) {
            imagined[t].forEach((x, i) => {
                error += Math.abs(x - episode.obs[t][i]) / (Catch.ROWS - CONTEXT)
            })
        }
        const landed = episode.rew.filter((r) => r !== 0)
        const metrics: Record<string, number> = {
            caught: landed.filter((r) => r > 0).length / landed.length, open_loop_error: error,
        }

        if (!warming) {
            const steps = p.n("train_steps")
            const sums: Record<string, number> = {image_loss: 0, kl: 0, reward_loss: 0, imagined_return: 0}
            for (let s = 0; s < steps; s++) {
                const batch = Array.from({length: p.n("batch")}, () => window(episodes, p.n("seq"), rng))
                const {loss, parts, states} = modelLoss(model, batch, p, rng)
                modelOpt.step(loss)
                const starts = Tensor.fromRows(
                    Array.from({length: p.n("starts")}, () => states[rng.integer(states.length)]))
                sums.imagined_return += behaviour.train(model, starts, rng) / steps
                for (const [name, x] of Object.entries(parts)) sums[name] += x / steps
            }
            Object.assign(metrics, sums)
        }
        yield {
            t: k, metrics,
            arrays: {
                real: episode.obs.flat(), predicted: imagined.flatMap((image) => Array.from(image)), reward: episode.rew,
            },
        }
    }
}
