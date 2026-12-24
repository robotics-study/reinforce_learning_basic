import {gae} from "../../core/returns"
import {Rng} from "../../core/rng"
import {ControlEnv} from "../../envs/control"
import {categoricalEntropy, gaussianEntropy, gaussianLogProb} from "../../nn/distributions"
import {MLP} from "../../nn/layers"
import {Adam} from "../../nn/optim"
import {Tensor} from "../../nn/tensor"

// Mirrors python/rl/policy_gradient/common.py.
export interface Distribution {
    sample(rng: Rng): number[][]
    logProb(act: Tensor): Tensor
    entropy(): Tensor
    rows(index: number[]): Distribution
    klFrom(old: Distribution): Tensor     // KL(old || this), one row per state
}

// Discrete actions; the network outputs one logit per action.
export class Categorical implements Distribution {
    constructor(readonly logits: Tensor) {}

    sample(rng: Rng): number[][] {
        const p = this.logits.softmax()
        return Array.from({length: p.rows}, (_, i) => [rng.categorical(p.row(i))])
    }

    logProb(act: Tensor): Tensor {
        return this.logits.logSoftmax().gather(act.data)
    }

    entropy(): Tensor {
        return categoricalEntropy(this.logits)
    }

    rows(index: number[]): Categorical {
        return new Categorical(this.logits.selectRows(index))
    }

    klFrom(old: Distribution): Tensor {
        if (!(old instanceof Categorical)) throw new Error("both distributions must be categorical")
        const logOld = old.logits.detach().logSoftmax()
        return logOld.exp().mul(logOld.sub(this.logits.logSoftmax())).sum(1)
    }
}

// Continuous actions with a state-independent diagonal standard deviation.
export class Gaussian implements Distribution {
    constructor(readonly mean: Tensor, readonly logStd: Tensor) {}

    sample(rng: Rng): number[][] {
        const std = Array.from(this.logStd.data, (x) => Math.exp(x))
        return Array.from({length: this.mean.rows}, (_, i) =>
            Array.from(this.mean.row(i), (m, j) => rng.gaussian(m, std[j])))
    }

    logProb(act: Tensor): Tensor {
        return gaussianLogProb(act, this.mean, this.logStd)
    }

    entropy(): Tensor {
        return gaussianEntropy(this.logStd)
    }

    rows(index: number[]): Gaussian {
        return new Gaussian(this.mean.selectRows(index), this.logStd)
    }

    klFrom(old: Distribution): Tensor {
        if (!(old instanceof Gaussian)) throw new Error("both distributions must be Gaussian")
        const logStd = old.logStd.detach()
        const spread = logStd.exp().square().add(old.mean.detach().sub(this.mean).square())
        const scaled = spread.div(this.logStd.exp().square()).mul(0.5)
        return this.logStd.sub(logStd).add(scaled).sub(0.5).sum(1)
    }
}

// tanh network whose output parameterizes a distribution over actions.
export class Policy {
    readonly net: MLP
    readonly logStd: Tensor
    private readonly discrete: boolean

    constructor(env: ControlEnv, hidden: number, rng: Rng, logStd = -0.5) {
        this.discrete = env.nActions > 0
        const nOut = this.discrete ? env.nActions : env.actDim
        // A small last layer makes the first policy nearly independent of the state.
        this.net = new MLP([env.obsDim, hidden, hidden, nOut], rng, "tanh", 0.01)
        this.logStd = new Tensor(1, nOut, new Float64Array(nOut).fill(logStd), true)
    }

    get params(): Tensor[] {
        return this.discrete ? this.net.params : [...this.net.params, this.logStd]
    }

    dist(obs: Tensor): Distribution {
        const out = this.net.forward(obs)
        return this.discrete ? new Categorical(out) : new Gaussian(out, this.logStd)
    }

    // The same distribution as a constant that later updates do not change.
    frozen(obs: Tensor): Distribution {
        const out = this.net.predict(obs)
        return this.discrete ? new Categorical(out) : new Gaussian(out, this.logStd.detach())
    }
}

export const makeCritic = (env: ControlEnv, hidden: number, rng: Rng) =>
    new MLP([env.obsDim, hidden, hidden, 1], rng, "tanh")

// Transitions stored one environment after the other, so each block is in time order.
export interface Rollout {
    obs: Tensor
    act: Tensor
    rew: number[]
    nextObs: Tensor
    terminated: boolean[]
    truncated: boolean[]      // stopped by the time limit
    cut: boolean[]            // the next row does not continue this one
}

// GAE and the regression targets A + V for the critic, both (B, 1).
export function advantages(batch: Rollout, critic: MLP, gamma: number, lam: number): [Tensor, Tensor] {
    const values = critic.predict(batch.obs)
    const next = critic.predict(batch.nextObs)
    const adv = Tensor.column(gae(batch.rew, values.data, next.data, batch.terminated, batch.cut, gamma, lam))
    return [adv, adv.add(values)]
}

interface Row {
    obs: number[]
    act: number[]
    rew: number
    nextObs: number[]
    terminated: boolean
    truncated: boolean
    cut: boolean
}

// Steps several copies of an environment with one policy. Episodes continue across rollouts.
// Stored rewards are multiplied by rewardScale, which keeps the critic's targets near 1: a
// tanh network that must output 100 saturates. `returns` stays in the task's units.
export class Collector {
    returns: number[] = []    // undiscounted returns of the latest finished episodes
    poses: number[] = []      // poses of the latest finished episode
    private obs: number[][]
    private ret: number[]
    private trails: number[][]

    constructor(private envs: ControlEnv[], private rng: Rng, private rewardScale = 1) {
        this.obs = envs.map((e) => e.reset(rng))
        this.ret = envs.map(() => 0)
        this.trails = envs.map((e) => e.pose())
    }

    rollout(policy: Policy, steps: number): Rollout {
        const blocks: Row[][] = this.envs.map(() => [])
        const finished: number[] = []
        for (let k = 0; k < steps; k++) {
            const actions = policy.frozen(Tensor.fromRows(this.obs)).sample(this.rng)
            this.envs.forEach((env, i) => {
                const out = env.step(actions[i])
                blocks[i].push({
                    obs: this.obs[i], act: actions[i], rew: out.reward * this.rewardScale, nextObs: out.obs,
                    terminated: out.terminated, truncated: out.truncated, cut: out.over || k === steps - 1,
                })
                this.obs[i] = out.obs
                this.ret[i] += out.reward
                this.trails[i].push(...env.pose())
                if (out.over) {
                    finished.push(this.ret[i])
                    this.poses = this.trails[i]
                    this.obs[i] = env.reset(this.rng)
                    this.ret[i] = 0
                    this.trails[i] = env.pose()
                }
            })
        }
        if (finished.length) this.returns = finished
        const rows = blocks.flat()
        return {
            obs: Tensor.fromRows(rows.map((r) => r.obs)), act: Tensor.fromRows(rows.map((r) => r.act)),
            rew: rows.map((r) => r.rew), nextObs: Tensor.fromRows(rows.map((r) => r.nextObs)),
            terminated: rows.map((r) => r.terminated), truncated: rows.map((r) => r.truncated),
            cut: rows.map((r) => r.cut),
        }
    }
}

export const mean = (xs: ArrayLike<number>): number => {
    let sum = 0
    for (let i = 0; i < xs.length; i++) sum += xs[i]
    return sum / xs.length
}

export const std = (xs: Float64Array): number => {
    const m = mean(xs)
    return Math.sqrt(mean(xs.map((x) => (x - m) * (x - m))))
}

// Zero mean and unit variance; the constant guards a batch of equal values.
export function normalized(x: Tensor): Tensor {
    const [m, s] = [mean(x.data), std(x.data)]
    return new Tensor(x.rows, x.cols, x.data.map((v) => (v - m) / (s + 1e-8)))
}

// One pass over 0..n-1 in random order.
export function minibatches(n: number, size: number, rng: Rng): number[][] {
    const order = rng.permutation(n)
    return Array.from({length: Math.ceil(n / size)}, (_, k) => order.slice(k * size, (k + 1) * size))
}

export const valueLoss = (critic: MLP, obs: Tensor, target: Tensor): Tensor =>
    critic.forward(obs).sub(target).square().mean().mul(0.5)

export function fitCritic(critic: MLP, opt: Adam, obs: Tensor, target: Tensor, epochs: number, size: number, rng: Rng) {
    for (let e = 0; e < epochs; e++) {
        for (const idx of minibatches(obs.rows, size, rng)) {
            opt.step(valueLoss(critic, obs.selectRows(idx), target.selectRows(idx)))
        }
    }
}
