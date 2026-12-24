import {Frame, RunContext} from "../../core/frame"
import {argmax} from "../../core/policy"
import {ReplayBuffer} from "../../core/replay"
import {Rng} from "../../core/rng"
import {CartPole} from "../../envs/control"
import {copyParams, MLP} from "../../nn/layers"
import {Adam} from "../../nn/optim"
import {noGrad, Tensor} from "../../nn/tensor"
import {huber, scaled} from "./common"

const PRIORITY_FLOOR = 0.01     // keeps a transition with zero error reachable

// Q = V + A - mean(A) on top of one shared hidden layer.
export class DuelingNet {
    private trunk: MLP
    private value: MLP
    private advantage: MLP
    readonly params: Tensor[]

    constructor(obsDim: number, hidden: number, nActions: number, rng: Rng) {
        const half = Math.floor(hidden / 2)
        this.trunk = new MLP([obsDim, hidden], rng)
        // Two half-width streams keep the size close to that of the plain network.
        this.value = new MLP([hidden, half, 1], rng)
        this.advantage = new MLP([hidden, half, nActions], rng)
        this.params = [...this.trunk.params, ...this.value.params, ...this.advantage.params]
    }

    forward(x: Tensor): Tensor {
        const h = this.trunk.forward(x).relu()
        const a = this.advantage.forward(h)
        return this.value.forward(h).add(a.sub(a.mean(1)))
    }

    predict(x: Tensor | ArrayLike<number>): Tensor {
        const input = x instanceof Tensor ? x : new Tensor(1, x.length, x)
        return noGrad(() => this.forward(input))
    }
}

// Priorities in the leaves, sums in the inner nodes: O(log n) update and sampling.
export class SumTree {
    private leaves = 1
    private node: Float64Array

    constructor(capacity: number) {
        while (this.leaves < capacity) this.leaves *= 2
        this.node = new Float64Array(2 * this.leaves)
    }

    get total(): number {
        return this.node[1]
    }

    get(i: number): number {
        return this.node[this.leaves + i]
    }

    set(i: number, value: number) {
        let k = this.leaves + i
        this.node[k] = value
        while (k > 1) {
            k >>= 1
            this.node[k] = this.node[2 * k] + this.node[2 * k + 1]
        }
    }

    // Leaf whose interval of the running sum contains mass.
    find(mass: number): number {
        let k = 1
        while (k < this.leaves) {
            k *= 2
            // Rounding can push mass past the sum; never walk into an empty subtree.
            if (mass >= this.node[k] && this.node[k + 1] > 0) {
                mass -= this.node[k]
                k++
            }
        }
        return k - this.leaves
    }
}

// Mirrors python/rl/value_based/dqn_extensions.py.
export function* run(ctx: RunContext): Generator<Frame, void, void> {
    const p = ctx.params
    const rng = ctx.rng
    const env = new CartPole()
    const hidden = p.n("hidden")
    const network = () => (p.b("dueling")
        ? new DuelingNet(env.obsDim, hidden, env.nActions, rng)
        : new MLP([env.obsDim, hidden, hidden, env.nActions], rng))
    const qNet = network()
    const target = network()
    copyParams(target.params, qNet.params)
    const opt = new Adam(qNet.params, p.n("lr"), 10)
    // Second action column: the discount of the bootstrap, since n varies near an episode end.
    const buffer = new ReplayBuffer(p.n("buffer"), env.obsDim, 2)
    const [batchSize, gamma, nStep] = [p.n("batch"), p.n("gamma"), p.n("n_step")]
    const [prioritized, perAlpha, perBeta] = [p.b("prioritized"), p.n("per_alpha"), p.n("per_beta")]
    const tree = new SumTree(p.n("buffer"))
    let topPriority = 1

    let obs = scaled(env.reset(rng))
    const pending: Array<{obs: number[]; action: number; reward: number}> = []     // the last n steps
    let ret = 0
    let updates = 0
    let loss = 0
    let meanQ = 0
    let maxQ = 0
    let poses = env.pose()
    for (let step = 1; step <= p.n("steps"); step++) {
        const epsilon = Math.max(p.n("eps_end"), 1 - (1 - p.n("eps_end")) * step / p.n("eps_decay"))
        const action = rng.uniform() < epsilon ? rng.integer(env.nActions) : argmax(qNet.predict(obs).data)
        const out = env.step([action])
        // A fall costs 1 and nothing else counts, so no true value is above 0.
        pending.push({obs, action, reward: out.terminated ? -1 : 0})
        obs = scaled(out.obs)
        ret += out.reward
        poses = poses.concat(env.pose())
        // At the end of an episode the shorter sums are stored too, or its last states are lost.
        while (pending.length === nStep || (out.over && pending.length)) {
            const g = pending.reduceRight((sum, x) => x.reward + gamma * sum, 0)
            const first = pending.shift()!
            const discount = gamma ** (pending.length + 1)
            const slot = buffer.add(first.obs, [first.action, discount], g, obs, out.terminated)
            tree.set(slot, topPriority)     // new transitions are replayed soon
        }

        if (step >= p.n("warmup") && step % p.n("train_every") === 0) {
            let batch
            let weight = new Array<number>(batchSize).fill(1)
            if (prioritized) {
                const part = tree.total / batchSize     // one draw per equal slice of the total mass
                const index = weight.map((_, k) => tree.find((k + rng.uniform()) * part))
                batch = buffer.gather(index)
                const beta = perBeta + (1 - perBeta) * step / p.n("steps")
                weight = index.map((i) => (buffer.size * tree.get(i) / tree.total) ** -beta)
                const top = Math.max(...weight)
                weight = weight.map((w) => w / top)     // only ever shrinks an update
            } else {
                batch = buffer.sample(batchSize, rng)
            }

            const nextTarget = target.predict(batch.nextObs)
            const chooser = p.b("double") ? qNet.predict(batch.nextObs) : nextTarget
            const {act, rew, done} = batch
            const y = rew.data.map((r, i) =>
                r + act.row(i)[1] * (1 - done.data[i]) * nextTarget.row(i)[argmax(chooser.row(i))])
            const q = qNet.forward(batch.obs).gather(Array.from(y, (_, i) => act.row(i)[0]))
            const objective = huber(q.sub(Tensor.column(y)), weight)
            opt.lr = p.n("lr") * (1 - step / p.n("steps"))
            opt.step(objective)
            loss = objective.item()
            meanQ = q.data.reduce((s, x) => s + x, 0) / q.rows
            maxQ = Math.max(...q.data)
            if (prioritized) {
                batch.index.forEach((slot, i) => {
                    const priority = (Math.abs(q.data[i] - y[i]) + PRIORITY_FLOOR) ** perAlpha
                    topPriority = Math.max(topPriority, priority)
                    tree.set(slot, priority)
                })
            }
            updates++
            if (updates % p.n("target_every") === 0) copyParams(target.params, qNet.params)
        }

        if (out.over) {
            yield {t: step, metrics: {return: ret, epsilon, loss, mean_q: meanQ, max_q: maxQ}, arrays: {poses}}
            obs = scaled(env.reset(rng))
            ret = 0
            poses = env.pose()
        }
    }
}
