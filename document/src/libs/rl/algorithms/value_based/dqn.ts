import {Frame, RunContext} from "../../core/frame"
import {argmax} from "../../core/policy"
import {ReplayBuffer} from "../../core/replay"
import {CartPole} from "../../envs/control"
import {copyParams, MLP} from "../../nn/layers"
import {Adam} from "../../nn/optim"
import {Tensor} from "../../nn/tensor"

// Brings position, velocity, angle, and angular velocity to a similar size. The angle that
// decides everything stays within 0.21 rad, while velocities reach 3.
const OBS_SCALE = [1 / 2.4, 0.5, 1 / 0.21, 0.5]
const scaled = (obs: number[]): number[] => obs.map((x, i) => x * OBS_SCALE[i])

// Mean Huber loss. With small = clip(e), small * (e - small / 2) gives both branches at once.
export function huber(error: Tensor): Tensor {
    const small = error.clip(-1, 1)
    return small.mul(error.sub(small.mul(0.5))).mean()
}

// Mirrors python/rl/value_based/dqn.py.
export function* run(ctx: RunContext): Generator<Frame, void, void> {
    const p = ctx.params
    const rng = ctx.rng
    const env = new CartPole()
    const sizes = [env.obsDim, p.n("hidden"), p.n("hidden"), env.nActions]
    const qNet = new MLP(sizes, rng)
    const target = new MLP(sizes, rng)
    copyParams(target.params, qNet.params)
    const opt = new Adam(qNet.params, p.n("lr"), 10)
    const buffer = new ReplayBuffer(p.n("buffer"), env.obsDim, 1)
    const batchSize = p.n("batch")
    const gamma = p.n("gamma")

    // Value of a policy that never falls, the reference for the learned values.
    const fallOnly = p.s("reward") === "fall"
    const perfectQ = fallOnly || gamma === 1 ? 0 : 1 / (1 - gamma)

    let obs = scaled(env.reset(rng))
    let ret = 0
    let updates = 0
    let loss = 0
    let meanQ = 0
    let poses = env.pose()
    for (let step = 1; step <= p.n("steps"); step++) {
        const epsilon = Math.max(p.n("eps_end"), 1 - (1 - p.n("eps_end")) * step / p.n("eps_decay"))
        const action = rng.uniform() < epsilon ? rng.integer(env.nActions) : argmax(qNet.predict(obs).data)
        const out = env.step([action])
        const reward = fallOnly ? (out.terminated ? -1 : 0) : out.reward
        const nextObs = scaled(out.obs)
        const slot = buffer.add(obs, [action], reward, nextObs, out.terminated)
        obs = nextObs
        ret += out.reward
        poses = poses.concat(env.pose())

        if (step >= p.n("warmup") && step % p.n("train_every") === 0) {
            // Ablation: the latest, strongly correlated transitions.
            const recent = () => Array.from({length: Math.min(batchSize, buffer.size)},
                (_, k) => (slot - k + buffer.capacity) % buffer.capacity)
            const batch = p.b("use_replay") ? buffer.sample(batchSize, rng) : buffer.gather(recent())
            const next = (p.b("use_target") ? target : qNet).predict(batch.nextObs)
            const y = batch.rew.data.map((r, i) =>
                r + gamma * (1 - batch.done.data[i]) * Math.max(...next.row(i)))
            const q = qNet.forward(batch.obs).gather(batch.act.data)
            const objective = huber(q.sub(Tensor.column(y)))
            if (p.b("lr_decay")) opt.lr = p.n("lr") * (1 - step / p.n("steps"))
            opt.step(objective)
            loss = objective.item()
            meanQ = q.data.reduce((s, x) => s + x, 0) / q.rows
            updates++
            if (updates % p.n("target_every") === 0) copyParams(target.params, qNet.params)
        }

        if (out.over) {
            yield {t: step, metrics: {return: ret, epsilon, loss, mean_q: meanQ, perfect_q: perfectQ}, arrays: {poses}}
            obs = scaled(env.reset(rng))
            ret = 0
            poses = env.pose()
        }
    }
}
