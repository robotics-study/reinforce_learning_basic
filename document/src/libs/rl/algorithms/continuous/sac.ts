import {Frame, RunContext} from "../../core/frame"
import {ReplayBuffer} from "../../core/replay"
import {Rng} from "../../core/rng"
import {ControlEnv, Pendulum, PointNav} from "../../envs/control"
import {squashedLogProb} from "../../nn/distributions"
import {copyParams, MLP, softUpdate} from "../../nn/layers"
import {Adam} from "../../nn/optim"
import {noGrad, Tensor} from "../../nn/tensor"
import {average, EVAL_SEED, EVAL_STARTS, frozen, pendulumMap, Policy, randomAction, rollout, sum} from "./common"

// A standard deviation outside [e^-5, e^2] is either a spike or, after tanh, two spikes.
const LOG_STD_MIN = -5
const LOG_STD_MAX = 2

const makeEnv = (name: string): ControlEnv => (name === "pointnav" ? new PointNav() : new Pendulum())

// The robot trains from anywhere on the floor and is evaluated from the lower left. From the
// lower left alone it hardly ever meets the goal by chance, and it learns to wait in
// front of the gap between the obstacles.
function trainingStart(env: ControlEnv, rng: Rng): number[] {
    if (!(env instanceof PointNav)) return env.reset(rng)
    for (;;) {
        const x = rng.uniform(0.5, PointNav.SIZE - 0.5)
        const y = rng.uniform(0.5, PointNav.SIZE - 0.5)
        if (PointNav.OBSTACLES.every(([ox, oy, rad]) => Math.hypot(ox - x, oy - y) > rad + PointNav.RADIUS)) {
            return env.resetTo(x, y)
        }
    }
}

// Reparameterized draw a = tanh(mean + std * eps) and its log-density. The network emits a
// mean and a log standard deviation per action dimension.
function sampleAction(actor: MLP, obs: Tensor, rng: Rng): {act: Tensor; logp: Tensor} {
    const out = actor.forward(obs)
    const dim = out.cols / 2
    const mean = out.selectCols(0, dim)
    const logStd = out.selectCols(dim, 2 * dim).clip(LOG_STD_MIN, LOG_STD_MAX)
    const eps = new Tensor(out.rows, dim, Array.from({length: out.rows * dim}, () => rng.gaussian()))
    const raw = mean.add(logStd.exp().mul(eps))
    return {act: raw.tanh(), logp: squashedLogProb(raw, mean, logStd)}
}

// Mirrors python/rl/continuous/sac.py.
export function* run(ctx: RunContext): Generator<Frame, void, void> {
    const p = ctx.params
    const rng = ctx.rng
    const env = makeEnv(p.s("env"))
    const hidden = p.n("hidden")
    const gamma = p.n("gamma")
    const tau = p.n("tau")
    const actor = new MLP([env.obsDim, hidden, hidden, 2 * env.actDim], rng, "relu", 0.01)
    const criticSizes = [env.obsDim + env.actDim, hidden, hidden, 1]
    const critics = [0, 1].map(() => new MLP(criticSizes, rng))
    const criticTargets = [0, 1].map(() => new MLP(criticSizes, rng))
    criticTargets.forEach((target, k) => copyParams(target.params, critics[k].params))
    const actorOpt = new Adam(actor.params, p.n("lr"))
    const criticOpts = critics.map((critic) => new Adam(critic.params, p.n("lr")))
    // Optimizing log(alpha) keeps the temperature positive.
    const logAlpha = new Tensor(1, 1, [Math.log(p.n("alpha"))], true)
    const alphaOpt = new Adam([logAlpha], p.n("lr"))
    const targetEntropy = p.n("target_entropy") * env.actDim
    const buffer = new ReplayBuffer(p.n("buffer"), env.obsDim, env.actDim)

    const meanPolicy: Policy = (o) => actor.predict(o).selectCols(0, env.actDim).tanh()

    const frame = (t: number, entropy: number): Frame => {
        const evalRng = new Rng(EVAL_SEED)
        const envs = Array.from({length: EVAL_STARTS}, () => makeEnv(p.s("env")))
        const runs = rollout(envs, envs.map((e) => e.reset(evalRng)), meanPolicy)
        const arrays: Record<string, number[]> = {poses: runs[0].poses}
        if (env instanceof Pendulum) arrays.policy = pendulumMap(meanPolicy)
        else {
            // Sampled actions from one start show how much randomness the policy kept.
            const sampleEnvs = Array.from({length: 6}, () => new PointNav())
            const sampled: Policy = (o) => noGrad(() => sampleAction(actor, o, evalRng).act)
            rollout(sampleEnvs, sampleEnvs.map((e) => e.resetTo(1, 1)), sampled)
                .forEach((r, k) => { arrays[`sample${k}`] = r.poses })
            runs.forEach((r, k) => { arrays[`mean${k}`] = r.poses })
        }
        return {
            t,
            metrics: {return: average(runs.map((r) => sum(r.rew))), alpha: Math.exp(logAlpha.item()), entropy},
            arrays,
        }
    }

    // A uniform action on [-1, 1] has entropy log 2 per dimension.
    let entropy = env.actDim * Math.log(2)
    yield frame(0, entropy)
    let obs = trainingStart(env, rng)
    for (let step = 1; step <= p.n("steps"); step++) {
        const action = step <= p.n("warmup")
            ? randomAction(env.actDim, rng)
            : [...noGrad(() => sampleAction(actor, Tensor.fromRows([obs]), rng).act).data]
        const out = env.step(action)
        buffer.add(obs, action, out.reward, out.obs, out.terminated)
        obs = out.over ? trainingStart(env, rng) : out.obs

        if (step > p.n("warmup")) {
            const batch = buffer.sample(p.n("batch"), rng)
            const alpha = Math.exp(logAlpha.item())
            // Soft Bellman target: the entropy of the next action counts as reward.
            const next = noGrad(() => sampleAction(actor, batch.nextObs, rng))
            const xNext = Tensor.concat([batch.nextObs, next.act])
            const nextQ = criticTargets[0].predict(xNext).minimum(criticTargets[1].predict(xNext)).data
            const y = Tensor.column(batch.rew.data.map((r, i) =>
                r + gamma * (1 - batch.done.data[i]) * (nextQ[i] - alpha * next.logp.data[i])))
            const x = Tensor.concat([batch.obs, batch.act])
            critics.forEach((critic, k) => criticOpts[k].step(critic.forward(x).sub(y).square().mean()))

            // Soft policy improvement: the gradient reaches the actor through the sample.
            const {act, logp} = sampleAction(actor, batch.obs, rng)
            const sa = Tensor.concat([batch.obs, act])
            const qMin = frozen(critics[0], sa).minimum(frozen(critics[1], sa))
            actorOpt.step(logp.mul(alpha).sub(qMin).mean())
            entropy = -average(logp.data)

            if (p.b("auto_alpha")) {
                const gap = entropy - targetEntropy     // positive: more random than required
                alphaOpt.step(logAlpha.exp().mul(gap))
            }

            criticTargets.forEach((target, k) => softUpdate(target.params, critics[k].params, tau))
        }

        if (step % p.n("eval_every") === 0) yield frame(step, entropy)
    }
}
