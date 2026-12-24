import {Frame, RunContext} from "../../core/frame"
import {discountedReturns} from "../../core/returns"
import {CartPole} from "../../envs/control"
import {Adam} from "../../nn/optim"
import {Tensor} from "../../nn/tensor"
import {fitCritic, makeCritic, mean, Policy} from "./common"

interface Episode {
    obs: number[][]
    act: number[][]
    toGo: number[]
}

// Scalar whose gradient is minus the sum of weight * grad log pi (Adam minimizes).
const surrogate = (policy: Policy, obs: number[][], act: number[][], weight: number[]): Tensor =>
    policy.dist(Tensor.fromRows(obs)).logProb(Tensor.fromRows(act)).mul(Tensor.column(weight)).sum().neg()

function gradient(loss: Tensor, params: Tensor[]): number[] {
    for (const p of params) p.grad = null
    loss.backward()
    return params.flatMap((p) => Array.from(p.grad!))
}

// Root of the total variance of one episode's gradient, summed over all weights.
function gradientNoise(grads: number[][]): number {
    let total = 0
    for (let j = 0; j < grads[0].length; j++) {
        const column = grads.map((g) => g[j])
        const m = mean(column)
        total += column.reduce((sum, x) => sum + (x - m) * (x - m), 0) / (grads.length - 1)
    }
    return Math.sqrt(total)
}

// Mirrors python/rl/policy_gradient/reinforce.py.
export function* run(ctx: RunContext): Generator<Frame, void, void> {
    const p = ctx.params
    const rng = ctx.rng
    const task = new CartPole()
    const policy = new Policy(task, p.n("hidden"), rng)
    const critic = makeCritic(task, p.n("hidden"), rng)
    const opt = new Adam(policy.params, p.n("lr"))
    const criticOpt = new Adam(critic.params, p.n("critic_lr"))

    let steps = 0
    for (let update = 0; update < p.n("updates"); update++) {
        const episodes: Episode[] = []
        const returns: number[] = []
        let poses: number[] = []
        for (let e = 0; e < p.n("episodes"); e++) {
            const [obsList, actList, rewards]: [number[][], number[][], number[]] = [[], [], []]
            let obs = task.reset(rng)
            let over = false
            poses = task.pose()
            while (!over) {
                const action = policy.frozen(Tensor.fromRows([obs])).sample(rng)[0]
                const out = task.step(action)
                obsList.push(obs)
                actList.push(action)
                rewards.push(out.reward)
                poses.push(...task.pose())
                obs = out.obs
                over = out.over
            }
            episodes.push({obs: obsList, act: actList, toGo: discountedReturns(rewards, p.n("gamma"))})
            returns.push(rewards.reduce((a, b) => a + b, 0))
            steps += rewards.length
        }

        const weights = episodes.map(({obs, toGo}) => {
            const weight = p.b("reward_to_go") ? toGo : toGo.map(() => toGo[0])
            if (!p.b("baseline")) return weight
            const values = critic.predict(Tensor.fromRows(obs)).data
            return weight.map((g, t) => g - values[t])
        })
        const noise = gradientNoise(episodes.map((e, k) =>
            gradient(surrogate(policy, e.obs, e.act, weights[k]), policy.params)))
        const obsAll = episodes.flatMap((e) => e.obs)
        const entropy = policy.frozen(Tensor.fromRows(obsAll)).entropy().mean().item()
        const loss = surrogate(policy, obsAll, episodes.flatMap((e) => e.act), weights.flat()).mul(1 / episodes.length)
        const norm = opt.step(loss)

        // The baseline is fitted after its use: a baseline fitted to these same returns
        // would depend on the actions it is compared with.
        if (p.b("baseline")) {
            fitCritic(critic, criticOpt, Tensor.fromRows(obsAll), Tensor.column(episodes.flatMap((e) => e.toGo)),
                p.n("critic_epochs"), p.n("batch"), rng)
        }
        yield {
            t: steps, metrics: {return: mean(returns), grad_noise: noise, grad_norm: norm, entropy}, arrays: {poses},
        }
    }
}
