import {Frame, RunContext} from "../../core/frame"
import {CartPole, ControlEnv, Pendulum} from "../../envs/control"
import {Adam} from "../../nn/optim"
import {Tensor} from "../../nn/tensor"
import {advantages, Collector, makeCritic, mean, minibatches, normalized, Policy, valueLoss} from "./common"

// min(r A, clip(r) A): moving r past the clip range does not increase the objective.
const clippedObjective = (ratio: Tensor, adv: Tensor, clip: number): Tensor =>
    ratio.mul(adv).minimum(ratio.clip(1 - clip, 1 + clip).mul(adv))

// Penalty coefficient for the next update (section 4 of the paper).
function adapted(beta: number, kl: number, target: number): number {
    if (kl > 1.5 * target) return beta * 2
    return kl < target / 1.5 ? beta / 2 : beta
}

// Mirrors python/rl/policy_gradient/ppo.py.
export function* run(ctx: RunContext): Generator<Frame, void, void> {
    const p = ctx.params
    const rng = ctx.rng
    const envs: ControlEnv[] = Array.from({length: p.n("envs")},
        () => (p.s("env") === "cartpole" ? new CartPole() : new Pendulum()))
    const policy = new Policy(envs[0], p.n("hidden"), rng)
    const critic = makeCritic(envs[0], p.n("hidden"), rng)
    const actorOpt = new Adam(policy.params, p.n("lr"), 0.5)
    const criticOpt = new Adam(critic.params, p.n("lr"))
    const collector = new Collector(envs, rng, p.n("reward_scale"))
    const perUpdate = p.n("envs") * p.n("horizon")
    const objective = p.s("objective")
    const clip = p.n("clip")
    let beta = 1

    for (let update = 1; update <= Math.floor(p.n("steps") / perUpdate); update++) {
        const batch = collector.rollout(policy, p.n("horizon"))
        if (!p.b("bootstrap_timeout")) {      // ablation: treat the time limit as a failure
            batch.terminated = batch.terminated.map((end, i) => end || batch.truncated[i])
        }
        // Computed once per batch, before the critic changes.
        const [adv, target] = advantages(batch, critic, p.n("gamma"), p.n("lam"))
        const value = mean(target.sub(adv).data) / p.n("reward_scale")
        const old = policy.frozen(batch.obs)
        const oldLogp = old.logProb(batch.act)

        for (let epoch = 0; epoch < p.n("epochs"); epoch++) {
            for (const idx of minibatches(perUpdate, p.n("minibatch"), rng)) {
                const obs = batch.obs.selectRows(idx)
                const a = adv.selectRows(idx)
                const weight = p.b("normalize_adv") ? normalized(a) : a
                const dist = policy.dist(obs)
                const ratio = dist.logProb(batch.act.selectRows(idx)).sub(oldLogp.selectRows(idx)).exp()
                let gain = (objective === "clip" ? clippedObjective(ratio, weight, clip) : ratio.mul(weight)).mean()
                if (objective === "kl_penalty") gain = gain.sub(dist.klFrom(old.rows(idx)).mean().mul(beta))
                const bonus = dist.entropy().mean().mul(p.n("entropy_coef"))
                actorOpt.step(gain.add(bonus).neg())
                criticOpt.step(valueLoss(critic, obs, target.selectRows(idx)))
            }
        }

        const next = policy.frozen(batch.obs)
        const kl = next.klFrom(old).mean().item()
        const ratios = next.logProb(batch.act).sub(oldLogp).exp().data
        beta = adapted(beta, kl, p.n("target_kl"))
        if (collector.returns.length) {
            yield {
                t: update * perUpdate,
                metrics: {
                    return: mean(collector.returns), kl,
                    clip_fraction: mean(ratios.map((r) => (Math.abs(r - 1) > clip ? 1 : 0))),
                    entropy: old.entropy().mean().item(), value,
                },
                arrays: {poses: collector.poses},
            }
        }
    }
}
