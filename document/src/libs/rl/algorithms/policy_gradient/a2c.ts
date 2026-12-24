import {Frame, RunContext} from "../../core/frame"
import {CartPole} from "../../envs/control"
import {Adam} from "../../nn/optim"
import {advantages, Collector, makeCritic, mean, Policy, std, valueLoss} from "./common"

// Mirrors python/rl/policy_gradient/a2c.py.
export function* run(ctx: RunContext): Generator<Frame, void, void> {
    const p = ctx.params
    const rng = ctx.rng
    const envs = Array.from({length: p.n("envs")}, () => new CartPole())
    const policy = new Policy(envs[0], p.n("hidden"), rng)
    const critic = makeCritic(envs[0], p.n("hidden"), rng)
    const actorOpt = new Adam(policy.params, p.n("lr"), 0.5)
    const criticOpt = new Adam(critic.params, p.n("critic_lr"))
    const collector = new Collector(envs, rng, p.n("reward_scale"))
    const perUpdate = p.n("envs") * p.n("horizon")

    for (let update = 1; update <= Math.floor(p.n("steps") / perUpdate); update++) {
        const batch = collector.rollout(policy, p.n("horizon"))
        const [adv, target] = advantages(batch, critic, p.n("gamma"), p.n("lam"))
        const value = mean(target.sub(adv).data) / p.n("reward_scale")

        // The advantage is a constant here: the actor loss must not train the critic.
        const dist = policy.dist(batch.obs)
        const entropy = dist.entropy().mean()
        const gain = dist.logProb(batch.act).mul(adv).mean()
        actorOpt.step(gain.add(entropy.mul(p.n("entropy_coef"))).neg())
        criticOpt.step(valueLoss(critic, batch.obs, target))

        if (collector.returns.length) {
            yield {
                t: update * perUpdate,
                metrics: {return: mean(collector.returns), entropy: entropy.item(), adv_std: std(adv.data), value},
                arrays: {poses: collector.poses},
            }
        }
    }
}
