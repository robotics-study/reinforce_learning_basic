import {Frame, RunContext} from "../../core/frame"
import {CartPole} from "../../envs/control"
import {MLP} from "../../nn/layers"
import {Adam} from "../../nn/optim"
import {Tensor} from "../../nn/tensor"
import {advantages, Collector, Distribution, fitCritic, makeCritic, mean, normalized, Policy} from "./common"

const BACKTRACKS = 10     // the line search halves the step at most this many times

type Vec = Float64Array

const dot = (a: Vec, b: Vec): number => {
    let sum = 0
    for (let i = 0; i < a.length; i++) sum += a[i] * b[i]
    return sum
}

// a + k * b
const addScaled = (a: Vec, k: number, b: Vec): Vec => a.map((x, i) => x + k * b[i])

const flatten = (parts: Vec[]): Vec => Float64Array.from(parts.flatMap((v) => Array.from(v)))

function assign(params: Tensor[], flat: Vec) {
    let at = 0
    for (const p of params) {
        p.data = flat.slice(at, at + p.data.length)
        at += p.data.length
    }
}

function gradient(scalar: Tensor, params: Tensor[]): Vec {
    for (const p of params) p.grad = null
    scalar.backward()
    return flatten(params.map((p) => p.grad ?? new Float64Array(p.data.length)))
}

// J v: how the outputs of a tanh network move when its weights move along v.
function jvp(net: MLP, x: Tensor, v: Vec): Tensor {
    let h = x
    let dh = new Tensor(x.rows, x.cols)
    let at = 0
    const next = (like: Tensor) => {
        at += like.data.length
        return new Tensor(like.rows, like.cols, v.slice(at - like.data.length, at))
    }
    net.weights.forEach((weight, k) => {
        const w = weight.detach()
        const dw = next(w)
        const db = next(net.biases[k])
        dh = dh.matmul(w).add(h.matmul(dw)).add(db)
        h = h.matmul(w).add(net.biases[k].detach())
        if (k < net.weights.length - 1) {
            h = h.tanh()
            dh = h.square().neg().add(1).mul(dh)
        }
    })
    return dh
}

// F v = mean over states of J^T M J v, with M = diag(p) - p p^T for a softmax. The autograd
// is first order, so the Hessian of the KL divergence cannot be obtained by differentiating
// twice. At the current policy that Hessian equals this product exactly: the term with second
// derivatives of the network is multiplied by the gradient of the KL with respect to the
// logits, which is zero there. J v is a forward pass, J^T u a backward one.
function fisherVectorProduct(policy: Policy, obs: Tensor, v: Vec): Vec {
    const p = policy.net.predict(obs).softmax()
    const dz = jvp(policy.net, obs, v)
    const u = p.mul(dz.sub(p.mul(dz).sum(1))).mul(1 / obs.rows)
    return gradient(policy.net.forward(obs).mul(u).sum(), policy.params)
}

// Approximate solution of A x = b that needs only products A v.
function conjugateGradient(product: (v: Vec) => Vec, b: Vec, iters: number): Vec {
    let x: Vec = new Float64Array(b.length)
    let r: Vec = b.slice()
    let d: Vec = b.slice()
    let rr = dot(r, r)
    for (let k = 0; k < iters && rr >= 1e-10; k++) {
        const ad = product(d)
        const alpha = rr / dot(d, ad)
        x = addScaled(x, alpha, d)
        r = addScaled(r, -alpha, ad)
        const rrNew = dot(r, r)
        d = addScaled(r, rrNew / rr, d)
        rr = rrNew
    }
    return x
}

// Mirrors python/rl/policy_gradient/trpo.py.
export function* run(ctx: RunContext): Generator<Frame, void, void> {
    const p = ctx.params
    const rng = ctx.rng
    const envs = Array.from({length: p.n("envs")}, () => new CartPole())
    const policy = new Policy(envs[0], p.n("hidden"), rng)
    const critic = makeCritic(envs[0], p.n("hidden"), rng)
    const criticOpt = new Adam(critic.params, p.n("critic_lr"))
    const collector = new Collector(envs, rng, p.n("reward_scale"))
    const maxKl = p.n("max_kl")

    for (let update = 1; update <= p.n("updates"); update++) {
        const batch = collector.rollout(policy, p.n("horizon"))
        const [rawAdv, target] = advantages(batch, critic, p.n("gamma"), p.n("lam"))
        const adv = normalized(rawAdv)
        const old = policy.frozen(batch.obs)
        const oldLogp = old.logProb(batch.act)
        const surrogate = (dist: Distribution) => dist.logProb(batch.act).sub(oldLogp).exp().mul(adv).mean()
        const dampedFisher = (v: Vec) => addScaled(fisherVectorProduct(policy, batch.obs, v), p.n("damping"), v)

        const g = gradient(surrogate(policy.dist(batch.obs)), policy.params)
        const direction = p.b("natural") ? conjugateGradient(dampedFisher, g, p.n("cg_iters")) : g
        // The quadratic model of the KL reaches maxKl at exactly this length.
        const curvature = dot(direction, dampedFisher(direction))
        const length = Math.sqrt(2 * maxKl / (curvature + 1e-12))

        const theta = flatten(policy.params.map((w) => w.data))
        const before = surrogate(old).item()
        let fraction = 1
        let accepted = false
        let gain = 0
        let kl = 0
        for (let k = 0; k < BACKTRACKS && !accepted; k++) {
            if (k > 0) fraction *= 0.5
            assign(policy.params, addScaled(theta, fraction * length, direction))
            const next = policy.frozen(batch.obs)
            gain = surrogate(next).item() - before
            kl = next.klFrom(old).mean().item()
            accepted = !p.b("line_search") || (gain > 0 && kl <= maxKl)
        }
        if (!accepted) {
            assign(policy.params, theta)
            fraction = gain = kl = 0
        }

        fitCritic(critic, criticOpt, batch.obs, target, p.n("critic_epochs"), p.n("minibatch"), rng)
        if (collector.returns.length) {
            yield {
                t: update * batch.rew.length,
                metrics: {
                    return: mean(collector.returns), kl, gain, fraction, entropy: old.entropy().mean().item(),
                },
                arrays: {poses: collector.poses},
            }
        }
    }
}
