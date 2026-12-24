import {Frame, RunContext} from "../../core/frame"
import {argmax} from "../../core/policy"
import {Params} from "../../core/params"
import {gae} from "../../core/returns"
import {Rng} from "../../core/rng"
import {NOMINAL, Physics, VariableCartPole} from "../../envs/variable_cartpole"
import {MLP} from "../../nn/layers"
import {Adam} from "../../nn/optim"
import {noGrad, Tensor} from "../../nn/tensor"
import {sum} from "./common"
import {clippedObjective, standardized} from "../../nn/objectives"

type Axis = keyof Physics

// Test values of each constant. The nominal value is NOMINAL.
const RANGES: Record<Axis, number[]> = {
    length: [0.1, 0.2, 0.35, 0.5, 0.75, 1, 1.5, 2, 3, 4, 5],
    force: [2, 3, 4, 6, 8, 10, 15, 20, 30, 40],
    delay: [0, 1, 2, 3, 4, 5, 6],
}

const physics = (axis: Axis, value: number): Physics => ({...NOMINAL, [axis]: value})

const lowest = (axis: Axis) => RANGES[axis][0]
const highest = (axis: Axis) => RANGES[axis][RANGES[axis].length - 1]

// The interval around the nominal value that covers a share `width` of the test range.
function trainingRange(axis: Axis, width: number): [number, number] {
    const mid = NOMINAL[axis]
    return [mid - width * (mid - lowest(axis)), mid + width * (highest(axis) - mid)]
}

function draw(axis: Axis, width: number, rng: Rng): number {
    const [low, high] = trainingRange(axis, width)
    if (axis === "delay") return low + rng.integer(Math.floor(high - low) + 1)
    // Uniform in the logarithm: halving a length matters as much as doubling it.
    return low * Math.exp(rng.uniform() * Math.log(high / low))
}

// The constant scaled to [-1, 1] for a privileged policy.
function feature(axis: Axis, value: number): number {
    const [low, high] = [lowest(axis), highest(axis)]
    if (axis === "delay") return 2 * value / high - 1
    return 2 * Math.log(value / low) / Math.log(high / low) - 1
}

// PPO on one policy, with its own system and its own distribution of physics.
class Learner {
    private axis: Axis
    private system = new VariableCartPole()
    private actor: MLP
    private critic: MLP
    private opt: Adam
    private value = 0
    private obs: number[]

    constructor(private p: Params, private width: number, private privileged: boolean, private rng: Rng) {
        this.axis = p.s("axis") as Axis
        const nIn = this.system.obsDim + (privileged ? 1 : 0)
        this.actor = new MLP([nIn, p.n("hidden"), this.system.nActions], rng, "tanh", 0.1)
        this.critic = new MLP([nIn, p.n("hidden"), 1], rng, "tanh")
        this.opt = new Adam([...this.actor.params, ...this.critic.params], p.n("lr"), 0.5)
        this.obs = this.begin()
    }

    private observe(state: number[], value: number): number[] {
        return this.privileged ? [...state, feature(this.axis, value)] : state
    }

    private begin(): number[] {
        this.value = draw(this.axis, this.width, this.rng)
        return this.observe(this.system.reset(this.rng, physics(this.axis, this.value)), this.value)
    }

    // Collect one batch and update the policy and the critic.
    iterate() {
        const {p, rng} = this
        const n = p.n("horizon")
        const obs: number[][] = []
        const nxt: number[][] = []
        const acts: number[] = []
        const rew: number[] = []
        const terminated: boolean[] = []
        const over: boolean[] = []
        for (let k = 0; k < n; k++) {
            const a = rng.categorical(noGrad(() => this.actor.predict(this.obs).softmax()).data)
            const out = this.system.step(a)
            obs.push(this.obs)
            acts.push(a)
            rew.push(out.reward)
            nxt.push(this.observe(out.obs, this.value))
            terminated.push(out.terminated)
            over.push(out.over)
            this.obs = out.over ? this.begin() : nxt[k]
        }

        const x = Tensor.fromRows(obs)
        const old = noGrad(() => this.actor.forward(x).logSoftmax().gather(acts)).data
        const v = this.critic.predict(x).data
        const vNext = this.critic.predict(Tensor.fromRows(nxt)).data
        const adv = gae(rew, v, vNext, terminated, over, p.n("gamma"), p.n("lam"))
        const target = adv.map((a, i) => a + v[i])
        const scaled = standardized(adv)
        const size = p.n("minibatch")
        const pick = (src: ArrayLike<number>, idx: number[]) => Tensor.column(idx.map((i) => src[i]))
        for (let e = 0; e < p.n("epochs"); e++) {
            const order = rng.permutation(n)
            for (let start = 0; start < n; start += size) {
                const idx = order.slice(start, start + size)
                const part = Tensor.fromRows(idx.map((i) => obs[i]))
                const logP = this.actor.forward(part).logSoftmax().gather(idx.map((i) => acts[i]))
                const gain = clippedObjective(logP, pick(old, idx), pick(scaled, idx), p.n("clip")).mean()
                // Returns approach 100, so the critic's error is scaled down before it is added.
                const fit = this.critic.forward(part).sub(pick(target, idx)).square().mean().mul(0.001)
                this.opt.step(fit.sub(gain))
            }
        }
    }

    // Mean length of greedy episodes at every test value of the constant.
    robustness(episodes: number, rng: Rng): number[] {
        return RANGES[this.axis].map((value) => {
            let total = 0
            for (let k = 0; k < episodes; k++) {
                const system = new VariableCartPole()
                let state = system.reset(rng, physics(this.axis, value))
                let over = false
                while (!over) {
                    const step = system.step(argmax(this.actor.predict(this.observe(state, value)).data))
                    state = step.obs
                    over = step.over
                    total++
                }
            }
            return total / episodes
        })
    }
}

// Mirrors python/rl/frontier/domain_randomization.py.
export function* run(ctx: RunContext): Generator<Frame, void, void> {
    const p = ctx.params
    const rng = ctx.rng
    const axis = p.s("axis") as Axis
    const values = RANGES[axis]
    const fixed = new Learner(p, 0, false, rng)
    const randomized = new Learner(p, p.n("width"), p.b("privileged"), rng)
    const here = values.indexOf(NOMINAL[axis])
    for (let it = 0; it <= p.n("iters"); it++) {
        if (it % p.n("eval_every") === 0) {
            const a = fixed.robustness(p.n("eval_episodes"), rng)
            const b = randomized.robustness(p.n("eval_episodes"), rng)
            yield {
                t: it * p.n("horizon"),
                metrics: {
                    fixed_nominal: a[here], random_nominal: b[here],
                    fixed_mean: sum(a) / a.length, random_mean: sum(b) / b.length,
                },
                arrays: {values: [...values], fixed: a, random: b, range: trainingRange(axis, p.n("width"))},
            }
        }
        fixed.iterate()
        randomized.iterate()
    }
}
