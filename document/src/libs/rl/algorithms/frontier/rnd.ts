import {Frame, RunContext} from "../../core/frame"
import {gae} from "../../core/returns"
import {Rng} from "../../core/rng"
import {CHANNELS, Rooms} from "../../envs/rooms"
import {categoricalEntropy} from "../../nn/distributions"
import {MLP} from "../../nn/layers"
import {Adam} from "../../nn/optim"
import {noGrad, Tensor} from "../../nn/tensor"
import {sum} from "./common"
import {clippedObjective, standardized} from "../../nn/objectives"

// Intrinsic reward for a transition, high when the observation it leads to is novel.
export class Bonus {
    readonly counts: number[]
    private target: MLP
    private predictor: MLP
    private opt: Adam

    constructor(readonly kind: string, env: Rooms, hidden: number, features: number, lr: number, rng: Rng) {
        this.counts = new Array<number>(env.nStates).fill(0)
        const forward = kind === "forward"
        this.target = new MLP([env.obsDim, hidden, features], rng)
        // One more layer than the target, so the target is inside the predictor's reach.
        this.predictor = new MLP([env.obsDim + (forward ? env.nActions : 0), hidden, hidden,
            forward ? env.obsDim : features], rng)
        this.opt = new Adam(this.predictor.params, lr)
    }

    // Input and regression target of the predictor.
    private task(x: Tensor, nxt: Tensor): [Tensor, Tensor] {
        return this.kind === "forward" ? [x, nxt] : [nxt, this.target.predict(nxt)]
    }

    rewards(x: Tensor, nxt: Tensor, states: number[]): number[] {
        if (this.kind === "none") return states.map(() => 0)
        if (this.kind === "count") return states.map((s) => 1 / Math.sqrt(this.counts[s] + 1))
        const [inp, want] = this.task(x, nxt)
        return Array.from(noGrad(() => this.predictor.forward(inp).sub(want).square().mean(1)).data)
    }

    learn(x: Tensor, nxt: Tensor) {
        if (this.kind !== "forward" && this.kind !== "rnd") return
        const [inp, want] = this.task(x, nxt)
        this.opt.step(this.predictor.forward(inp).sub(want).square().mean())
    }
}

// Running standard deviation of the discounted intrinsic return.
export class ReturnScale {
    private ret = 0
    private n = 0
    private mean = 0
    private m2 = 0

    constructor(private gamma: number) {}

    update(rewards: number[]): number {
        for (const r of rewards) {
            this.ret = this.gamma * this.ret + r
            this.n++
            const delta = this.ret - this.mean
            this.mean += delta / this.n
            this.m2 += delta * (this.ret - this.mean)
        }
        return Math.sqrt(this.m2 / this.n) + 1e-8
    }
}

const oneHot = (a: number, n: number): number[] => Array.from({length: n}, (_, k) => (k === a ? 1 : 0))

// Mean bonus of the four moves out of each cell right now, averaged over the channels.
function bonusMap(bonus: Bonus, env: Rooms, free: number[]): number[] {
    const rows: number[][] = []
    const nexts: number[][] = []
    const moves: Array<{cell: number; end: number; share: number}> = []
    for (const s of free) {
        for (let a = 0; a < env.nActions; a++) {
            const end = env.world.outcomes(s, a)[0].state
            const nChannels = env.watching(s) || env.watching(end) ? CHANNELS : 1
            for (let c = 0; c < nChannels; c++) {
                rows.push([...env.observe(s, env.watching(s) ? c : -1), ...oneHot(a, env.nActions)])
                nexts.push(env.observe(end, env.watching(end) ? c : -1))
                moves.push({cell: s, end, share: 1 / (env.nActions * nChannels)})
            }
        }
    }
    const paid = bonus.rewards(Tensor.fromRows(rows), Tensor.fromRows(nexts), moves.map((m) => m.end))
    const out = new Array<number>(env.nStates).fill(0)
    moves.forEach((m, i) => {
        out[m.cell] += paid[i] * m.share
    })
    return out
}

// Mirrors python/rl/frontier/rnd.py.
export function* run(ctx: RunContext): Generator<Frame, void, void> {
    const p = ctx.params
    const rng = ctx.rng
    const env = new Rooms(p.n("max_steps"), p.b("noisy_tv"))
    const logits = new Tensor(env.nStates, env.nActions, undefined, true)
    const vExt = new Tensor(env.nStates, 1, undefined, true)
    const vInt = new Tensor(env.nStates, 1, undefined, true)
    const opt = new Adam([logits, vExt, vInt], p.n("lr"))
    const bonus = new Bonus(p.s("bonus"), env, p.n("hidden"), p.n("features"), p.n("predictor_lr"), rng)
    const scale = new ReturnScale(p.n("gamma_int"))
    const lam = p.n("lam")
    const horizon = p.n("horizon")
    const episodic = p.b("episodic")
    const free = Array.from({length: env.nStates}, (_, s) => s).filter((s) => !env.world.isWall(s))

    let obs = env.reset(rng)
    let path = [env.state]
    let lastPath = path
    for (let it = 1; it <= p.n("iters"); it++) {
        const probs = noGrad(() => logits.softmax())
        const states: number[] = []
        const actions: number[] = []
        const arrived: number[] = []        // where the action led, before any reset
        const following: number[] = []      // the state in which the agent acts next
        const rows: number[][] = []
        const nexts: number[][] = []
        const reward: number[] = []
        const terminated: boolean[] = []
        const over: boolean[] = []
        let episodes = 0
        let tv = 0
        for (let k = 0; k < horizon; k++) {
            const s = env.state
            const a = rng.categorical(probs.row(s))
            const out = env.step(a, rng)
            states.push(s)
            actions.push(a)
            arrived.push(env.state)
            rows.push([...obs, ...oneHot(a, env.nActions)])
            nexts.push(out.obs)
            reward.push(out.reward)
            terminated.push(out.terminated)
            over.push(out.over)
            if (env.world.cells[env.state] === "T") tv++
            obs = out.obs
            path.push(env.state)
            if (out.over) {
                episodes++
                obs = env.reset(rng)
                lastPath = path
                path = [env.state]
            }
            following.push(env.state)
        }

        const x = Tensor.fromRows(rows)
        const nxt = Tensor.fromRows(nexts)
        const raw = bonus.rewards(x, nxt, arrived)
        const sigma = scale.update(raw)
        const at = (v: Tensor, cells: number[]) => cells.map((s) => v.data[s])
        const [ve, vi] = [at(vExt, states), at(vInt, states)]
        const advE = gae(reward, ve, at(vExt, arrived), terminated, over, p.n("gamma_ext"), lam)
        // The non-episodic stream runs on through the reset: the next state is the start cell.
        const no = new Array<boolean>(horizon).fill(false)
        const advI = gae(raw.map((r) => r / sigma), vi, at(vInt, episodic ? arrived : following),
            episodic ? terminated : no, episodic ? over : no, p.n("gamma_int"), lam)

        const old = noGrad(() => logits.selectRows(states).logSoftmax().gather(actions))
        const mixed = advE.map((e, i) => p.n("ext_coef") * e + p.n("int_coef") * advI[i])
        const adv = Tensor.column(standardized(mixed))
        const goalE = Tensor.column(advE.map((a, i) => a + ve[i]))
        const goalI = Tensor.column(advI.map((a, i) => a + vi[i]))
        for (let e = 0; e < p.n("epochs"); e++) {
            const z = logits.selectRows(states)
            const gain = clippedObjective(z.logSoftmax().gather(actions), old, adv, p.n("clip"))
            const fit = vExt.selectRows(states).sub(goalE).square()
                .add(vInt.selectRows(states).sub(goalI).square())
            opt.step(fit.mean().mul(0.5).sub(gain.mean())
                .sub(categoricalEntropy(z).mean().mul(p.n("entropy"))))
            bonus.learn(x, nxt)
        }
        for (const s of arrived) bonus.counts[s]++
        yield {
            t: it * horizon,
            metrics: {
                success: sum(reward) / Math.max(1, episodes),
                coverage: free.filter((s) => bonus.counts[s] > 0).length / free.length,
                bonus: sum(raw) / horizon,
                tv: tv / horizon,
            },
            arrays: {visits: [...bonus.counts], bonus: bonusMap(bonus, env, free), path: lastPath},
        }
    }
}
