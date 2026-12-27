import {Frame, RunContext} from "../../core/frame"
import {gae} from "../../core/returns"
import {Rng} from "../../core/rng"
import {MLP} from "../../nn/layers"
import {Adam} from "../../nn/optim"
import {Tensor} from "../../nn/tensor"
import {
    clone, corpusSentence, fitCorpus, generate, padded, preferencePairs, sum, TinyLM, TokenBatch, Tokens, goldScore, WORDS,
} from "./common"
import {clippedObjective, standardized} from "../../nn/objectives"

const SHOWN = 8     // strings sent to the scene

export function wordCounts(strings: Tokens[]): Tensor {
    const out = new Tensor(strings.length, WORDS.length)
    strings.forEach((s, i) => s.forEach((tok) => {
        out.data[i * WORDS.length + tok]++
    }))
    return out
}

// Scalar score of a string, computed from its word counts. It cannot see word order and has
// only met strings of the reference model, so it is an imperfect proxy in the same way that
// a real reward model is.
export class RewardModel {
    private net: MLP
    private mean = 0

    constructor(hidden: number, rng: Rng) {
        this.net = new MLP([WORDS.length, hidden, 1], rng)
    }

    // Minimize -log sigmoid(r(preferred) - r(dispreferred)); return the training accuracy.
    fit(pairs: Array<[Tokens, Tokens]>, steps: number, lr: number): number {
        const good = wordCounts(pairs.map((p) => p[0]))
        const bad = wordCounts(pairs.map((p) => p[1]))
        const opt = new Adam(this.net.params, lr)
        for (let k = 0; k < steps; k++) {
            opt.step(this.net.forward(bad).sub(this.net.forward(good)).softplus().mean())
        }
        const g = this.net.predict(good).data
        const b = this.net.predict(bad).data
        // Comparisons fix the reward only up to a constant. Centering it keeps the critic small.
        this.mean = (sum(g) + sum(b)) / (2 * pairs.length)
        return g.filter((v, i) => v - b[i] > 0).length / pairs.length
    }

    score(strings: Tokens[]): number[] {
        return Array.from(this.net.predict(wordCounts(strings)).data, (v) => v - this.mean)
    }
}

// Mirrors python/rl/frontier/rlhf.py.
export function* run(ctx: RunContext): Generator<Frame, void, void> {
    const p = ctx.params
    const rng = ctx.rng
    const size = [p.n("window"), p.n("embed"), p.n("hidden")] as const
    const n = p.n("batch")
    const maxNew = p.n("max_new")
    const beta = p.n("beta")
    const prompts: Tokens[] = Array.from({length: n}, () => [])

    const reference = new TinyLM(WORDS.length, WORDS.length, ...size, rng)
    fitCorpus(reference, () => [[], corpusSentence(rng)], p.n("pretrain_steps"), 32, 0.01)
    const model = new RewardModel(p.n("rm_hidden"), rng)
    const pairs = preferencePairs(reference, p.n("pairs"), maxNew, rng)
    const accuracy = model.fit(pairs, p.n("rm_steps"), p.n("rm_lr"))

    const policy = clone(reference, rng)
    const critic = new TinyLM(WORDS.length, 1, ...size, rng)
    const opt = new Adam(policy.params, p.n("lr"), 1)
    const criticOpt = new Adam(critic.params, p.n("lr"), 1)
    for (let it = 0; it <= p.n("iters"); it++) {
        const outs = generate(policy, prompts, maxNew, rng)
        const data = new TokenBatch(policy, prompts, outs)
        const old = data.logProbsFixed(policy)
        const logRatio = old.sub(data.logProbsFixed(reference)).data
        const scores = model.score(outs)
        yield {
            t: it,
            metrics: {
                proxy: sum(scores) / n, gold: sum(outs.map(goldScore)) / n,
                kl: sum(logRatio) / n, rm_accuracy: accuracy,
            },
            arrays: {
                strings: padded(outs.slice(0, SHOWN), maxNew),
                proxy_scores: scores.slice(0, SHOWN),
                gold_scores: outs.slice(0, SHOWN).map(goldScore),
            },
        }

        // The reward model gives one score, at the last token. The KL penalty is per token.
        const rewards = data.last.map((last, k) => -beta * logRatio[k] + (last ? scores[data.owner[k]] : 0))
        const values = critic.predict(data.contexts).data
        const following = data.last.map((last, k) => (last ? 0 : values[k + 1]))
        const adv = gae(rewards, values, following, data.last, data.last, 1, p.n("lam"))
        const targets = Tensor.column(adv.map((a, k) => a + values[k]))
        const scaled = Tensor.column(standardized(adv))
        for (let e = 0; e < p.n("epochs"); e++) {
            opt.step(clippedObjective(data.logProbs(policy), old, scaled, p.n("clip")).mean().neg())
            criticOpt.step(critic.forward(data.contexts).sub(targets).square().mean())
        }
    }
}
