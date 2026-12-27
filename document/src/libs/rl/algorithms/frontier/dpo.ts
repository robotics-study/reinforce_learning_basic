import {Frame, RunContext} from "../../core/frame"
import {Adam} from "../../nn/optim"
import {Tensor} from "../../nn/tensor"
import {
    clone, corpusSentence, fitCorpus, generate, padded, preferencePairs, sum, TinyLM, TokenBatch, Tokens, goldScore,
    WORDS,
} from "./common"

const SHOWN = 8     // strings sent to the scene

// Mean loss over comparisons, one row each. For dpo and ipo the inputs are
// log pi(y) - log pi_ref(y). For simpo they are the mean log-probability per token under
// the policy alone.
export function preferenceLoss(kind: string, good: Tensor, bad: Tensor, beta: number, margin: number): Tensor {
    const gap = good.sub(bad)
    // -log sigmoid(beta * gap)
    if (kind === "dpo") return gap.mul(-beta).softplus().mean()
    // regression of the gap to 1 / (2 beta) (Azar et al., 2023)
    if (kind === "ipo") return gap.sub(1 / (2 * beta)).square().mean()
    // simpo: -log sigmoid(gap / beta - margin) (Meng et al., 2024)
    return gap.mul(-1 / beta).add(margin).softplus().mean()
}

// The implicit reward of each string, up to the factor beta.
export function stringScores(kind: string, policy: TinyLM, reference: TinyLM, strings: Tokens[]): Tensor {
    const data = new TokenBatch(policy, strings.map(() => []), strings)
    if (kind === "simpo") {
        return data.perString(strings.map((s) => 1 / s.length)).matmul(data.logProbs(policy))
    }
    return data.perString().matmul(data.logProbs(policy).sub(data.logProbsFixed(reference)))
}

function meanLogRatio(policy: TinyLM, reference: TinyLM, strings: Tokens[]): number {
    const data = new TokenBatch(policy, strings.map(() => []), strings)
    return sum(data.logProbsFixed(policy).sub(data.logProbsFixed(reference)).data) / strings.length
}

// Mirrors python/rl/frontier/dpo.py.
export function* run(ctx: RunContext): Generator<Frame, void, void> {
    const p = ctx.params
    const rng = ctx.rng
    const size = [p.n("window"), p.n("embed"), p.n("hidden")] as const
    const kind = p.s("loss")
    const beta = p.n("beta")
    const maxNew = p.n("max_new")
    const nEval = p.n("eval_strings")

    const reference = new TinyLM(WORDS.length, WORDS.length, ...size, rng)
    fitCorpus(reference, () => [[], corpusSentence(rng)], p.n("pretrain_steps"), 32, 0.01)
    const pairs = preferencePairs(reference, p.n("pairs"), maxNew, rng)
    const policy = clone(reference, rng)
    const opt = new Adam(policy.params, p.n("lr"), 1)

    // A fixed subset is enough to follow how likely the data itself becomes.
    const preferredProbe = pairs.slice(0, nEval).map((c) => c[0])
    const dispreferredProbe = pairs.slice(0, nEval).map((c) => c[1])
    for (let step = 0; step <= p.n("steps"); step++) {
        if (step % p.n("report_every") === 0) {
            const outs = generate(policy, Array.from({length: nEval}, () => []), maxNew, rng)
            yield {
                t: step,
                metrics: {
                    gold: sum(outs.map(goldScore)) / nEval,
                    kl: meanLogRatio(policy, reference, outs),
                    preferred: meanLogRatio(policy, reference, preferredProbe),
                    dispreferred: meanLogRatio(policy, reference, dispreferredProbe),
                },
                arrays: {
                    strings: padded(outs.slice(0, SHOWN), maxNew),
                    gold_scores: outs.slice(0, SHOWN).map(goldScore),
                },
            }
        }
        const batch = Array.from({length: p.n("batch")}, () => pairs[rng.integer(pairs.length)])
        const good = stringScores(kind, policy, reference, batch.map((c) => c[0]))
        const bad = stringScores(kind, policy, reference, batch.map((c) => c[1]))
        opt.step(preferenceLoss(kind, good, bad, beta, p.n("margin")))
    }
}
