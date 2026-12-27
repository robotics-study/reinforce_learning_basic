import {Frame, RunContext} from "../../core/frame"
import {Params} from "../../core/params"
import {Rng} from "../../core/rng"
import {Adam} from "../../nn/optim"
import {Tensor} from "../../nn/tensor"
import {clone, END, fitCorpus, generate, padded, sum, TinyLM, TokenBatch, Tokens} from "./common"
import {clippedObjective} from "../../nn/objectives"

// Token 0 ends a string, tokens 1 to 10 are the digits 0 to 9.
const PLUS = 11
const EQUALS = 12
const N_TOKENS = 13
const QUESTIONS = 100   // question 10 * a + b asks for a + b
const MAX_NEW = 4
const SHOWN = 8

const question = (index: number): Tokens => [Math.floor(index / 10) + 1, PLUS, index % 10 + 1, EQUALS]

const answer = (value: number): Tokens =>
    [...(value < 10 ? [value] : [Math.floor(value / 10), value % 10]).map((d) => d + 1), END]

const rightAnswer = (index: number): Tokens => answer(Math.floor(index / 10) + index % 10)

// 1 if the whole output is the right answer, otherwise 0.
export function verify(index: number, output: Tokens): number {
    const want = rightAnswer(index)
    return output.length === want.length && output.every((t, k) => t === want[k]) ? 1 : 0
}

// A question with the right answer at a fixed rate, otherwise a random number.
function noisyExample(p: Params, rng: Rng): [Tokens, Tokens] {
    const index = rng.integer(QUESTIONS)
    const easy = Math.floor(index / 10) + index % 10 < 10
    if (rng.uniform() < p.n(easy ? "easy_rate" : "hard_rate")) return [question(index), rightAnswer(index)]
    return [question(index), answer(rng.integer(19))]
}

// Reward minus baseline, optionally divided by the spread of the same set of rewards.
export function advantages(rewards: number[], group: number, baseline: string, scale: boolean): number[] {
    if (baseline === "none") return [...rewards]
    const size = baseline === "group" ? group : rewards.length
    const out: number[] = []
    for (let start = 0; start < rewards.length; start += size) {
        const part = rewards.slice(start, start + size)
        const mean = sum(part) / part.length
        const std = Math.sqrt(sum(part.map((r) => (r - mean) ** 2)) / part.length)
        out.push(...part.map((r) => (scale ? (r - mean) / (std + 1e-6) : r - mean)))
    }
    return out
}

// Exact probability of the right answer for every question, without sampling.
export function successRates(lm: TinyLM): number[] {
    const all = Array.from({length: QUESTIONS}, (_, k) => k)
    const data = new TokenBatch(lm, all.map(question), all.map(rightAnswer))
    return Array.from(data.perString().matmul(data.logProbsFixed(lm)).data, Math.exp)
}

// Mirrors python/rl/frontier/grpo.py.
export function* run(ctx: RunContext): Generator<Frame, void, void> {
    const p = ctx.params
    const rng = ctx.rng
    const group = p.n("group")
    const nQuestions = p.n("questions")
    const beta = p.n("beta")

    const base = new TinyLM(N_TOKENS, N_TOKENS, 4 + MAX_NEW, p.n("embed"), p.n("hidden"), rng)
    fitCorpus(base, () => noisyExample(p, rng), p.n("pretrain_steps"), 64, 0.005)
    const policy = clone(base, rng)
    const opt = new Adam(policy.params, p.n("lr"), 1)

    const order = rng.permutation(QUESTIONS)
    const heldOut = order.slice(0, p.n("held_out"))
    const train = order.slice(p.n("held_out"))
    const isHeldOut = Array.from({length: QUESTIONS}, (_, k) => (heldOut.includes(k) ? 1 : 0))
    for (let it = 0; it <= p.n("iters"); it++) {
        const asked = Array.from({length: nQuestions}, () => train[rng.integer(train.length)])
        const index = asked.flatMap((q) => new Array<number>(group).fill(q))
        const prompts = index.map(question)
        const outs = generate(policy, prompts, MAX_NEW, rng)
        const rewards = index.map((q, i) => verify(q, outs[i]))
        const wins = asked.map((_, g) => sum(rewards.slice(g * group, (g + 1) * group)))
        const data = new TokenBatch(policy, prompts, outs)
        const old = data.logProbsFixed(policy)
        const ref = data.logProbsFixed(base)
        const rate = successRates(policy)
        const meanRate = (questions: number[]) => sum(questions.map((q) => rate[q])) / questions.length
        const shown = Array.from({length: Math.min(SHOWN, nQuestions)}, (_, k) => k * group)
        yield {
            t: it,
            metrics: {
                train: meanRate(train),
                held_out: heldOut.length ? meanRate(heldOut) : 0,
                mixed_groups: wins.filter((w) => w > 0 && w < group).length / nQuestions,
                kl: sum(old.sub(ref).data) / outs.length,
            },
            arrays: {
                rate, held_out: isHeldOut,
                questions: shown.map((k) => index[k]),
                strings: padded(shown.map((k) => outs[k]), MAX_NEW),
                rewards: shown.map((k) => rewards[k]),
            },
        }

        const adv = advantages(rewards, group, p.s("baseline"), p.b("scale_std"))
        const perToken = Tensor.column(data.owner.map((i) => adv[i]))
        // Mean over the tokens of an answer, then over the answers.
        const weigh = data.perString(outs.map((o) => 1 / o.length))
        for (let e = 0; e < p.n("epochs"); e++) {
            const logP = data.logProbs(policy)
            const logRatio = ref.sub(logP)
            // Schulman's estimator of KL(policy || base): nonnegative for every token.
            const kl = logRatio.exp().sub(logRatio).sub(1)
            const gain = clippedObjective(logP, old, perToken, p.n("clip"))
            opt.step(weigh.matmul(gain.sub(kl.mul(beta))).mean().neg())
        }
    }
}
