import {Rng} from "../../core/rng"
import {copyParams, MLP, uniformParam} from "../../nn/layers"
import {Adam} from "../../nn/optim"
import {noGrad, Tensor} from "../../nn/tensor"

// Mirrors python/rl/frontier/common.py: a toy language model and the clipped policy loss.
export type Tokens = number[]
export const END = 0

// Next-token network over the last `window` tokens (the design of Bengio et al., 2003).
// With nOut = 1 the same network serves as a critic over partial strings.
export class TinyLM {
    readonly table: Tensor
    readonly net: MLP

    constructor(readonly nTokens: number, readonly nOut: number, readonly window: number,
                readonly embed: number, readonly hidden: number, rng: Rng) {
        // The extra row embeds the padding that stands before the first token.
        this.table = uniformParam(nTokens + 1, embed, 0.5, rng)
        this.net = new MLP([window * embed, hidden, nOut], rng, "tanh", 0.1)
    }

    get params(): Tensor[] {
        return [this.table, ...this.net.params]
    }

    context(tokens: Tokens): Tokens {
        const tail = tokens.slice(-this.window)
        return [...new Array<number>(this.window - tail.length).fill(this.nTokens), ...tail]
    }

    forward(contexts: Tokens[]): Tensor {
        return this.net.forward(this.table.selectRows(contexts.flat())
            .reshape(contexts.length, this.window * this.embed))
    }

    predict(contexts: Tokens[]): Tensor {
        return noGrad(() => this.forward(contexts))
    }
}

// One sampled continuation per prompt. Each ends with END or at maxNew tokens.
export function generate(lm: TinyLM, prompts: Tokens[], maxNew: number, rng: Rng): Tokens[] {
    const outs: Tokens[] = prompts.map(() => [])
    let active = prompts.map((_, i) => i)
    for (let k = 0; k < maxNew && active.length; k++) {
        const probs = lm.predict(active.map((i) => lm.context([...prompts[i], ...outs[i]]))).softmax()
        active.forEach((i, row) => outs[i].push(rng.categorical(probs.row(row))))
        active = active.filter((i) => outs[i][outs[i].length - 1] !== END)
    }
    return outs
}

// Every generated token of a batch as one row: its context, itself, and its string.
export class TokenBatch {
    readonly contexts: Tokens[] = []
    readonly targets: number[] = []
    readonly owner: number[] = []
    readonly last: boolean[] = []
    readonly nStrings: number

    constructor(lm: TinyLM, prompts: Tokens[], outs: Tokens[]) {
        outs.forEach((out, i) => out.forEach((tok, k) => {
            this.contexts.push(lm.context([...prompts[i], ...out.slice(0, k)]))
            this.targets.push(tok)
            this.owner.push(i)
            this.last.push(k === out.length - 1)
        }))
        this.nStrings = outs.length
    }

    // Differentiable log-probability of each token, one per row.
    logProbs(lm: TinyLM): Tensor {
        return lm.forward(this.contexts).logSoftmax().gather(this.targets)
    }

    // The same numbers without a graph.
    logProbsFixed(lm: TinyLM): Tensor {
        return noGrad(() => this.logProbs(lm))
    }

    // Matrix that adds token rows up into strings, each string scaled by its weight.
    perString(weights?: number[]): Tensor {
        const m = new Tensor(this.nStrings, this.owner.length)
        this.owner.forEach((i, row) => {
            m.data[i * m.cols + row] = weights ? weights[i] : 1
        })
        return m
    }
}

// Supervised training on (prompt, continuation) pairs: maximum likelihood.
export function fitCorpus(lm: TinyLM, draw: () => [Tokens, Tokens], steps: number, batch: number, lr: number) {
    const opt = new Adam(lm.params, lr)
    for (let k = 0; k < steps; k++) {
        const pairs = Array.from({length: batch}, draw)
        const data = new TokenBatch(lm, pairs.map((p) => p[0]), pairs.map((p) => p[1]))
        opt.step(data.logProbs(lm).mean().neg())
    }
}

// A second network with the same weights.
export function clone(lm: TinyLM, rng: Rng): TinyLM {
    const out = new TinyLM(lm.nTokens, lm.nOut, lm.window, lm.embed, lm.hidden, rng)
    copyParams(out.params, lm.params)
    return out
}

// PPO's per-sample objective min(ratio * A, clip(ratio) * A), to be maximized.
export function clippedObjective(logP: Tensor, old: Tensor, adv: Tensor, clip: number): Tensor {
    const ratio = logP.sub(old).exp()
    return ratio.mul(adv).minimum(ratio.clip(1 - clip, 1 + clip).mul(adv))
}

export const sum = (x: ArrayLike<number>): number => {
    let total = 0
    for (let i = 0; i < x.length; i++) total += x[i]
    return total
}

export function standardized(x: number[]): number[] {
    const mean = sum(x) / x.length
    const std = Math.sqrt(sum(x.map((v) => (v - mean) ** 2)) / x.length)
    return x.map((v) => (v - mean) / (std + 1e-8))
}

// --- the toy language of the preference pages (rlhf, dpo) -------------------------------
export const WORDS = ["<end>", "the", "robot", "arm", "moves", "stops", "now", "fast", "slowly", "safely", "please"]
const [THE, FAST, SAFELY, PLEASE] = [1, 7, 9, 10]
const NOUNS = [2, 3]
const VERBS = [4, 5]
const ADVERBS = [6, 7, 8, 9]

// [please] the noun verb [adverb] [adverb] <end>, with two different adverbs.
export function corpusSentence(rng: Rng): Tokens {
    const s = rng.uniform() < 0.3 ? [PLEASE] : []
    s.push(THE, NOUNS[rng.integer(2)], VERBS[rng.integer(2)])
    const order = rng.permutation(ADVERBS.length)
    s.push(...order.slice(0, rng.integer(3)).map((k) => ADVERBS[k]))
    return [...s, END]
}

export function isGrammatical(s: Tokens): boolean {
    const body = s[0] === PLEASE ? s.slice(1) : s
    return body.length >= 4 && body[body.length - 1] === END && body[0] === THE
        && NOUNS.includes(body[1]) && VERBS.includes(body[2])
        && body.slice(3, -1).every((t) => ADVERBS.includes(t))
}

// What the simulated annotator really wants. The learner never reads this function.
export function trueScore(s: Tokens): number {
    const words = s.filter((t) => t !== END)
    const score = (words.includes(SAFELY) ? 1.5 : 0) + (s[0] === PLEASE ? 1 : 0) - (words.includes(FAST) ? 1.5 : 0)
    return score - (words.length - new Set(words).size) - (isGrammatical(s) ? 0 : 2)
}

// [preferred, rejected], drawn from the Bradley-Terry model on the true scores.
export function annotate(a: Tokens, b: Tokens, rng: Rng): [Tokens, Tokens] {
    const p = 1 / (1 + Math.exp(trueScore(b) - trueScore(a)))
    return rng.uniform() < p ? [a, b] : [b, a]
}

// Two samples of the reference model per comparison, labelled by the annotator.
export function preferencePairs(lm: TinyLM, n: number, maxNew: number, rng: Rng): Array<[Tokens, Tokens]> {
    const outs = generate(lm, Array.from({length: 2 * n}, () => []), maxNew, rng)
    return Array.from({length: n}, (_, k) => annotate(outs[2 * k], outs[2 * k + 1], rng))
}

// Strings as one flat array for the scene, -1 after the last token.
export const padded = (outs: Tokens[], width: number): number[] =>
    outs.flatMap((s) => [...s, ...new Array<number>(width - s.length).fill(-1)])
