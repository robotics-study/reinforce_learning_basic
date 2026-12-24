import {Tensor} from "./tensor"

// Pieces of the PPO loss that several sections use.

// PPO's per-sample objective min(ratio * A, clip(ratio) * A), to be maximized.
export function clippedObjective(logP: Tensor, old: Tensor, adv: Tensor, clip: number): Tensor {
    const ratio = logP.sub(old).exp()
    return ratio.mul(adv).minimum(ratio.clip(1 - clip, 1 + clip).mul(adv))
}

export function standardized(x: number[]): number[] {
    const mean = x.reduce((a, v) => a + v, 0) / x.length
    const std = Math.sqrt(x.reduce((a, v) => a + (v - mean) ** 2, 0) / x.length)
    return x.map((v) => (v - mean) / (std + 1e-8))
}
