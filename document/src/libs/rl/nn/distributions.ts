import {Tensor} from "./tensor"

// 정책 분포의 미분 가능한 log 확률과 entropy. python/rl/nn/distributions.py의 미러.
const LOG_2PI = Math.log(2 * Math.PI)

// 대각 Gaussian. sample마다 한 행을 낸다. logStd는 broadcast된다.
export function gaussianLogProb(action: Tensor, mean: Tensor, logStd: Tensor): Tensor {
    const z = action.sub(mean).div(logStd.exp())
    return z.square().mul(-0.5).sub(logStd).sub(0.5 * LOG_2PI).sum(1)
}

export const gaussianEntropy = (logStd: Tensor): Tensor => logStd.add(0.5 * (LOG_2PI + 1)).sum(1)

export function categoricalEntropy(logits: Tensor): Tensor {
    const logP = logits.logSoftmax()
    return logP.exp().mul(logP).sum(1).neg()
}

// raw가 Gaussian일 때 tanh(raw)의 log 밀도 (Haarnoja et al., 2018, 부록 C). raw로도 기울기가
// 흐른다. log(1 - tanh(u)^2)는 |u|가 커도 안정적인 꼴로 계산한다.
export function squashedLogProb(raw: Tensor, mean: Tensor, logStd: Tensor): Tensor {
    const z = raw.sub(mean).div(logStd.exp())
    const logNormal = z.square().mul(-0.5).sub(logStd).sub(0.5 * LOG_2PI)
    const logDet = raw.neg().sub(raw.mul(-2).softplus()).add(Math.log(2)).mul(2)
    return logNormal.sub(logDet).sum(1)
}
