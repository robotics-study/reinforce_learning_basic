import {Rng} from "../core/rng"
import {noGrad, Tensor} from "./tensor"

// [-bound, bound)에서 행 순서로 뽑은 학습 가능한 행렬.
export function uniformParam(rows: number, cols: number, bound: number, rng: Rng): Tensor {
    const data = new Float64Array(rows * cols)
    for (let i = 0; i < data.length; i++) data[i] = rng.uniform(-bound, bound)
    return new Tensor(rows, cols, data, true)
}

export type Activation = "relu" | "tanh"

// 출력층이 선형인 fully connected network. 초기화는 Glorot & Bengio (2010)의 균일 분포이고,
// outScale은 마지막 층을 줄여 정책이 균등 분포 가까이에서 출발하게 한다.
export class MLP {
    readonly weights: Tensor[] = []
    readonly biases: Tensor[] = []

    constructor(sizes: number[], rng: Rng, private activation: Activation = "relu", outScale = 1) {
        for (let k = 0; k + 1 < sizes.length; k++) {
            let bound = Math.sqrt(6 / (sizes[k] + sizes[k + 1]))
            if (k === sizes.length - 2) bound *= outScale
            this.weights.push(uniformParam(sizes[k], sizes[k + 1], bound, rng))
            this.biases.push(new Tensor(1, sizes[k + 1], undefined, true))
        }
    }

    get params(): Tensor[] {
        return this.weights.flatMap((w, k) => [w, this.biases[k]])
    }

    forward(x: Tensor): Tensor {
        let h = x
        this.weights.forEach((w, k) => {
            h = h.matmul(w).add(this.biases[k])
            if (k < this.weights.length - 1) h = this.activation === "tanh" ? h.tanh() : h.relu()
        })
        return h
    }

    // 그래프 없이 계산한다. 관측 하나면 1행짜리 결과가 나온다.
    predict(x: Tensor | ArrayLike<number>): Tensor {
        const input = x instanceof Tensor ? x : new Tensor(1, x.length, x)
        return noGrad(() => this.forward(input))
    }
}

export function copyParams(target: Tensor[], source: Tensor[]) {
    target.forEach((t, k) => {
        t.data = source[k].data.slice()
    })
}

// Polyak 평균: target <- (1 - tau) * target + tau * source.
export function softUpdate(target: Tensor[], source: Tensor[], tau: number) {
    target.forEach((t, k) => {
        const s = source[k].data
        for (let i = 0; i < s.length; i++) t.data[i] = (1 - tau) * t.data[i] + tau * s[i]
    })
}
