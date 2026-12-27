import {Tensor} from "./tensor"

// Adam (Kingma & Ba, 2015). maxNorm이 0보다 크면 전체 기울기의 norm을 그 값으로 제한한다.
export class Adam {
    private m: Float64Array[]
    private v: Float64Array[]
    private t = 0

    constructor(private params: Tensor[], public lr: number, private maxNorm = 0, private eps = 1e-8) {
        this.m = params.map((p) => new Float64Array(p.data.length))
        this.v = params.map((p) => new Float64Array(p.data.length))
    }

    // backward pass하고 한 스텝 움직인다. 제한하기 전의 기울기 norm을 돌려준다.
    step(loss: Tensor): number {
        for (const p of this.params) p.grad = null
        loss.backward()
        let total = 0
        for (const p of this.params) {
            let part = 0
            if (p.grad) for (let i = 0; i < p.grad.length; i++) part += p.grad[i] * p.grad[i]
            total += part
        }
        const norm = Math.sqrt(total)
        const scale = this.maxNorm > 0 && this.maxNorm < norm ? this.maxNorm / norm : 1
        this.t++
        const c1 = 1 - 0.9 ** this.t
        const c2 = 1 - 0.999 ** this.t
        this.params.forEach((p, k) => {
            const m = this.m[k]
            const v = this.v[k]
            // 새 배열을 만든다. 이 값을 참조하는 이전 그래프가 바뀌면 안 된다.
            const next = p.data.slice()
            for (let i = 0; i < next.length; i++) {
                const g = p.grad ? p.grad[i] * scale : 0
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                next[i] -= this.lr * (m[i] / c1) / (Math.sqrt(v[i] / c2) + this.eps)
            }
            p.data = next
        })
        return norm
    }
}
