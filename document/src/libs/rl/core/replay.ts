import {Tensor} from "../nn/tensor"
import {Rng} from "./rng"

export interface Batch {
    obs: Tensor
    act: Tensor         // 이산 행동은 한 열로 저장한다
    rew: Tensor
    nextObs: Tensor
    done: Tensor        // 진짜 종료만 1. 시간 제한으로 끊긴 것은 0
    index: number[]
}

// transition을 담는 고정 크기 ring buffer.
export class ReplayBuffer {
    size = 0
    private head = 0
    private obs: Float64Array
    private act: Float64Array
    private rew: Float64Array
    private next: Float64Array
    private done: Float64Array

    constructor(readonly capacity: number, private obsDim: number, private actDim: number) {
        this.obs = new Float64Array(capacity * obsDim)
        this.act = new Float64Array(capacity * actDim)
        this.rew = new Float64Array(capacity)
        this.next = new Float64Array(capacity * obsDim)
        this.done = new Float64Array(capacity)
    }

    // 저장한 자리의 번호를 돌려준다.
    add(obs: ArrayLike<number>, act: ArrayLike<number>, rew: number, nextObs: ArrayLike<number>,
        terminated: boolean): number {
        const i = this.head
        this.obs.set(obs, i * this.obsDim)
        this.act.set(act, i * this.actDim)
        this.rew[i] = rew
        this.next.set(nextObs, i * this.obsDim)
        this.done[i] = terminated ? 1 : 0
        this.head = (i + 1) % this.capacity
        this.size = Math.min(this.size + 1, this.capacity)
        return i
    }

    gather(index: number[]): Batch {
        const pick = (src: Float64Array, dim: number) => {
            const out = new Float64Array(index.length * dim)
            index.forEach((j, i) => out.set(src.subarray(j * dim, (j + 1) * dim), i * dim))
            return new Tensor(index.length, dim, out)
        }
        return {
            obs: pick(this.obs, this.obsDim), act: pick(this.act, this.actDim), rew: pick(this.rew, 1),
            nextObs: pick(this.next, this.obsDim), done: pick(this.done, 1), index,
        }
    }

    // 복원 추출로 균등하게 뽑는다.
    sample(n: number, rng: Rng): Batch {
        return this.gather(Array.from({length: n}, () => rng.integer(this.size)))
    }
}
