import {Rng} from "../core/rng"

// python/rl/envs/random_walk.py의 미러. 상태 1..n이 한 줄로 있고 0과 n+1이 terminal state다.
// 왼쪽 끝으로 나가면 -1, 오른쪽 끝으로 나가면 +1을 받는다.
export class RandomWalk {
    readonly start: number

    constructor(readonly n: number) {
        this.start = Math.floor((n + 1) / 2)
    }

    trueValues(): number[] {
        return Array.from({length: this.n + 2}, (_, s) =>
            (s === 0 || s === this.n + 1 ? 0 : 2 * s / (this.n + 1) - 1))
    }

    // 상태 S_0..S_T(마지막이 terminal state)와 보상 R_1..R_T.
    episode(rng: Rng): {states: number[]; rewards: number[]} {
        let s = this.start
        const states = [s]
        const rewards: number[] = []
        while (s > 0 && s <= this.n) {
            s += rng.uniform() < 0.5 ? -1 : 1
            states.push(s)
            rewards.push(s === 0 ? -1 : s === this.n + 1 ? 1 : 0)
        }
        return {states, rewards}
    }
}
