import {Rng} from "./rng"

// 가장 큰 값의 위치. rng를 주면 동점을 무작위로 고른다. 표가 전부 0일 때 한 방향으로만
// 가는 것을 막는다.
export function argmax(q: ArrayLike<number>, rng?: Rng): number {
    let best = -Infinity
    for (let i = 0; i < q.length; i++) best = Math.max(best, q[i])
    const ties: number[] = []
    for (let i = 0; i < q.length; i++) if (q[i] === best) ties.push(i)
    return rng === undefined || ties.length === 1 ? ties[0] : ties[rng.integer(ties.length)]
}

export function epsilonGreedy(q: ArrayLike<number>, epsilon: number, rng: Rng): number {
    return rng.uniform() < epsilon ? rng.integer(q.length) : argmax(q, rng)
}
