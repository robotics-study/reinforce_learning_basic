import {Params} from "./params"
import {Rng} from "./rng"
import {GridSpec} from "../envs/gridworld"

// 알고리즘과 화면 사이의 유일한 계약. python/rl/core/frame.py와 같다.
export interface Frame {
    t: number                               // 학습 곡선의 가로축 위치
    metrics: Record<string, number>         // 곡선으로 그리는 값
    arrays: Record<string, number[]>        // 장면을 그리는 데이터
}

export interface RunContext {
    params: Params
    rng: Rng
    grid?: GridSpec                         // 독자가 고친 지도. 있으면 이름 있는 지도 대신 쓴다
}

export type Algorithm = (ctx: RunContext) => Generator<Frame, void, void>
