import grids from "../../../../../configs/envs/gridworlds.json"
import {Rng} from "../core/rng"

// python/rl/envs/gridworld.py의 미러. S 출발, G 목표, X 함정, # 벽, . 빈 칸.
export interface GridSpec {
    rows: string[]
    step_reward: number
    goal_reward: number
    pit_reward: number
    pit_terminal: boolean
    slip: number
}

export interface Outcome {
    prob: number
    state: number
    reward: number
    terminated: boolean
}

export type GridName = keyof typeof grids

export const loadGrid = (name: string): GridSpec => {
    if (!(name in grids)) throw new Error(`unknown grid: ${name}`)
    return grids[name as GridName]
}

// 위, 오른쪽, 아래, 왼쪽
export const MOVES: Array<[number, number]> = [[-1, 0], [0, 1], [1, 0], [0, -1]]

export class GridWorld {
    readonly nActions = 4
    readonly height: number
    readonly width: number
    readonly nStates: number
    readonly cells: string
    readonly start: number
    state: number

    constructor(readonly spec: GridSpec) {
        this.height = spec.rows.length
        this.width = spec.rows[0].length
        this.nStates = this.height * this.width
        this.cells = spec.rows.join("")
        this.start = this.cells.indexOf("S")
        this.state = this.start
    }

    isWall(s: number): boolean {
        return this.cells[s] === "#"
    }

    isTerminal(s: number): boolean {
        return this.cells[s] === "G" || (this.cells[s] === "X" && this.spec.pit_terminal)
    }

    private move(s: number, a: number): number {
        const r = Math.floor(s / this.width) + MOVES[a][0]
        const c = s % this.width + MOVES[a][1]
        if (r < 0 || r >= this.height || c < 0 || c >= this.width) return s
        const next = r * this.width + c
        return this.isWall(next) ? s : next
    }

    private land(s: number, a: number, prob: number): Outcome {
        const next = this.move(s, a)
        const kind = this.cells[next]
        if (kind === "G") return {prob, state: next, reward: this.spec.goal_reward, terminated: true}
        if (kind === "X") {
            return this.spec.pit_terminal
                ? {prob, state: next, reward: this.spec.pit_reward, terminated: true}
                : {prob, state: this.start, reward: this.spec.pit_reward, terminated: false}
        }
        return {prob, state: next, reward: this.spec.step_reward, terminated: false}
    }

    // 모델 p(s', r | s, a). Planning 방법만 이 함수를 쓴다.
    outcomes(s: number, a: number): Outcome[] {
        const {slip} = this.spec
        if (slip === 0) return [this.land(s, a, 1)]
        return [
            this.land(s, a, 1 - slip),
            this.land(s, (a + 1) % 4, slip / 2),
            this.land(s, (a + 3) % 4, slip / 2),
        ]
    }

    reset(): number {
        this.state = this.start
        return this.state
    }

    step(a: number, rng: Rng): Outcome {
        const outs = this.outcomes(this.state, a)
        const out = outs.length === 1 ? outs[0] : outs[rng.categorical(outs.map((o) => o.prob))]
        this.state = out.state
        return out
    }
}
