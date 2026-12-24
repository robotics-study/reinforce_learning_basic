import {Rng} from "../core/rng"
import {ControlEnv, Step} from "./control"

// 떨어지는 공을 받는 과제. python/rl/envs/catch.py의 미러. 관측은 작은 흑백 화면이다.
// 공은 한 스텝에 한 줄씩 내려오며 옆으로 흐르고 벽에서 튄다. 화면 한 장으로는 흐르는 방향을
// 알 수 없으므로 앞 화면을 기억해야 한다.
export class Catch implements ControlEnv {
    static readonly ROWS = 6
    static readonly COLS = 5
    readonly obsDim = Catch.ROWS * Catch.COLS
    readonly nActions = 3         // 왼쪽, 그대로, 오른쪽
    readonly actDim = 0
    readonly maxSteps: number
    row = 0
    col = 0
    drift = 0
    paddle = 0
    t = 0
    private rng: Rng | null = null

    constructor(balls = 5) {
        this.maxSteps = balls * Catch.ROWS - 1      // 마지막 공은 마지막 스텝에 떨어진다
    }

    private drop(rng: Rng) {
        this.row = 0
        this.col = rng.integer(Catch.COLS)
        this.drift = rng.integer(3) - 1
    }

    // 행 순서로 편 화면. 공과 맨 아랫줄의 판이 1이다.
    pose(): number[] {
        const image = new Array<number>(this.obsDim).fill(0)
        image[this.row * Catch.COLS + this.col] = 1
        image[(Catch.ROWS - 1) * Catch.COLS + this.paddle] = 1
        return image
    }

    reset(rng: Rng): number[] {
        this.rng = rng                              // 다음 공들도 무작위다
        this.paddle = Math.floor(Catch.COLS / 2)
        this.t = 0
        this.drop(rng)
        return this.pose()
    }

    step(action: ArrayLike<number>): Step {
        if (!this.rng) throw new Error("reset() must come before step()")
        this.t++
        this.paddle = Math.min(Catch.COLS - 1, Math.max(0, this.paddle + action[0] - 1))
        let reward = 0
        if (this.row === Catch.ROWS - 1) {
            this.drop(this.rng)
        } else {
            this.row++
            const next = this.col + this.drift
            if (next < 0 || next >= Catch.COLS) this.drift = -this.drift
            this.col += this.drift
            if (this.row === Catch.ROWS - 1) reward = this.col === this.paddle ? 1 : -1
        }
        const truncated = this.t >= this.maxSteps
        return {obs: this.pose(), reward, terminated: false, truncated, over: truncated}
    }
}
