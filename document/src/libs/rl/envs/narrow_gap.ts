import {Rng} from "../core/rng"
import {Step} from "./control"

// 점 로봇이 두 구덩이 사이의 좁은 틈을 지나거나 멀리 돌아간다. python/rl/envs/narrow_gap.py의 미러.
// 움직일 때마다 Gaussian noise가 섞여서, 정책을 고정해도 return은 확률변수다.
export class NarrowGap {
    static readonly WIDTH = 10
    static readonly HEIGHT = 8
    static readonly START: [number, number] = [1, 4]
    static readonly GOAL: [number, number] = [9, 4]
    static readonly GOAL_RADIUS = 0.8
    static readonly PITS: Array<[number, number, number, number]> = [[3.5, 2, 6.5, 3], [3.5, 5, 6.5, 6]]
    static readonly STRIDE = 1
    static readonly MOVES: Array<[number, number]> = [[0, 1], [1, 0], [0, -1], [-1, 0]]     // 위, 오른쪽, 아래, 왼쪽
    readonly obsDim = 2
    readonly nActions = 4
    x = NarrowGap.START[0]
    y = NarrowGap.START[1]
    t = 0

    // noise는 스텝마다 축별로 더해지는 외란의 표준편차(m).
    constructor(readonly noise: number, readonly pitCost: number, readonly maxSteps = 50) {}

    static observe(x: number, y: number): number[] {
        return [x - 5, y - 4]
    }

    inPit(x: number, y: number): boolean {
        return NarrowGap.PITS.some(([x0, y0, x1, y1]) => x0 <= x && x <= x1 && y0 <= y && y <= y1)
    }

    // 구덩이 밖 아무 곳에서나 시작한다. 그래야 모든 영역을 방문한다.
    reset(rng: Rng): number[] {
        do {
            this.x = rng.uniform(0, NarrowGap.WIDTH)
            this.y = rng.uniform(0, NarrowGap.HEIGHT)
        } while (this.inPit(this.x, this.y))
        this.t = 0
        return NarrowGap.observe(this.x, this.y)
    }

    resetTo(x: number, y: number): number[] {
        this.x = x
        this.y = y
        this.t = 0
        return NarrowGap.observe(x, y)
    }

    step(action: ArrayLike<number>, rng: Rng): Step {
        const [dx, dy] = NarrowGap.MOVES[action[0]]
        const x = this.x + NarrowGap.STRIDE * dx + rng.gaussian(0, this.noise)
        const y = this.y + NarrowGap.STRIDE * dy + rng.gaussian(0, this.noise)
        this.x = Math.min(NarrowGap.WIDTH, Math.max(0, x))
        this.y = Math.min(NarrowGap.HEIGHT, Math.max(0, y))
        this.t++
        const fell = this.inPit(this.x, this.y)
        const gx = NarrowGap.GOAL[0] - this.x
        const gy = NarrowGap.GOAL[1] - this.y
        const terminated = fell || gx * gx + gy * gy < NarrowGap.GOAL_RADIUS * NarrowGap.GOAL_RADIUS
        const truncated = !terminated && this.t >= this.maxSteps
        return {
            obs: NarrowGap.observe(this.x, this.y), reward: -1 - (fell ? this.pitCost : 0),
            terminated, truncated, over: terminated || truncated,
        }
    }

    pose(): number[] {
        return [this.x, this.y]
    }
}
