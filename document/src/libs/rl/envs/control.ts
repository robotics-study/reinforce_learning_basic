import {Rng} from "../core/rng"

// 연속 상태 과제. python/rl/envs/control.py의 미러.
// terminated(진짜 종료)와 truncated(시간 제한)를 구분한다. 시간 제한으로 끊긴 상태는 가치를
// 계속 bootstrap해야 한다 (Pardo et al., 2018). 연속 행동은 [-1, 1]로 정규화한다.
export interface Step {
    obs: number[]
    reward: number
    terminated: boolean
    truncated: boolean
    over: boolean
}

export interface ControlEnv {
    readonly obsDim: number
    readonly nActions: number     // 이산 행동 수. 연속이면 0
    readonly actDim: number       // 연속 행동 차원. 이산이면 0
    reset(rng: Rng): number[]
    step(action: ArrayLike<number>): Step
    pose(): number[]
}

const makeStep = (obs: number[], reward: number, terminated: boolean, truncated: boolean): Step =>
    ({obs, reward, terminated, truncated, over: terminated || truncated})

const clamp = (x: number, low: number, high: number) => Math.min(high, Math.max(low, x))

// Barto, Sutton & Anderson (1983): 카트를 좌우로 밀어 막대를 세운다.
export class CartPole implements ControlEnv {
    static readonly X_LIMIT = 2.4
    static readonly THETA_LIMIT = 12 * 2 * Math.PI / 360
    readonly obsDim = 4
    readonly nActions = 2
    readonly actDim = 0
    s = [0, 0, 0, 0]
    t = 0

    constructor(readonly maxSteps = 200) {}

    reset(rng: Rng): number[] {
        this.s = [0, 0, 0, 0].map(() => rng.uniform(-0.05, 0.05))
        this.t = 0
        return [...this.s]
    }

    step(action: ArrayLike<number>): Step {
        const [x, v, th, w] = this.s
        const force = action[0] > 0.5 ? 10 : -10
        const c = Math.cos(th)
        const s = Math.sin(th)
        // 카트 1.0 kg, 막대 0.1 kg(길이의 절반 0.5 m), Euler 적분 0.02 s
        const tmp = (force + 0.05 * w * w * s) / 1.1
        const thAcc = (9.8 * s - c * tmp) / (0.5 * (4 / 3 - 0.1 * c * c / 1.1))
        const xAcc = tmp - 0.05 * thAcc * c / 1.1
        this.s = [x + 0.02 * v, v + 0.02 * xAcc, th + 0.02 * w, w + 0.02 * thAcc]
        this.t++
        const fell = Math.abs(this.s[0]) > CartPole.X_LIMIT || Math.abs(this.s[2]) > CartPole.THETA_LIMIT
        return makeStep([...this.s], 1, fell, !fell && this.t >= this.maxSteps)
    }

    pose(): number[] {
        return [this.s[0], this.s[2]]
    }
}

// 토크가 제한된 진자를 휘둘러 세운다. 각도 0이 똑바로 선 자세다.
export class Pendulum implements ControlEnv {
    static readonly MAX_TORQUE = 2
    readonly obsDim = 3
    readonly nActions = 0
    readonly actDim = 1
    th = 0
    w = 0
    u = 0
    t = 0

    constructor(readonly maxSteps = 200) {}

    private obs(): number[] {
        return [Math.cos(this.th), Math.sin(this.th), this.w / 8]
    }

    reset(rng: Rng): number[] {
        this.th = rng.uniform(-Math.PI, Math.PI)
        this.w = rng.uniform(-1, 1)
        this.u = 0
        this.t = 0
        return this.obs()
    }

    step(action: ArrayLike<number>): Step {
        this.u = Pendulum.MAX_TORQUE * clamp(action[0], -1, 1)
        const turn = this.th / (2 * Math.PI) + 0.5
        const err = (turn - Math.floor(turn)) * 2 * Math.PI - Math.PI
        const cost = err * err + 0.1 * this.w * this.w + 0.001 * this.u * this.u
        // 질량 1 kg, 길이 1 m, g = 10 m/s^2, 0.05 s 간격
        this.w = clamp(this.w + (15 * Math.sin(this.th) + 3 * this.u) * 0.05, -8, 8)
        this.th += this.w * 0.05
        this.t++
        return makeStep(this.obs(), -cost / 10, false, this.t >= this.maxSteps)
    }

    pose(): number[] {
        return [this.th, this.u]
    }
}

// 원판 로봇이 10 m x 10 m 바닥에서 둥근 장애물 사이로 목표까지 간다. 행동은 속도 명령이다.
export class PointNav implements ControlEnv {
    static readonly SIZE = 10
    static readonly RADIUS = 0.3
    static readonly GOAL: [number, number] = [8.5, 8.5]
    static readonly GOAL_RADIUS = 0.6
    static readonly OBSTACLES: Array<[number, number, number]> = [[4.0, 6.5, 1.2], [6.5, 3.5, 1.3], [3.0, 2.8, 0.9]]
    readonly obsDim = 4 + 2 * PointNav.OBSTACLES.length
    readonly nActions = 0
    readonly actDim = 2
    x = 1
    y = 1
    t = 0

    // speed는 최대 명령일 때 한 스텝에 가는 거리(m).
    constructor(readonly maxSteps = 80, readonly speed = 0.4) {}

    private obs(): number[] {
        const out = [this.x / 5 - 1, this.y / 5 - 1, (PointNav.GOAL[0] - this.x) / 5, (PointNav.GOAL[1] - this.y) / 5]
        for (const [ox, oy] of PointNav.OBSTACLES) out.push((ox - this.x) / 5, (oy - this.y) / 5)
        return out
    }

    private collides(x: number, y: number): boolean {
        const r = PointNav.RADIUS
        if (!(r <= x && x <= PointNav.SIZE - r && r <= y && y <= PointNav.SIZE - r)) return true
        return PointNav.OBSTACLES.some(([ox, oy, rad]) =>
            (ox - x) * (ox - x) + (oy - y) * (oy - y) < (rad + r) * (rad + r))
    }

    private goalDistance(): number {
        const dx = PointNav.GOAL[0] - this.x
        const dy = PointNav.GOAL[1] - this.y
        return Math.sqrt(dx * dx + dy * dy)
    }

    reset(rng: Rng): number[] {
        do {
            this.x = rng.uniform(0.5, 5)
            this.y = rng.uniform(0.5, 5)
        } while (this.collides(this.x, this.y))
        this.t = 0
        return this.obs()
    }

    resetTo(x: number, y: number): number[] {
        this.x = x
        this.y = y
        this.t = 0
        return this.obs()
    }

    step(action: ArrayLike<number>): Step {
        const before = this.goalDistance()
        this.x += this.speed * clamp(action[0], -1, 1)
        this.y += this.speed * clamp(action[1], -1, 1)
        this.t++
        const hit = this.collides(this.x, this.y)
        const dist = this.goalDistance()
        const reached = !hit && dist < PointNav.GOAL_RADIUS
        let reward = 0.2 * (before - dist) - 0.01
        if (hit) reward -= 1
        if (reached) reward += 1
        const over = hit || reached
        return makeStep(this.obs(), reward, over, !over && this.t >= this.maxSteps)
    }

    pose(): number[] {
        return [this.x, this.y]
    }
}
