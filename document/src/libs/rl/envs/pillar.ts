import {Step} from "./control"

// 가운데에 둥근 기둥이 선 10 m x 6 m 통로. python/rl/envs/pillar.py의 미러.
// 출발점, 기둥, 목표가 y = 3 위에 있어서 어느 쪽으로 돌아가도 똑같이 좋다.
export class Pillar {
    static readonly LENGTH = 10
    static readonly WIDTH = 6
    static readonly RADIUS = 0.3
    static readonly START: [number, number] = [2.2, 3]
    static readonly GOAL: [number, number] = [9, 3]
    static readonly GOAL_RADIUS = 0.6
    static readonly OBSTACLE: [number, number, number] = [5, 3, 1.2]
    static readonly SPEED = 0.4      // 최대 명령일 때 한 스텝에 가는 거리(m)
    readonly obsDim = 2
    readonly nActions = 0
    readonly actDim = 2
    x = Pillar.START[0]
    y = Pillar.START[1]
    t = 0

    constructor(readonly maxSteps = 60) {}

    private obs(): number[] {
        return [this.x / 5 - 1, this.y / 3 - 1]
    }

    resetTo(x: number, y: number): number[] {
        this.x = x
        this.y = y
        this.t = 0
        return this.obs()
    }

    step(action: ArrayLike<number>): Step {
        this.x += Pillar.SPEED * Math.min(1, Math.max(-1, action[0]))
        this.y += Pillar.SPEED * Math.min(1, Math.max(-1, action[1]))
        this.t++
        const [ox, oy, rad] = Pillar.OBSTACLE
        const r = Pillar.RADIUS
        const inside = r <= this.x && this.x <= Pillar.LENGTH - r && r <= this.y && this.y <= Pillar.WIDTH - r
        const [dx, dy] = [ox - this.x, oy - this.y]
        const hit = !inside || dx * dx + dy * dy < (rad + r) * (rad + r)
        const [gx, gy] = [Pillar.GOAL[0] - this.x, Pillar.GOAL[1] - this.y]
        const reached = !hit && Math.sqrt(gx * gx + gy * gy) < Pillar.GOAL_RADIUS
        const terminated = hit || reached
        const truncated = !terminated && this.t >= this.maxSteps
        return {obs: this.obs(), reward: reached ? 1 : 0, terminated, truncated, over: terminated || truncated}
    }

    pose(): number[] {
        return [this.x, this.y]
    }
}
