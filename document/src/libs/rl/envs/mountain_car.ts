import {Rng} from "../core/rng"
import {ControlEnv, Step} from "./control"

// Moore (1990)의 mountain car. 상수는 Sutton & Barto 예제 10.1과 같다. python/rl/envs/mountain_car.py의 미러.
// 엔진이 중력보다 약해서 반대쪽 비탈을 먼저 올라가야 한다.
export class MountainCar implements ControlEnv {
    static readonly X_MIN = -1.2
    static readonly X_GOAL = 0.5
    static readonly V_MAX = 0.07
    readonly obsDim = 2
    readonly nActions = 3
    readonly actDim = 0
    x = -0.5
    v = 0
    t = 0

    constructor(readonly maxSteps = 200) {}

    reset(rng: Rng): number[] {
        this.x = rng.uniform(-0.6, -0.4)
        this.v = 0
        this.t = 0
        return [this.x, this.v]
    }

    step(action: ArrayLike<number>): Step {
        const v = this.v + 0.001 * (action[0] - 1) - 0.0025 * Math.cos(3 * this.x)
        this.v = Math.min(MountainCar.V_MAX, Math.max(-MountainCar.V_MAX, v))
        this.x += this.v
        if (this.x < MountainCar.X_MIN) {   // 왼쪽 벽에 부딪히면 멈춘다
            this.x = MountainCar.X_MIN
            this.v = 0
        }
        this.t++
        const terminated = this.x >= MountainCar.X_GOAL
        const truncated = !terminated && this.t >= this.maxSteps
        return {obs: [this.x, this.v], reward: -1, terminated, truncated, over: terminated || truncated}
    }

    pose(): number[] {
        return [this.x, this.v]
    }
}
