import {Rng} from "../core/rng"
import {CartPole, Step} from "./control"

// python/rl/envs/variable_cartpole.py의 미러. 물리 상수를 episode마다 바꿀 수 있는 cart-pole이다.
export interface Physics {
    length: number      // 막대 길이의 절반 (m)
    force: number       // 모터가 미는 힘 (N)
    delay: number       // 행동을 고른 뒤 힘이 실제로 걸릴 때까지의 스텝 수
}

export const NOMINAL: Physics = {length: 0.5, force: 10, delay: 0}

export class VariableCartPole {
    readonly obsDim = 4
    readonly nActions = 2
    private physics = NOMINAL
    private s = [0, 0, 0, 0]
    private t = 0
    private queue: number[] = []

    constructor(readonly maxSteps = 200) {}

    reset(rng: Rng, physics: Physics): number[] {
        this.physics = physics
        this.s = [0, 0, 0, 0].map(() => rng.uniform(-0.05, 0.05))
        this.t = 0
        this.queue = new Array<number>(physics.delay).fill(0)   // 첫 명령이 도착할 때까지 모터는 쉰다
        return [...this.s]
    }

    step(action: number): Step {
        this.queue.push(action === 1 ? this.physics.force : -this.physics.force)
        const push = this.queue.shift()!
        const [x, v, th, w] = this.s
        const half = this.physics.length
        const c = Math.cos(th)
        const s = Math.sin(th)
        // 카트 1.0 kg, 막대 0.1 kg, Euler 적분 0.02 s
        const tmp = (push + 0.1 * half * w * w * s) / 1.1
        const thAcc = (9.8 * s - c * tmp) / (half * (4 / 3 - 0.1 * c * c / 1.1))
        const xAcc = tmp - 0.1 * half * thAcc * c / 1.1
        this.s = [x + 0.02 * v, v + 0.02 * xAcc, th + 0.02 * w, w + 0.02 * thAcc]
        this.t++
        const terminated = Math.abs(this.s[0]) > CartPole.X_LIMIT || Math.abs(this.s[2]) > CartPole.THETA_LIMIT
        const truncated = !terminated && this.t >= this.maxSteps
        return {obs: [...this.s], reward: 1, terminated, truncated, over: terminated || truncated}
    }
}
