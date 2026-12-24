import type {MjData, MjModel} from "@mujoco/mujoco"
import xml from "../../../../../configs/envs/go2.xml?raw"
import {Rng} from "../core/rng"
import {physics} from "./physics"

// 평지 위의 Unitree Go2. python/rl/envs/go2.py의 미러.
// 행동은 관절 12개의 위치 제어 목표를 기준 동작에서 얼마나 옮길지 정한다. 기준 동작은 서 있는
// 자세이거나, 대각선 다리를 함께 드는 trot 리듬이다.
const STAND = [0, 0.9, -1.8]                    // 다리마다 hip, thigh, calf
const LEG_PHASE = [0, Math.PI, Math.PI, 0]      // FL, FR, RL, RR
const SUBSTEPS = 5                              // 제어 한 번에 4 ms 시뮬레이션 다섯 번
const STEP_HZ = 2
const ACTION_SCALE = 0.4
export const N_JOINTS = 12

export class Go2 {
    readonly obsDim: number
    readonly model: MjModel
    readonly data: MjData
    private phase = 0
    private last = new Float64Array(N_JOINTS)

    constructor(readonly command: number, readonly gait: boolean, readonly rewardKind: string,
                readonly joints: boolean) {
        const mj = physics()
        this.model = mj.MjModel.from_xml_string(xml)
        this.data = new mj.MjData(this.model)
        this.obsDim = 13 + (joints ? 2 * N_JOINTS : 0)
    }

    // WebAssembly 메모리는 garbage collection 대상이 아니다.
    free() {
        this.data.delete()
        this.model.delete()
    }

    reset(rng: Rng): number[] {
        const mj = physics()
        mj.mj_resetData(this.model, this.data)
        const {qpos, ctrl} = this.data
        qpos[2] = 0.28
        qpos[3] = 1
        for (let i = 0; i < N_JOINTS; i++) {
            qpos[7 + i] = STAND[i % 3] + rng.uniform(-0.025, 0.025)
            ctrl[i] = STAND[i % 3]
        }
        mj.mj_forward(this.model, this.data)
        this.phase = 0
        this.last.fill(0)
        return this.observe()
    }

    // world를 뺀 모든 body의 위치와 자세(w, x, y, z).
    pose(): number[] {
        const {xpos, xquat} = this.data
        const out: number[] = []
        for (let b = 1; b < this.model.nbody; b++) {
            out.push(xpos[3 * b], xpos[3 * b + 1], xpos[3 * b + 2],
                xquat[4 * b], xquat[4 * b + 1], xquat[4 * b + 2], xquat[4 * b + 3])
        }
        return out
    }

    // 몸에서 본 세계의 위쪽 방향과 yaw.
    private attitude(): [number, number, number, number] {
        const q = this.data.qpos
        const [w, x, y, z] = [q[3], q[4], q[5], q[6]]
        const yaw = Math.atan2(2 * (x * y + w * z), 1 - 2 * (y * y + z * z))
        return [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y), yaw]
    }

    observe(): number[] {
        const {qpos: q, qvel: v} = this.data
        const [w, x, y, z] = [q[3], q[4], q[5], q[6]]
        const [gx, gy, , yaw] = this.attitude()
        // 몸 좌표계의 속도. 실제 로봇은 이 값과 옆으로 밀린 거리 q[1]을 추정해야 한다.
        const vx = (1 - 2 * (y * y + z * z)) * v[0] + 2 * (x * y + w * z) * v[1] + gx * v[2]
        const vy = 2 * (x * y - w * z) * v[0] + (1 - 2 * (x * x + z * z)) * v[1] + gy * v[2]
        const obs = [gx, gy, q[2] - 0.27, v[3], v[4], v[5], vx, vy, yaw, q[1]]
        if (this.joints) {
            for (let i = 0; i < N_JOINTS; i++) obs.push(q[7 + i] - STAND[i % 3])
            for (let i = 0; i < N_JOINTS; i++) obs.push(v[6 + i])
        }
        obs.push(Math.sin(this.phase), Math.cos(this.phase), 1)
        return obs
    }

    step(action: ArrayLike<number>): {obs: number[]; reward: number; fell: boolean} {
        const mj = physics()
        const {qpos: q, qvel: v, ctrl} = this.data
        let effort = 0
        let rate = 0
        for (let i = 0; i < N_JOINTS; i++) {
            const a = Math.min(1, Math.max(-1, action[i]))
            effort += a * a
            rate += (a - this.last[i]) ** 2
            this.last[i] = a
            let target = STAND[i % 3]
            if (this.gait) {
                const lift = Math.max(0, Math.sin(this.phase + LEG_PHASE[Math.floor(i / 3)]))
                target += [0, 0.12, -0.3][i % 3] * lift
            }
            ctrl[i] = target + ACTION_SCALE * a
        }
        for (let k = 0; k < SUBSTEPS; k++) mj.mj_step(this.model, this.data)
        this.phase += 2 * Math.PI * STEP_HZ * 0.02
        const [gx, gy, up, yaw] = this.attitude()
        const [vx, vy, drift] = [v[0], v[1], q[1]]
        let reward: number
        if (this.rewardKind === "linear") {
            reward = 1.5 - 1.5 * Math.abs(vx - this.command) / Math.max(this.command, 0.1)
            reward += 0.2 - 0.5 * Math.abs(vy) - yaw * yaw - drift * drift
        } else {
            reward = Math.exp(-((vx - this.command) ** 2 + vy * vy) / 0.1)
            reward += 0.5 * Math.exp(-yaw * yaw / 0.1) + 0.3 * Math.exp(-drift * drift / 0.05)
        }
        reward -= 0.01 * effort + 0.02 * rate + gx * gx + gy * gy
        return {obs: this.observe(), reward, fell: q[2] < 0.16 || up < 0.5}
    }
}
