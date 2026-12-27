import type {MjData, MjModel} from "@mujoco/mujoco"
import xml from "../../../../../configs/envs/go2.xml?raw"
import {Rng} from "../core/rng"
import {physics} from "./physics"

// 평지 위의 Unitree Go2. python/rl/envs/go2.py의 미러.
// 행동은 관절 12개의 위치 제어 목표를 기준 동작에서 얼마나 옮길지 정한다. 기준 동작은 서 있는
// 자세이거나, 대각선 다리를 함께 드는 trot reference motion이다.
const STAND = [0, 0.9, -1.8]                    // 다리마다 hip, thigh, calf
const LEG_PHASE = [0, Math.PI, Math.PI, 0]      // FL, FR, RL, RR
const SUBSTEPS = 5                              // 제어 한 번에 4 ms 시뮬레이션 다섯 번
const STEP_HZ = 2
const ACTION_SCALE = 0.4
const LIFT = 0.2                                // reference motion이 thigh를 돌리는 각도(rad). calf는 두 배로 굽힌다
// thigh가 든 발은 앞으로, 디딘 발은 뒤로 보내는 각도(rad). 발을 들기만 하면 로봇이 뒤로 밀린다. 이만큼 저으면
// reference motion만으로 제자리걸음이 된다.
const SWEEP = 0.15
export const N_JOINTS = 12
const FEET = ["FL_foot", "FR_foot", "RL_foot", "RR_foot"]
// 왼쪽 다리의 관절, 짝이 되는 오른쪽 관절, 좌우를 바꿀 때의 부호.
export const LEFT = [0, 1, 2, 6, 7, 8]
export const RIGHT = [3, 4, 5, 9, 10, 11]
export const SIDE = [-1, 1, 1, -1, 1, 1]

export class Go2 {
    readonly obsDim: number
    readonly model: MjModel
    readonly data: MjData
    private phase = 0
    private last = new Float64Array(N_JOINTS)
    private readonly feet: number[]

    constructor(readonly command: number, readonly gait: boolean, readonly rewardKind: string,
                readonly joints: boolean) {
        const mj = physics()
        this.model = mj.MjModel.from_xml_string(xml)
        this.data = new mj.MjData(this.model)
        this.feet = FEET.map((name) => mj.mj_name2id(this.model, mj.mjtObj.mjOBJ_SITE.value, name))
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

    // 왼쪽과 오른쪽을 바꿨을 때 로봇이 볼 관측.
    mirror(obs: number[]): number[] {
        const out = obs.slice()
        // roll, roll 속도, yaw 속도, 옆 방향 속도, 방향, 옆으로 밀린 거리는 부호가 바뀐다.
        for (const j of [1, 3, 5, 7, 8, 9]) out[j] *= -1
        for (let start = 10; start < this.obsDim - 3; start += N_JOINTS) {
            LEFT.forEach((left, k) => {
                out[start + left] = SIDE[k] * obs[start + RIGHT[k]]
                out[start + RIGHT[k]] = SIDE[k] * obs[start + left]
            })
        }
        out[this.obsDim - 3] *= -1        // 반 주기 뒤의 phase
        out[this.obsDim - 2] *= -1
        return out
    }

    // 발마다 바닥에서의 위치와 높이.
    private footing(): number[][] {
        const at = this.data.site_xpos
        return this.feet.map((id) => [at[3 * id], at[3 * id + 1], at[3 * id + 2]])
    }

    step(action: ArrayLike<number>): {obs: number[]; reward: number; fell: boolean} {
        const mj = physics()
        const {qpos: q, qvel: v, ctrl} = this.data
        let effort = 0
        let rate = 0
        const before = this.footing()
        for (let i = 0; i < N_JOINTS; i++) {
            const a = Math.min(1, Math.max(-1, action[i]))
            effort += a * a
            rate += (a - this.last[i]) ** 2
            this.last[i] = a
            let target = STAND[i % 3]
            if (this.gait) {
                const angle = this.phase + LEG_PHASE[Math.floor(i / 3)]
                const lift = Math.max(0, Math.sin(angle))
                // calf를 thigh의 두 배로 굽히면 발이 똑바로 위로 들린다.
                target += [0, LIFT * lift + SWEEP * Math.cos(angle), -2 * LIFT * lift][i % 3]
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
        reward -= 0.01 * effort + 0.05 * rate + gx * gx + gy * gy
        let slip = 0
        this.footing().forEach(([fx, fy, fz], k) => {
            const near = Math.min(1, Math.max(0, (0.05 - fz) / 0.03))     // 바닥에서 1, 5 cm 위에서 0
            slip += near * Math.sqrt((fx - before[k][0]) ** 2 + (fy - before[k][1]) ** 2) / 0.02
        })
        reward -= 0.3 * slip
        return {obs: this.observe(), reward, fell: q[2] < 0.16 || up < 0.5}
    }
}
