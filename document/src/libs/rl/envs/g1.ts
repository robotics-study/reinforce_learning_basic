import type {MjData, MjModel} from "@mujoco/mujoco"
import xml from "../../../../../configs/envs/g1.xml?raw"
import {physics} from "./physics"

// 평지 위의 Unitree G1. python/rl/envs/g1.py의 미러.
// 정책은 제자리걸음 reference motion을 기준으로 다리 관절 12개를 움직인다. 허리는 고정하고 팔은 gait phase에 맞춰
// 흔든다. 관측 47개는 실제 로봇이 잴 수 있는 값이다.
const STAND = [
    -0.312, 0, 0, 0.669, -0.363, 0, -0.312, 0, 0, 0.669, -0.363, 0,
    0, 0, 0.073, 0.2, 0.22, 0, 1, 0, 0, 0, 0.2, -0.22, 0, 1, 0, 0, 0,
]
export const N_LEG = 12
const SUBSTEPS = 5
export const DT = 0.02
const STEP_HZ = 1.25
const SWING = 0.45            // 한 주기에서 발이 떠 있는 비율
const LIFT = 0.25             // reference motion이 고관절과 발목을 움직이는 폭(rad). 무릎은 두 배로 굽힌다
const ACTION_SCALE = 0.25
const SHOULDERS = [15, 22]

const swing = (phase: number): number => (phase < SWING ? Math.sin(Math.PI * phase / SWING) ** 2 : 0)

export class G1 {
    readonly model: MjModel
    readonly data: MjData
    command = [0, 0, 0]       // 전진, 옆걸음(m/s), 회전(rad/s)
    private phase = 0
    private last: number[] = new Array(N_LEG).fill(0)

    constructor() {
        const mj = physics()
        this.model = mj.MjModel.from_xml_string(xml)
        this.data = new mj.MjData(this.model)
    }

    // WebAssembly 메모리는 garbage collection 대상이 아니다.
    free() {
        this.data.delete()
        this.model.delete()
    }

    reset(): number[] {
        const mj = physics()
        mj.mj_resetData(this.model, this.data)
        this.data.qpos.set([0, 0, 0.76, 1, 0, 0, 0, ...STAND])
        this.data.ctrl.set(STAND)
        mj.mj_forward(this.model, this.data)
        this.phase = 0
        this.last.fill(0)
        return this.observe()
    }

    // 요청 속도가 없으면 gait phase를 멈추고 두 발로 선다.
    get standing(): boolean {
        return this.command.reduce((s, c) => s + Math.abs(c), 0) < 0.05
    }

    // 골반의 속도를 로봇 기준 방향으로 한순간에 바꾼다(m/s).
    push(dx: number, dy: number) {
        const {qpos: q, qvel: v} = this.data
        const [w, x, y, z] = [q[3], q[4], q[5], q[6]]
        const yaw = Math.atan2(2 * (x * y + w * z), 1 - 2 * (y * y + z * z))
        v[0] += Math.cos(yaw) * dx - Math.sin(yaw) * dy
        v[1] += Math.sin(yaw) * dx + Math.cos(yaw) * dy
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

    // 골반에서 본 세계의 위쪽 방향.
    up(): [number, number, number] {
        const q = this.data.qpos
        const [w, x, y, z] = [q[3], q[4], q[5], q[6]]
        return [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]
    }

    // 골반의 전진 속도와 옆 방향 속도.
    velocity(): [number, number] {
        const {qpos: q, qvel: v} = this.data
        const [w, x, y, z] = [q[3], q[4], q[5], q[6]]
        const [gx, gy] = this.up()
        return [
            (1 - 2 * (y * y + z * z)) * v[0] + 2 * (x * y + w * z) * v[1] + gx * v[2],
            2 * (x * y - w * z) * v[0] + (1 - 2 * (x * x + z * z)) * v[1] + gy * v[2],
        ]
    }

    observe(): number[] {
        const {qpos: q, qvel: v} = this.data
        const obs = [0.25 * v[3], 0.25 * v[4], 0.25 * v[5], ...this.up(), ...this.command]
        for (let i = 0; i < N_LEG; i++) obs.push(q[7 + i] - STAND[i])
        for (let i = 0; i < N_LEG; i++) obs.push(0.05 * v[6 + i])
        // 서 있어야 할 때도 phase가 진행하면 로봇이 제자리걸음을 한다.
        const beat = this.standing ? 0 : 1
        const angle = 2 * Math.PI * this.phase
        obs.push(...this.last, beat * Math.sin(angle), beat * Math.cos(angle))
        return obs
    }

    step(action: number[]): {obs: number[]; fell: boolean} {
        const mj = physics()
        this.last = action.map((a) => Math.min(4, Math.max(-4, a)))
        const target = STAND.slice()
        this.last.forEach((a, i) => {
            target[i] += ACTION_SCALE * a
        })
        for (const leg of [0, 1]) {
            const phase = (this.phase + 0.5 * leg) % 1
            const lift = this.standing ? 0 : LIFT * swing(phase)
            target[6 * leg] -= lift
            target[6 * leg + 3] += 2 * lift
            target[6 * leg + 4] -= lift
        }
        const reach = 0.35 * Math.sin(2 * Math.PI * this.phase) * Math.min(1, 1.5 * Math.abs(this.command[0]))
        target[SHOULDERS[0]] += reach
        target[SHOULDERS[1]] -= reach
        this.data.ctrl.set(target)
        for (let k = 0; k < SUBSTEPS; k++) mj.mj_step(this.model, this.data)
        this.phase = this.standing ? 0 : (this.phase + DT * STEP_HZ) % 1
        return {obs: this.observe(), fell: this.data.qpos[2] < 0.5 || this.up()[2] < 0.6}
    }
}
