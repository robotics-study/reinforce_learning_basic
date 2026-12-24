import policies from "../../../../../../policies/g1_walk.json"
import {Frame, RunContext} from "../../core/frame"
import {DT, G1} from "../../envs/g1"

export {loadPhysics as prepare} from "../../envs/physics"

// Runs the walking policy that rl/robotics/g1_train.py learned for the Unitree G1 humanoid.
// Training is not part of this file: it took tens of millions of control steps.
const SECOND = Math.round(1 / DT)

export const SNAPSHOTS = policies.snapshots.map((s) => s.steps)

// tanh network from one snapshot of the training run; returns the mean action.
export class WalkPolicy {
    private flat: Float32Array

    constructor(snapshot: number) {
        const bytes = Uint8Array.from(atob(policies.snapshots.at(snapshot)!.weights), (c) => c.charCodeAt(0))
        this.flat = new Float32Array(bytes.buffer)
    }

    act(obs: number[]): number[] {
        const sizes = policies.sizes
        let x = obs
        let at = 0
        for (let k = 0; k + 1 < sizes.length; k++) {
            const [n, m] = [sizes[k], sizes[k + 1]]
            const y: number[] = []
            for (let j = 0; j < m; j++) {
                let sum = this.flat[at + n * m + j]
                for (let i = 0; i < n; i++) sum += x[i] * this.flat[at + i * m + j]
                y.push(k + 2 < sizes.length ? Math.tanh(sum) : sum)
            }
            at += (n + 1) * m
            x = y
        }
        return x
    }
}

// One frame per simulated second. A fallen robot ends the run.
export function* run({params: p}: RunContext): Generator<Frame, void, void> {
    const robot = new G1()
    try {
        const policy = new WalkPolicy(p.n("snapshot"))
        robot.command = [p.n("forward"), p.n("sideways"), p.n("turn")]
        let obs = robot.reset()
        let poses = robot.pose()
        let speed = 0
        for (let t = 1; t <= p.n("steps"); t++) {
            if (t === p.n("push_at")) robot.push(0, p.n("push"))
            const out = robot.step(policy.act(obs))
            obs = out.obs
            speed += robot.velocity()[0]
            poses.push(...robot.pose())
            if (out.fell || t % SECOND === 0 || t === p.n("steps")) {
                yield {
                    t,
                    metrics: {
                        speed: speed / ((t - 1) % SECOND + 1), height: robot.data.qpos[2],
                        fell: Number(out.fell),
                    },
                    arrays: {poses},
                }
                poses = []
                speed = 0
            }
            if (out.fell) return
        }
    } finally {
        robot.free()
    }
}
