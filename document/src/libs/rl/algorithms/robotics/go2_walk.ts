import {Frame, RunContext} from "../../core/frame"
import {Rng} from "../../core/rng"
import {Go2, LEFT, N_JOINTS, RIGHT, SIDE} from "../../envs/go2"

export {loadPhysics as prepare} from "../../envs/physics"

// Augmented Random Search (Mania, Guy & Recht, 2018) teaching a Unitree Go2 to walk.
// The policy is a single matrix for the two left legs. The right legs use the same matrix on
// the mirrored observation, so the gait cannot favour one side. Each update tries random changes of the matrix in both
// directions, keeps the directions that produced the best rollouts, and moves the matrix
// toward the better side of each. No gradient of the policy or of the simulator is used.

// Running mean and variance of the observations (Welford).
class Normalizer {
    count = 0
    mean: Float64Array
    squares: Float64Array

    constructor(n: number) {
        this.mean = new Float64Array(n)
        this.squares = new Float64Array(n)
    }

    add(x: number[]) {
        this.count++
        for (let j = 0; j < x.length; j++) {
            const delta = x[j] - this.mean[j]
            this.mean[j] += delta / this.count
            this.squares[j] += delta * (x[j] - this.mean[j])
        }
    }

    snapshot(): [Float64Array, Float64Array] {
        const n = this.mean.length
        const mean = this.mean.slice()
        const scale = this.squares.map((s) => Math.max(Math.sqrt(s / Math.max(this.count, 1)), 0.02))
        mean[n - 1] = 0       // the last input is the constant 1
        scale[n - 1] = 1
        return [mean, scale]
    }
}

export function* run({params: p, rng}: RunContext): Generator<Frame, void, void> {
    const robot = new Go2(p.n("command"), p.b("gait"), p.s("reward"), p.b("joints"))
    const n = robot.obsDim
    const theta = new Float64Array(LEFT.length * n)
    const seen = new Normalizer(n)
    const [sigma, horizon] = [p.n("sigma"), p.n("horizon")]
    let [mean, scale] = seen.snapshot()

    const dot = (weights: Float64Array, row: number, x: number[]): number => {
        let sum = 0
        for (let j = 0; j < n; j++) sum += weights[row * n + j] * ((x[j] - mean[j]) / scale[j])
        return sum
    }

    const rollout = (weights: Float64Array, start: Rng, record?: number[]): [number, number] => {
        let obs = robot.reset(start)
        let total = 0
        const action = new Float64Array(N_JOINTS)
        for (let t = 0; t < horizon; t++) {
            if (record) for (const x of robot.pose()) record.push(x)
            const mirrored = robot.mirror(obs)
            if (!record) {
                // Both views, so that the statistics are symmetric too.
                seen.add(obs)
                seen.add(mirrored)
            }
            for (let k = 0; k < LEFT.length; k++) {
                action[LEFT[k]] = dot(weights, k, obs)
                action[RIGHT[k]] = SIDE[k] * dot(weights, k, mirrored)
            }
            const out = robot.step(action)
            obs = out.obs
            total += out.reward
            if (out.fell) return [total, t + 1]
        }
        return [total, horizon]
    }

    let steps = 0
    try {
        while (true) {
            [mean, scale] = seen.snapshot()
            // Watched rollout: it is not used for learning and always starts from the same pose.
            const poses: number[] = []
            const [score, alive] = rollout(theta, new Rng(0), poses)
            yield {
                t: steps,
                metrics: {
                    return: score, distance: robot.data.qpos[0], goal: robot.command * horizon * 0.02,
                    seconds: alive * 0.02,
                },
                arrays: {poses},
            }
            if (steps >= p.n("steps")) return

            const trials: Array<{plus: number; minus: number; delta: Float64Array}> = []
            for (let k = 0; k < p.n("directions"); k++) {
                const delta = theta.map(() => rng.gaussian())
                const [plus, a] = rollout(theta.map((x, i) => x + sigma * delta[i]), rng)
                const [minus, b] = rollout(theta.map((x, i) => x - sigma * delta[i]), rng)
                steps += a + b
                trials.push({plus, minus, delta})
            }
            trials.sort((a, b) => Math.max(b.plus, b.minus) - Math.max(a.plus, a.minus))
            const elite = trials.slice(0, p.n("elite"))
            // Dividing by the spread of the returns makes the step independent of the reward scale.
            const returns = elite.flatMap((r) => [r.plus, r.minus])
            const center = returns.reduce((a, b) => a + b, 0) / returns.length
            const spread = Math.sqrt(returns.reduce((a, r) => a + (r - center) ** 2, 0) / returns.length) + 1e-6
            for (const {plus, minus, delta} of elite) {
                const gain = p.n("lr") / (elite.length * spread) * (plus - minus)
                for (let i = 0; i < theta.length; i++) theta[i] += gain * delta[i]
            }
        }
    } finally {
        robot.free()
    }
}
