import {discountedReturns} from "../../core/returns"
import {Rng} from "../../core/rng"
import {ControlEnv, Pendulum} from "../../envs/control"
import {MLP} from "../../nn/layers"
import {Tensor} from "../../nn/tensor"

// Pieces shared by DDPG, TD3 and SAC. Mirrors python/rl/continuous/common.py.
export type Policy = (obs: Tensor) => Tensor     // (B, obsDim) -> (B, actDim)

// Every evaluation starts from the same states, so two points of a learning curve, or two
// runs, differ only in the policy. A separate generator leaves the training stream alone.
export const EVAL_SEED = 7
export const EVAL_STARTS = 4
const RETURN_STEPS = 200     // length of a training episode
// The critic predicts an infinite discounted sum. Rolling out 200 steps past the last
// compared state leaves out a tail weighted by gamma^200, about 0.02 for gamma = 0.98.
const BIAS_STEPS = 100
const BIAS_HORIZON = 300

export const MAP_ANGLES = 33
export const MAP_SPEEDS = 17

export interface Trajectory {
    obs: number[][]
    act: number[][]
    rew: number[]
    poses: number[]
    terminated: boolean
}

export interface Evaluation {
    ret: number          // mean undiscounted return of one episode
    predicted: number    // mean critic value over the compared states
    observed: number     // mean discounted return that followed those states
    poses: number[]      // first rollout, for the scene
}

export const sum = (xs: ArrayLike<number>): number => {
    let s = 0
    for (let i = 0; i < xs.length; i++) s += xs[i]
    return s
}

export const average = (xs: ArrayLike<number>): number => sum(xs) / xs.length

// Run one episode per environment, evaluating the policy on all of them at once.
export function rollout(envs: ControlEnv[], start: number[][], policy: Policy): Trajectory[] {
    const obs = [...start]
    const out: Trajectory[] = envs.map((env) => ({obs: [], act: [], rew: [], poses: env.pose(), terminated: false}))
    let alive = envs.map((_, i) => i)
    while (alive.length) {
        const actions = policy(Tensor.fromRows(alive.map((i) => obs[i])))
        alive = alive.filter((i, row) => {
            const act = [...actions.row(row)]
            const step = envs[i].step(act)
            out[i].obs.push(obs[i])
            out[i].act.push(act)
            out[i].rew.push(step.reward)
            out[i].poses.push(...envs[i].pose())
            out[i].terminated = step.terminated
            obs[i] = step.obs
            return !step.over
        })
    }
    return out
}

// Noise-free return, and the critic's prediction next to the return that was observed.
export function evaluatePendulum(policy: Policy, critic: MLP, gamma: number): Evaluation {
    const rng = new Rng(EVAL_SEED)
    const envs = Array.from({length: EVAL_STARTS}, () => new Pendulum(BIAS_HORIZON))
    const runs = rollout(envs, envs.map((env) => env.reset(rng)), policy)
    const inputs = runs.flatMap((r) => r.obs.slice(0, BIAS_STEPS).map((o, k) => [...o, ...r.act[k]]))
    const observed = runs.flatMap((r) => discountedReturns(r.rew, gamma).slice(0, BIAS_STEPS))
    return {
        ret: average(runs.map((r) => sum(r.rew.slice(0, RETURN_STEPS)))),
        predicted: average(critic.predict(Tensor.fromRows(inputs)).data),
        observed: average(observed),
        poses: runs[0].poses.slice(0, 2 * (RETURN_STEPS + 1)),
    }
}

// Action on a grid of angles (columns) and angular velocities (rows, -8 to 8 rad/s).
export function pendulumMap(policy: Policy): number[] {
    const grid: number[][] = []
    for (let r = 0; r < MAP_SPEEDS; r++) {
        for (let c = 0; c < MAP_ANGLES; c++) {
            const th = -Math.PI + 2 * Math.PI * c / (MAP_ANGLES - 1)
            grid.push([Math.cos(th), Math.sin(th), -1 + 2 * r / (MAP_SPEEDS - 1)])
        }
    }
    const act = policy(Tensor.fromRows(grid))
    return grid.map((_, i) => act.row(i)[0])
}

// Forward pass with constant weights: the gradient reaches `x` but not the network.
// The actor update differentiates the critic with respect to the action only.
export function frozen(net: MLP, x: Tensor): Tensor {
    const last = net.weights.length - 1
    return net.weights.reduce((h, w, k) => {
        const out = h.matmul(w.detach()).add(net.biases[k].detach())
        return k < last ? out.relu() : out
    }, x)
}

export const randomAction = (dim: number, rng: Rng): number[] =>
    Array.from({length: dim}, () => rng.uniform(-1, 1))

export const clip = (x: number, low: number, high: number): number => Math.min(high, Math.max(low, x))
