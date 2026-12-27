import {argmax} from "../../core/policy"
import {ReplayBuffer} from "../../core/replay"
import {Rng} from "../../core/rng"
import {PointNav} from "../../envs/control"
import {GridSpec, GridWorld} from "../../envs/gridworld"
import {Tensor} from "../../nn/tensor"

// Scripted policies and the fixed datasets they generate. Mirrors python/rl/offline/common.py.
export type Point = [number, number]

// Trails of different lengths as one flat array plus the length of each.
export const pack = (trails: number[][]): [number[], number[]] => [trails.flat(), trails.map((t) => t.length)]

export const mean = (values: number[]): number => values.reduce((s, x) => s + x, 0) / values.length

// Cosine decay to 5% of `lr`, so that the last iterate stops jumping around.
export const decayed = (lr: number, step: number, total: number): number =>
    lr * (0.05 + 0.95 * 0.5 * (1 + Math.cos(Math.PI * step / total)))

// --- PointNav floor ------------------------------------------------------------------

// Every test episode starts from the dock in the lower left corner.
export const DOCK: Point = [1.2, 1.2]

// Eight compass headings for the methods that need a finite action set.
export const HEADINGS: Point[] = Array.from({length: 8},
    (_, k) => [Math.cos(k * Math.PI / 4), Math.sin(k * Math.PI / 4)])

// Unit vector toward the target, bent along the tangent of the first obstacle in the way.
export function steer(x: number, y: number, target: Point, clearance = 0.25): Point {
    const [dx, dy] = [target[0] - x, target[1] - y]
    const dist = Math.sqrt(dx * dx + dy * dy) + 1e-9
    const [ux, uy] = [dx / dist, dy / dist]
    let out: Point = [ux, uy]
    let nearest = dist
    for (const [ox, oy, rad] of PointNav.OBSTACLES) {
        const r = rad + PointNav.RADIUS + clearance
        const [cx, cy] = [ox - x, oy - y]
        const along = cx * ux + cy * uy
        const left = ux * cy - uy * cx      // signed distance of the centre from the line
        if (along <= 0 || along >= nearest || Math.abs(left) >= r) continue
        nearest = along
        const d = Math.sqrt(cx * cx + cy * cy)
        const s = Math.min(1, r / d)
        const c = Math.sqrt(1 - s * s)
        const turn = left > 0 ? -s : s
        out = [(cx * c - cy * turn) / d, (cx * turn + cy * c) / d]
    }
    return out
}

export const nearestHeading = (v: Point): number => argmax(HEADINGS.map((h) => h[0] * v[0] + h[1] * v[1]))

// One episode. `obs` and `points` hold one more position than there are actions.
export interface Episode {
    obs: number[][]
    points: number[]
    act: number[][]
    success: boolean
    terminated: boolean
}

// Act from `start` until the episode ends.
export function rollout(env: PointNav, start: Point, act: (obs: number[]) => ArrayLike<number>): Episode {
    const obs = [env.resetTo(start[0], start[1])]
    const points = env.pose()
    const actions: number[][] = []
    for (;;) {
        const a = Array.from(act(obs[obs.length - 1]))
        const out = env.step(a)
        actions.push(a)
        obs.push(out.obs)
        points.push(env.x, env.y)
        // A collision also terminates, but only the goal pays a positive final reward.
        if (out.over) {
            const {terminated} = out
            return {obs, points, act: actions, terminated, success: terminated && out.reward > 0}
        }
    }
}

// A point in the square of half width `spread` around `center`.
export function drawNear(center: Point, rng: Rng, spread = 0.4): Point {
    const x = center[0] + rng.uniform(-spread, spread)
    return [x, center[1] + rng.uniform(-spread, spread)]
}

// Visit `spot`, then head for the goal; with probability `noise` a heading is random.
// The logged action is the index of the heading.
export function behaviourEpisode(env: PointNav, start: Point, spot: Point, noise: number, rng: Rng): Episode {
    const log: number[][] = []
    let arrived = false
    const ep = rollout(env, start, () => {
        const [dx, dy] = [spot[0] - env.x, spot[1] - env.y]
        arrived = arrived || dx * dx + dy * dy < 0.25
        const k = rng.uniform() < noise ? rng.integer(8)
            : nearestHeading(steer(env.x, env.y, arrived ? PointNav.GOAL : spot))
        log.push([k])
        return HEADINGS[k]
    })
    return {...ep, act: log}
}

// Episodes of a suboptimal behaviour policy that visits a random spot first.
export function behaviourEpisodes(rng: Rng, noise: number, episodes: number): Episode[] {
    const env = new PointNav()
    return Array.from({length: episodes}, () => {
        const start = drawNear(DOCK, rng)
        return behaviourEpisode(env, start, drawNear([5, 5], rng, 4), noise, rng)
    })
}

// All steps of the dataset with a sparse reward: 1 for reaching the goal, otherwise 0.
export function transitions(data: Episode[]): ReplayBuffer {
    const size = data.reduce((n, ep) => n + ep.act.length, 0)
    const buffer = new ReplayBuffer(size, new PointNav().obsDim, 1)
    for (const ep of data) {
        ep.act.forEach((a, k) => {
            const last = k === ep.act.length - 1
            buffer.add(ep.obs[k], a, last && ep.success ? 1 : 0, ep.obs[k + 1], last && ep.terminated)
        })
    }
    return buffer
}

// Return of an episode under the sparse reward of `transitions`.
export const discountedSuccess = (ep: Episode, gamma: number): number =>
    (ep.success ? gamma ** (ep.act.length - 1) : 0)

// --- Crossing grid -------------------------------------------------------------------

// Two corridors meet at row 3, column 5. X is a dead end that finishes the episode.
export const CROSSING: GridSpec = {
    rows: [
        "#####..G...",
        "#####.####.",
        "#####.####.",
        "........X#.",
        "#####.####.",
        "#####.####.",
        "S..........",
    ],
    step_reward: 0, goal_reward: 1, pit_reward: 0, pit_terminal: true, slip: 0,
}
export const JUNCTION = 38

export interface Route {
    share: number       // of the logs
    start: number
    visit: number[]     // cells, in order
}

// No log goes from S through the middle to G, although the second and the third route
// together cover that way.
export const ROUTES: Route[] = [
    {share: 0.25, start: 66, visit: [76, 7]},          // the long way round: 19 moves
    {share: 0.50, start: 66, visit: [71, 41]},         // up to the crossing and into the dead end
    {share: 0.25, start: 33, visit: [JUNCTION, 7]},    // from the west, up at the crossing, to the goal
]
// The same with some logs of the short way, for methods that cannot stitch.
export const ROUTES_WITH_SHORTCUT: Route[] = [
    {share: 0.25, start: 66, visit: [76, 7]},
    {share: 0.25, start: 66, visit: [71, 41]},
    {share: 0.25, start: 33, visit: [JUNCTION, 7]},
    {share: 0.25, start: 66, visit: [71, 7]},          // the short way: 13 moves
]

// One logged walk: `states` has one more entry than `actions`.
export interface Walk {
    states: number[]
    actions: number[]
    success: boolean
}

// For every cell the first move of a shortest path to `target`.
export function nextMoves(world: GridWorld, target: number): number[] {
    const move = new Array<number>(world.nStates).fill(0)
    const seen = new Set([target])
    const queue = [target]
    for (let head = 0; head < queue.length; head++) {
        for (let prev = 0; prev < world.nStates; prev++) {
            if (seen.has(prev) || world.isWall(prev) || world.isTerminal(prev)) continue
            const a = [0, 1, 2, 3].find((k) => world.outcomes(prev, k)[0].state === queue[head])
            if (a === undefined) continue
            seen.add(prev)
            move[prev] = a
            queue.push(prev)
        }
    }
    return move
}

// Walks along the given routes; with probability `noise` a move is random.
export function crossingWalks(rng: Rng, noise: number, episodes: number, routes = ROUTES): Walk[] {
    const world = new GridWorld(CROSSING)
    const guides = routes.map((r) => r.visit.map((target) => nextMoves(world, target)))
    return Array.from({length: episodes}, () => {
        const which = rng.categorical(routes.map((r) => r.share))
        const {start, visit} = routes[which]
        world.state = start
        const walk: Walk = {states: [start], actions: [], success: false}
        let leg = 0
        for (;;) {
            if (world.state === visit[leg]) leg++
            const a = rng.uniform() < noise ? rng.integer(4) : guides[which][leg][world.state]
            const out = world.step(a, rng)
            walk.states.push(out.state)
            walk.actions.push(a)
            if (out.terminated) {
                walk.success = out.reward > 0
                return walk
            }
        }
    })
}

export function oneHot(states: ArrayLike<number>, size: number): Tensor {
    const out = new Tensor(states.length, size)
    for (let i = 0; i < states.length; i++) out.data[i * size + states[i]] = 1
    return out
}

// Cells visited from the start when the highest score picks the move.
export function greedyWalk(world: GridWorld, scores: Tensor, limit = 40): number[] {
    let s = world.start
    const path = [s]
    while (path.length <= limit && !world.isTerminal(s)) {
        s = world.outcomes(s, argmax(scores.row(s)))[0].state
        path.push(s)
    }
    return path
}
