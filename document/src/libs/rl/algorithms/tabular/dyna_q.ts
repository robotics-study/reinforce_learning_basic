import {Frame, RunContext} from "../../core/frame"
import {argmax, epsilonGreedy} from "../../core/policy"
import {Rng} from "../../core/rng"
import {ChangingMaze} from "../../envs/changing_maze"
import {GridWorld, Outcome} from "../../envs/gridworld"
import {greedyPath, makeGrid, zeros} from "./common"

// Mirrors python/rl/tabular/dyna_q.py. The model stores the last observed outcome of each
// state-action pair, which is only right for deterministic environments.
type Transition = Pick<Outcome, "reward" | "state" | "terminated">

const ascending = (xs: Iterable<number>): number[] => [...xs].sort((a, b) => a - b)

class Dyna {
    readonly q: number[][]
    updates = 0
    private readonly alpha: number
    private readonly gamma: number
    private readonly epsilon: number
    private readonly planning: number
    private readonly theta: number
    private readonly prioritized: boolean
    private readonly nActions: number
    private readonly model: Array<Map<number, Transition>>
    // States with at least one modelled action, oldest first.
    private readonly known: number[] = []
    private time = 0
    private readonly lastTry: number[][]
    private readonly priority: number[]
    private readonly predecessors: Array<Set<number>>

    constructor(ctx: RunContext, world: GridWorld, private readonly rng: Rng, private readonly kappa = 0) {
        const p = ctx.params
        this.alpha = p.n("alpha")
        this.gamma = p.n("gamma")
        this.epsilon = p.n("epsilon")
        this.planning = p.n("planning")
        this.theta = p.n("theta")
        this.prioritized = p.b("prioritized")
        this.nActions = world.nActions
        this.q = zeros(world.nStates, world.nActions)
        this.model = Array.from({length: world.nStates}, () => new Map())
        this.lastTry = zeros(world.nStates, world.nActions)
        this.priority = new Array<number>(world.nStates * world.nActions).fill(0)
        this.predecessors = Array.from({length: world.nStates}, () => new Set())
    }

    act(s: number): number {
        return epsilonGreedy(this.q[s], this.epsilon, this.rng)
    }

    learn(s: number, a: number, seen: Transition) {
        this.time++
        this.lastTry[s][a] = this.time
        if (!this.model[s].size) this.known.push(s)
        const pair = s * this.nActions + a
        const before = this.model[s].get(a)
        if (before) this.predecessors[before.state].delete(pair)
        this.model[s].set(a, seen)
        this.predecessors[seen.state].add(pair)
        if (this.prioritized) {
            this.sweep(pair)
        } else {
            this.update(s, a, seen)
            for (let k = 0; k < this.planning; k++) this.planStep()
        }
    }

    private error(s: number, a: number, {reward, state, terminated}: Transition): number {
        return reward + (terminated ? 0 : this.gamma * Math.max(...this.q[state])) - this.q[s][a]
    }

    private update(s: number, a: number, outcome: Transition) {
        this.q[s][a] += this.alpha * this.error(s, a, outcome)
        this.updates++
    }

    private planStep() {
        const {rng, kappa} = this
        const s = this.known[rng.integer(this.known.length)]
        if (kappa === 0) {
            const tried = ascending(this.model[s].keys())
            const a = tried[rng.integer(tried.length)]
            this.update(s, a, this.model[s].get(a)!)
            return
        }
        // Dyna-Q+ also simulates actions it has never tried. Until it knows better, it
        // assumes that they change nothing, so only the bonus makes them attractive.
        const a = rng.integer(this.nActions)
        const known = this.model[s].get(a) ?? {reward: 0, state: s, terminated: false}
        const bonus = kappa * Math.sqrt(this.time - this.lastTry[s][a])
        this.update(s, a, {...known, reward: known.reward + bonus})
    }

    private sweep(start: number) {
        this.push(start)
        // One update stands in for the direct one, so the budget equals that of Dyna-Q.
        for (let k = 0; k <= this.planning; k++) {
            const pair = argmax(this.priority)
            if (this.priority[pair] === 0) return
            this.priority[pair] = 0
            const [s, a] = this.split(pair)
            this.update(s, a, this.model[s].get(a)!)
            for (const before of ascending(this.predecessors[s])) this.push(before)
        }
    }

    private push(pair: number) {
        const [s, a] = this.split(pair)
        const size = Math.abs(this.error(s, a, this.model[s].get(a)!))
        if (size > this.theta) this.priority[pair] = Math.max(this.priority[pair], size)
    }

    private split(pair: number): [number, number] {
        return [Math.floor(pair / this.nActions), pair % this.nActions]
    }
}

export function* run(ctx: RunContext): Generator<Frame, void, void> {
    yield* ctx.params.s("task") === "fixed" ? fixed(ctx) : changing(ctx)
}

function* fixed(ctx: RunContext): Generator<Frame, void, void> {
    const {params: p, rng} = ctx
    const world = makeGrid(ctx)
    const agent = new Dyna(ctx, world, rng)
    for (let episode = 1; episode <= p.n("episodes"); episode++) {
        let s = world.reset()
        let ret = 0
        let steps = 0
        for (let k = 0; k < p.n("max_steps"); k++) {
            const a = agent.act(s)
            const out = world.step(a, rng)
            agent.learn(s, a, out)
            ret += out.reward
            steps++
            s = out.state
            if (out.terminated) break
        }
        yield {
            t: episode,
            metrics: {return: ret, steps, updates: agent.updates},
            arrays: {q: agent.q.flat(), path: greedyPath(world, agent.q)},
        }
    }
}

// Dyna-Q and Dyna-Q+ side by side, each averaged over independent runs.
function* changing(ctx: RunContext): Generator<Frame, void, void> {
    const {params: p, rng} = ctx
    const runs = p.n("runs")
    const groups = ([["dyna_q", 0], ["dyna_q_plus", p.n("kappa")]] as const).map(([name, kappa]) => ({
        name, total: 0,
        pairs: Array.from({length: runs}, () => {
            const maze = new ChangingMaze(p.s("task"))
            return {maze, agent: new Dyna(ctx, maze.world, rng, kappa), state: maze.reset()}
        }),
    }))

    for (let t = 1; t <= p.n("steps"); t++) {
        for (const group of groups) {
            for (const pair of group.pairs) {
                const a = pair.agent.act(pair.state)
                const out = pair.maze.step(a, rng)
                pair.agent.learn(pair.state, a, out)
                group.total += out.reward
                pair.state = out.terminated ? pair.maze.reset() : out.state
            }
        }
        if (t % p.n("report_every") === 0) {
            const {world} = groups[0].pairs[0].maze
            const arrays: Frame["arrays"] = {
                walls: Array.from({length: world.nStates}, (_, s) => (world.isWall(s) ? 1 : 0)),
            }
            const metrics: Frame["metrics"] = {}
            for (const {name, total, pairs} of groups) {
                arrays[`path_${name}`] = greedyPath(world, pairs[0].agent.q)
                metrics[`reward_${name}`] = total / runs
            }
            yield {t, metrics, arrays}
        }
    }
}
