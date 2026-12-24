import {RunContext} from "../../core/frame"
import {argmax} from "../../core/policy"
import {GridWorld, loadGrid} from "../../envs/gridworld"

export const makeGrid = (ctx: RunContext): GridWorld =>
    new GridWorld(ctx.grid ?? loadGrid(ctx.params.s("grid")))

export const zeros = (rows: number, cols: number): number[][] =>
    Array.from({length: rows}, () => new Array<number>(cols).fill(0))

// States visited by the greedy policy if the agent never slips. Drawing only.
export function greedyPath(world: GridWorld, q: number[][], limit = 100): number[] {
    let s = world.start
    const path = [s]
    for (let k = 0; k < limit; k++) {
        const out = world.outcomes(s, argmax(q[s]))[0]
        s = out.state
        path.push(s)
        if (out.terminated) break
    }
    return path
}
