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

// Action probabilities of the epsilon-greedy policy. Tied maxima share the greedy part.
export function policyProbs(q: number[], epsilon: number): number[] {
    const best = Math.max(...q)
    const ties = q.filter((v) => v === best).length
    return q.map((v) => epsilon / q.length + (v === best ? (1 - epsilon) / ties : 0))
}

// Value iteration on the true model. Only used to know the right answer, never to learn.
export function optimalQ(world: GridWorld, gamma: number, tol = 1e-10): number[][] {
    const q = zeros(world.nStates, world.nActions)
    let change = 1
    while (change > tol) {
        change = 0
        for (let s = 0; s < world.nStates; s++) {
            if (world.isWall(s) || world.isTerminal(s)) continue
            for (let a = 0; a < world.nActions; a++) {
                let next = 0
                for (const o of world.outcomes(s, a)) {
                    const future = o.terminated ? 0 : gamma * Math.max(...q[o.state])
                    next += o.prob * (o.reward + future)
                }
                change = Math.max(change, Math.abs(next - q[s][a]))
                q[s][a] = next
            }
        }
    }
    return q
}
