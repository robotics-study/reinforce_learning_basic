import mazes from "../../../../../configs/envs/changing_mazes.json"
import {Rng} from "../core/rng"
import {GridWorld, Outcome} from "./gridworld"

// python/rl/envs/changing_maze.py의 미러. 정해진 시각에 벽이 한 번 바뀌는 미로.
const REWARDS = {step_reward: 0, goal_reward: 1, pit_reward: -1, pit_terminal: true, slip: 0}

export type MazeName = keyof typeof mazes

export class ChangingMaze {
    world: GridWorld
    private readonly after: GridWorld
    private readonly changeAt: number
    private time = 0

    constructor(name: string) {
        if (!(name in mazes)) throw new Error(`unknown maze: ${name}`)
        const doc = mazes[name as MazeName]
        this.world = new GridWorld({rows: doc.before, ...REWARDS})
        this.after = new GridWorld({rows: doc.after, ...REWARDS})
        this.changeAt = doc.change_at
    }

    reset(): number {
        return this.world.reset()
    }

    step(a: number, rng: Rng): Outcome {
        if (this.time === this.changeAt) {
            this.after.state = this.world.state
            this.world = this.after
        }
        this.time++
        return this.world.step(a, rng)
    }
}
