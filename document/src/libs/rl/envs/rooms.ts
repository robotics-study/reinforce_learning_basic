import {Rng} from "../core/rng"
import {Step} from "./control"
import {GridSpec, GridWorld} from "./gridworld"

// python/rl/envs/rooms.py의 미러. 방 여섯 개가 한 칸짜리 문으로 이어지고 보상은 마지막 방에만 있다.
// S 출발, G 목표, T TV가 보이는 칸, # 벽.
export const ROOMS: GridSpec = {
    rows: [
        "###################",
        "#S....#.....#.....#",
        "#.....#.....#.....#",
        "#.................#",
        "#TT...#.....#.....#",
        "#TT...#.....#.....#",
        "###############.###",
        "#.....#.....#.....#",
        "#.....#.....#.....#",
        "#.................#",
        "#.....#.....#.....#",
        "#G....#.....#.....#",
        "###################",
    ],
    step_reward: 0, goal_reward: 1, pit_reward: 0, pit_terminal: false, slip: 0,
}
export const CHANNELS = 8

// 관측은 행, 열, TV 채널의 one-hot을 이은 것이다. TV가 안 보이면 채널 자리는 모두 0이다.
export class Rooms {
    readonly world = new GridWorld(ROOMS)
    readonly nStates = this.world.nStates
    readonly nActions = this.world.nActions
    readonly obsDim = this.world.height + this.world.width + CHANNELS
    private t = 0

    constructor(readonly maxSteps: number, readonly noisyTv: boolean) {}

    get state(): number {
        return this.world.state
    }

    watching(state: number): boolean {
        return this.noisyTv && this.world.cells[state] === "T"
    }

    // 채널이 음수면 꺼진 화면이다.
    observe(state: number, channel = -1): number[] {
        const {height, width} = this.world
        const out = new Array<number>(this.obsDim).fill(0)
        out[Math.floor(state / width)] = 1
        out[height + state % width] = 1
        if (channel >= 0) out[height + width + channel] = 1
        return out
    }

    private sense(rng: Rng): number[] {
        return this.observe(this.state, this.watching(this.state) ? rng.integer(CHANNELS) : -1)
    }

    reset(rng: Rng): number[] {
        this.world.reset()
        this.t = 0
        return this.sense(rng)
    }

    step(action: number, rng: Rng): Step {
        const {reward, terminated} = this.world.step(action, rng)
        this.t++
        const truncated = !terminated && this.t >= this.maxSteps
        return {obs: this.sense(rng), reward, terminated, truncated, over: terminated || truncated}
    }
}
