// 한 줄을 먼저 만들면 이기는 2인 게임. python/rl/envs/boardgame.py의 미러.
// 칸 값은 1(선공), -1(후공), 0(빈칸)이고, 차례는 돌의 수에서 나온다.
export type Cells = number[]

export class BoardGame {
    readonly nCells: number
    readonly nActions: number
    readonly lines: number[][] = []

    // gravity가 참이면 돌이 그 열의 가장 아래 빈칸으로 떨어진다.
    constructor(readonly rows: number, readonly cols: number, need: number, readonly gravity: boolean) {
        this.nCells = rows * cols
        this.nActions = gravity ? cols : rows * cols
        for (let r = 0; r < rows; r++) {
            for (let c = 0; c < cols; c++) {
                for (const [dr, dc] of [[0, 1], [1, 0], [1, 1], [1, -1]]) {
                    const endR = r + dr * (need - 1)
                    const endC = c + dc * (need - 1)
                    if (endR < rows && endC >= 0 && endC < cols) {
                        this.lines.push(Array.from({length: need}, (_, k) => (r + dr * k) * cols + c + dc * k))
                    }
                }
            }
        }
    }

    start(): Cells {
        return new Array<number>(this.nCells).fill(0)
    }

    toMove(cells: Cells): number {
        let sum = 0
        for (const x of cells) sum += x
        return sum === 0 ? 1 : -1
    }

    // gravity가 있으면 맨 윗줄이 그 열에 자리가 남았는지를 알려 준다.
    legal(cells: Cells): number[] {
        const out: number[] = []
        for (let a = 0; a < this.nActions; a++) if (cells[a] === 0) out.push(a)
        return out
    }

    // 그 수가 채우는 칸.
    landing(cells: Cells, action: number): number {
        let cell = action
        if (this.gravity) while (cell + this.cols < this.nCells && cells[cell + this.cols] === 0) cell += this.cols
        return cell
    }

    play(cells: Cells, action: number): Cells {
        const after = cells.slice()
        after[this.landing(cells, action)] = this.toMove(cells)
        return after
    }

    // 이긴 쪽의 1 또는 -1, 비기면 0, 진행 중이면 null.
    result(cells: Cells): number | null {
        for (const line of this.lines) {
            const first = cells[line[0]]
            if (first !== 0 && line.every((i) => cells[i] === first)) return first
        }
        return cells.includes(0) ? null : 0
    }
}

// 기억해 두는 negamax로 구한 정확한 값. 둘 차례인 쪽이 이기면 1, 비기면 0, 지면 -1.
export class Solver {
    readonly values = new Map<string, number>()

    constructor(private game: BoardGame) {}

    value(cells: Cells): number {
        const key = cells.join()
        const known = this.values.get(key)
        if (known !== undefined) return known
        const result = this.game.result(cells)
        // 줄을 완성할 수 있는 것은 방금 둔 쪽뿐이다.
        const v = result !== null ? 0 - Math.abs(result) : Math.max(...this.actionValues(cells).values())
        this.values.set(key, v)
        return v
    }

    // 둘 수 있는 수마다, 그 수를 두는 쪽에서 본 값.
    actionValues(cells: Cells): Map<number, number> {
        return new Map(this.game.legal(cells).map((a) => [a, 0 - this.value(this.game.play(cells, a))]))
    }
}

export const GAMES = {
    tictactoe: new BoardGame(3, 3, 3, false),
    connect4: new BoardGame(4, 4, 4, true),
}
export type GameName = keyof typeof GAMES
