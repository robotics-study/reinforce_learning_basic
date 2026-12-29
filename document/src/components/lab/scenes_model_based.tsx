import {KeyboardEvent, ReactNode, useMemo, useState} from "react"
import cn from "../../libs/cn"
import {useTr} from "../../libs/i18n"
import {evaluate, loadNet, search} from "../../libs/rl/algorithms/model_based/alphazero"
import {maxBy, Node, POSITIONS, simulate} from "../../libs/rl/algorithms/model_based/mcts"
import {argmax} from "../../libs/rl/core/policy"
import {Rng} from "../../libs/rl/core/rng"
import {BoardGame, Cells, GameName, GAMES} from "../../libs/rl/envs/boardgame"
import {Catch} from "../../libs/rl/envs/catch"
import {heat, PendulumScene} from "./scenes"
import {usePlayback} from "./usePlayback"

// Model-Based RL 갈래의 장면과, 독자가 직접 두는 게임판.

const FIRST = "var(--accent)"
const SECOND = "#f59e0b"
const percent = (x: number) => `${Math.round(100 * x)}%`

// --- 게임판 ------------------------------------------------------------------------

interface BoardProps {
    game: BoardGame
    cells: Cells
    shade?: Array<number | null>      // 행동마다 0~1. 그 수가 놓일 칸을 이만큼 진하게 칠한다
    notes?: Array<string | null>      // 행동마다 그 칸에 적을 글
    outline?: number[]                // 테두리를 두를 행동들
    onPlay?: (action: number) => void
    maxWidth?: number
}

const U = 60

export const Board = ({game, cells, shade, notes, outline = [], onPlay, maxWidth = 230}: BoardProps) => {
    const at = new Map(game.legal(cells).map((a) => [game.landing(cells, a), a]))
    return (
        <svg viewBox={`-2 -2 ${game.cols * U + 4} ${game.rows * U + 4}`} className="w-full h-auto block mx-auto"
             style={{maxWidth}} role={onPlay ? "group" : "img"} aria-label="game board">
            {cells.map((v, i) => {
                const x = (i % game.cols) * U
                const y = Math.floor(i / game.cols) * U
                const a = at.get(i)
                // 중력이 있으면 열 어디를 눌러도 그 열에 둔다.
                const action = game.gravity ? i % game.cols : i
                const playable = onPlay && cells[action] === 0
                return (
                    <g key={i} {...(playable ? {
                        role: "button", tabIndex: 0, "aria-label": `cell ${i + 1}`, style: {cursor: "pointer"},
                        onClick: () => onPlay(action),
                        onKeyDown: ({code}: KeyboardEvent) => {
                            if (code === "Enter") onPlay(action)
                        },
                    } : {})}>
                        <rect x={x} y={y} width={U} height={U} stroke="var(--border)" strokeWidth="1.5"
                              fill={a !== undefined && shade?.[a] != null ? heat(shade[a]!, 1) : "var(--bg)"}/>
                        {a !== undefined && outline.includes(a) && (
                            <rect x={x + 3} y={y + 3} width={U - 6} height={U - 6} fill="none" stroke="#22c55e" strokeWidth="2.5"/>
                        )}
                        {a !== undefined && notes?.[a] && notes[a]!.split("\n").map((line, k, all) => (
                            <text key={k} x={x + U / 2} y={y + U / 2 + 4 + (k - (all.length - 1) / 2) * 14} textAnchor="middle"
                                  fontSize="12" fill="var(--text)">{line}</text>
                        ))}
                        {v !== 0 && (game.gravity
                            ? <circle cx={x + U / 2} cy={y + U / 2} r="22" fill={v === 1 ? FIRST : SECOND}/>
                            : v === 1
                                ? <path d={`M${x + 16} ${y + 16}L${x + 44} ${y + 44}M${x + 44} ${y + 16}L${x + 16} ${y + 44}`}
                                        stroke={FIRST} strokeWidth="6" strokeLinecap="round"/>
                                : <circle cx={x + U / 2} cy={y + U / 2} r="15" fill="none" stroke={SECOND} strokeWidth="6"/>)}
                    </g>
                )
            })}
        </svg>
    )
}

// --- MCTS --------------------------------------------------------------------------

interface TreeProps {
    parent: number[]
    action: number[]
    visits: number[]
    mean: number[]
    onPath: number[]
}

// 많이 방문한 노드만 그린 search tree. 원의 크기는 방문 횟수, 색은 그 수를 둔 쪽의 평균 점수다.
const Tree = ({parent, action, visits, mean, onPath}: TreeProps) => {
    const {x, depth, width} = useMemo(() => {
        const children: number[][] = parent.map(() => [])
        parent.forEach((p, i) => p >= 0 && children[p].push(i))
        const pos = new Array<number>(parent.length).fill(0)
        const level = new Array<number>(parent.length).fill(0)
        let leaf = 0
        const place = (i: number, d: number) => {
            level[i] = d
            const kids = children[i].sort((a, b) => action[a] - action[b])
            if (!kids.length) {
                pos[i] = leaf++
                return
            }
            kids.forEach((k) => place(k, d + 1))
            pos[i] = (pos[kids[0]] + pos[kids[kids.length - 1]]) / 2
        }
        place(0, 0)
        return {x: pos, depth: level, width: Math.max(1, leaf)}
    }, [parent, action])
    const W = 500
    const X = (i: number) => (x[i] + 0.5) * W / width
    const Y = (i: number) => 18 + depth[i] * 46
    const height = 36 + 46 * Math.max(...depth)
    const r = (i: number) => 3 + 11 * Math.sqrt(visits[i] / visits[0])
    return (
        <svg viewBox={`0 0 ${W} ${height}`} className="w-full h-auto block" role="img" aria-label="search tree">
            {parent.map((p, i) => p >= 0 && (
                <line key={i} x1={X(p)} y1={Y(p)} x2={X(i)} y2={Y(i)} stroke={onPath[i] ? "var(--accent)" : "var(--border)"}
                      strokeWidth={onPath[i] ? 2.6 : 1.2}/>
            ))}
            {parent.map((p, i) => (
                <g key={i}>
                    <circle cx={X(i)} cy={Y(i)} r={r(i)} fill={p < 0 ? "var(--muted)" : heat(2 * mean[i] - 1, 1)}
                            stroke={onPath[i] ? "var(--accent)" : "var(--muted)"} strokeWidth={onPath[i] ? 2 : 0.8}/>
                    {depth[i] === 1 && <text x={X(i)} y={Y(i) - r(i) - 3} textAnchor="middle" fontSize="11"
                                             fill="var(--muted)">{visits[i]}</text>}
                </g>
            ))}
        </svg>
    )
}

export const SearchScene = ({arrays, position}: {arrays: Record<string, number[]>; position: string}) => {
    const t = useTr()
    const game = GAMES[POSITIONS[position][0]]
    const {visits, means, exact} = arrays
    const total = visits.reduce((s, v) => s + v, 0)
    const best = Math.max(...exact)
    return (
        <div className="grid gap-2">
            <Board game={game} cells={arrays.cells} shade={visits.map((v) => v / total)}
                   notes={visits.map((v, a) => (v ? `${percent(v / total)}\n${means[a].toFixed(2)}` : null))}
                   outline={exact.flatMap((v, a) => (v === best ? [a] : []))}/>
            <p className="text-xs text-muted text-center !my-0">
                {t("share of the visits and mean score of each move; the best moves have a green frame",
                    "수마다 방문 비율과 평균 점수. 정답인 수에는 초록 테두리가 있다")}
            </p>
            <Tree parent={arrays.parent} action={arrays.action} visits={arrays.node_visits} mean={arrays.node_mean}
                  onPath={arrays.on_path}/>
        </div>
    )
}

// --- 직접 두기 ----------------------------------------------------------------------

const Choice = ({active, onClick, children}: {active?: boolean; onClick: () => void; children: ReactNode}) => (
    <button type="button" onClick={onClick} aria-pressed={active}
            className={cn("px-2 py-0.5 rounded border font-mono text-xs",
                active ? "border-[var(--accent)] text-[var(--accent)] font-semibold"
                    : "border-border text-muted hover:bg-surface")}>
        {children}
    </button>
)

const useOutcome = () => {
    const t = useTr()
    return (result: number | null, human: number): string => (
        result === null ? t("your move", "당신 차례")
            : result === 0 ? t("draw", "무승부")
                : result === human ? t("you win", "당신이 이겼다") : t("you lose", "당신이 졌다")
    )
}

interface MctsMatch {
    cells: Cells
    thought: {cells: Cells; share: number[]; score: number} | null    // 상대가 마지막으로 한 탐색
}

// 신경망 없이 rollout만 쓰는 UCT와 두는 게임판. 상대의 마지막 탐색 결과를 함께 보여 준다.
export const PlayMcts = () => {
    const t = useTr()
    const outcome = useOutcome()
    const [name, setName] = useState<GameName>("tictactoe")
    const [sims, setSims] = useState(1000)
    const [human, setHuman] = useState(1)
    const [turn, setTurn] = useState(1)            // 상대의 seed. 둘 때마다 바꾼다
    const game = GAMES[name]
    const reply = (g: BoardGame, cells: Cells, n: number): MctsMatch => {
        const rng = new Rng(turn)
        setTurn(turn + 1)
        const root = new Node(g, cells)
        for (let k = 0; k < n; k++) simulate(g, root, Math.SQRT2, true, rng)
        const chosen = maxBy(root.children, (ch) => ch.visits)
        const share = new Array<number>(g.nActions).fill(0)
        for (const ch of root.children) share[ch.action] = ch.visits / n
        return {cells: g.play(cells, chosen.action), thought: {cells, share, score: chosen.mean()}}
    }
    const [match, setMatch] = useState<MctsMatch>({cells: game.start(), thought: null})
    const restart = (nextName: GameName, side: number, n: number) => {
        const g = GAMES[nextName]
        setName(nextName)
        setHuman(side)
        setSims(n)
        setMatch(side === 1 ? {cells: g.start(), thought: null} : reply(g, g.start(), n))
    }
    const result = game.result(match.cells)
    const play = (action: number) => {
        const cells = game.play(match.cells, action)
        setMatch(game.result(cells) === null ? reply(game, cells, sims) : {...match, cells})
    }
    return (
        <div className="my-5 rounded-[var(--radius)] border border-border bg-surface p-3 sm:p-4" data-play="mcts">
            <div className="flex flex-wrap gap-x-4 gap-y-1.5 items-center text-xs">
                <span className="flex gap-1">
                    <Choice active={name === "tictactoe"} onClick={() => restart("tictactoe", human, sims)}>tic-tac-toe</Choice>
                    <Choice active={name === "connect4"} onClick={() => restart("connect4", human, sims)}>Connect Four 4 x 4</Choice>
                </span>
                <span className="flex gap-1 items-center">
                    <span className="text-muted">{t("simulations", "시뮬레이션")}</span>
                    {[10, 100, 1000, 5000].map((n) => (
                        <Choice key={n} active={sims === n} onClick={() => restart(name, human, n)}>{n}</Choice>
                    ))}
                </span>
                <span className="flex gap-1">
                    <Choice active={human === 1} onClick={() => restart(name, 1, sims)}>{t("you start", "내가 먼저")}</Choice>
                    <Choice active={human === -1} onClick={() => restart(name, -1, sims)}>{t("MCTS starts", "MCTS가 먼저")}</Choice>
                </span>
            </div>
            <div className="grid sm:grid-cols-2 gap-4 mt-3">
                <div>
                    <p className="text-sm text-center !my-1 font-semibold" aria-live="polite">{outcome(result, human)}</p>
                    <Board game={game} cells={match.cells} onPlay={result === null ? play : undefined}/>
                </div>
                <div>
                    <p className="text-sm text-center !my-1 text-muted">
                        {match.thought
                            ? `${t("last MCTS search, expected score", "MCTS의 직전 search, 예상 점수")} ${match.thought.score.toFixed(2)}`
                            : t("MCTS has not moved yet", "MCTS가 아직 두지 않았다")}
                    </p>
                    <Board game={game} cells={match.thought?.cells ?? game.start()} shade={match.thought?.share}
                           notes={match.thought?.share.map((v) => (v ? percent(v) : null))}/>
                </div>
            </div>
        </div>
    )
}

// --- AlphaZero ---------------------------------------------------------------------

const PLAY_SIMULATIONS = 100

// 지금까지 학습한 신경망과 둔다. 칸의 숫자는 신경망이 그 칸에 준 확률이다.
export const PlayNetwork = ({weights, hidden, cPuct}: {weights: number[]; hidden: number; cPuct: number}) => {
    const t = useTr()
    const outcome = useOutcome()
    const game = GAMES.tictactoe
    const net = useMemo(() => loadNet(weights, hidden), [weights, hidden])
    const [human, setHuman] = useState(1)
    const [withSearch, setWithSearch] = useState(false)
    const [cells, setCells] = useState<Cells>(game.start())
    const reply = (at: Cells): Cells => {
        if (game.result(at) !== null) return at
        if (!withSearch) return game.play(at, game.legal(at)[argmax(evaluate(net, at).priors)])
        const root = search(net, at, PLAY_SIMULATIONS, cPuct, 0, new Rng(0))
        const visits = Array.from({length: game.nActions}, (_, a) => root.children.get(a)?.visits ?? 0)
        return game.play(at, argmax(visits))
    }
    const restart = (side: number) => {
        setHuman(side)
        setCells(side === 1 ? game.start() : reply(game.start()))
    }
    const result = game.result(cells)
    const {priors, value} = evaluate(net, cells)
    const shade = new Array<number | null>(game.nActions).fill(null)
    if (result === null) game.legal(cells).forEach((a, i) => {
        shade[a] = priors[i]
    })
    return (
        <div>
            <div className="flex flex-wrap justify-center gap-1 mb-2">
                <Choice active={human === 1} onClick={() => restart(1)}>{t("you start", "내가 먼저")}</Choice>
                <Choice active={human === -1} onClick={() => restart(-1)}>{t("network starts", "신경망이 먼저")}</Choice>
                <Choice active={!withSearch} onClick={() => setWithSearch(false)}>{t("network only", "신경망만")}</Choice>
                <Choice active={withSearch} onClick={() => setWithSearch(true)}>{t("network + search", "신경망 + search")}</Choice>
            </div>
            <Board game={game} cells={cells} shade={shade} notes={shade.map((q) => (q === null ? null : percent(q)))}
                   onPlay={result === null ? (a) => setCells(reply(game.play(cells, a))) : undefined}/>
            <p className="text-xs text-muted text-center !mt-2 !mb-0" aria-live="polite">
                {outcome(result, human)}
                {result === null && ` · ${t("value for you", "당신 쪽에서 본 value")} ${value.toFixed(2)}`}
            </p>
        </div>
    )
}

// --- 학습한 dynamics -------------------------------------------------------------------

const OPEN_LOOP_STEPS = 20                    // 엔진이 내보내는 open-loop 예측 하나의 길이
const STEP = 0.1                  // 결정 하나의 시간(s). 기본 repeat = 2일 때

// 왼쪽은 방금 끝난 episode, 오른쪽은 실제 각도와 신경망마다의 예측.
export const DynamicsScene = ({arrays, seconds = STEP}: {arrays: Record<string, number[]>; seconds?: number}) => {
    const t = useTr()
    const {angles, predicted, poses} = arrays
    const starts = Math.floor((angles.length - 1) / OPEN_LOOP_STEPS)
    const members = predicted.length / (starts * (OPEN_LOOP_STEPS + 1))
    const low = Math.min(...angles) - 1.5
    const high = Math.max(...angles) + 1.5
    const n = angles.length - 1
    const X = (k: number) => 34 + k / n * 316
    const Y = (a: number) => 8 + (high - a) / (high - low) * 176
    const line = (ys: number[], from: number) => ys.map((a, k) => `${X(from + k).toFixed(1)},${Y(a).toFixed(1)}`).join(" ")
    const turns: number[] = []
    for (let k = Math.ceil(low / (2 * Math.PI)); k * 2 * Math.PI <= high; k++) turns.push(k)
    return (
        <div className="grid sm:grid-cols-[2fr_3fr] items-center gap-2">
            <PendulumScene poses={poses}/>
            <svg viewBox="0 0 356 214" className="w-full h-auto block" role="img" aria-label="predicted and real angle">
                <clipPath id="plot-area"><rect x="34" y="8" width="316" height="176"/></clipPath>
                <rect x="34" y="8" width="316" height="176" fill="none" stroke="var(--border)"/>
                {turns.map((k) => <line key={k} x1="34" x2="350" y1={Y(k * 2 * Math.PI)} y2={Y(k * 2 * Math.PI)}
                                        stroke="var(--muted)" strokeDasharray="2 4"/>)}
                {turns.length <= 6 && turns.map((k) => <text key={k} x="30" y={Y(k * 2 * Math.PI) + 4} textAnchor="end"
                                                              fontSize="10" fill="var(--muted)">{t("up", "위")}</text>)}
                <g clipPath="url(#plot-area)" fill="none">
                    {Array.from({length: starts * members}, (_, i) => (
                        <polyline key={i} points={line(predicted.slice(i * (OPEN_LOOP_STEPS + 1), (i + 1) * (OPEN_LOOP_STEPS + 1)), Math.floor(i / members) * OPEN_LOOP_STEPS)}
                                  stroke="#f59e0b" strokeWidth="1.3" opacity="0.8"/>
                    ))}
                    <polyline points={line(angles, 0)} stroke="var(--accent)" strokeWidth="2.4"/>
                    {Array.from({length: starts}, (_, i) => (
                        <circle key={i} cx={X(i * OPEN_LOOP_STEPS)} cy={Y(angles[i * OPEN_LOOP_STEPS])} r="3.5" fill="var(--text)"/>
                    ))}
                </g>
                {[0, 0.25, 0.5, 0.75, 1].map((f) => (
                    <text key={f} x={X(f * n)} y="197" textAnchor={f === 1 ? "end" : "middle"} fontSize="10" fill="var(--muted)">
                        {`${+(f * n * seconds).toFixed(1)} s`}
                    </text>
                ))}
                <text x="192" y="211" textAnchor="middle" fontSize="10.5" fill="var(--muted)">
                    {t("blue: real angle, orange: predictions restarted at each dot", "파랑: 실제 각도, 주황: 점마다 새로 시작한 예측")}
                </text>
            </svg>
        </div>
    )
}

// --- World model -------------------------------------------------------------------

const PIXELS = Catch.ROWS * Catch.COLS
const CONTEXT = 2                 // 엔진이 모델에게 실제로 보여 주는 화면 수
const images = (record: number[]) => record.length / PIXELS

const Screen = ({pixels, x, color}: {pixels: number[]; x: number; color: string}) => (
    <g transform={`translate(${x} 26)`}>
        {pixels.map((v, i) => (
            <rect key={i} x={(i % Catch.COLS) * 26} y={Math.floor(i / Catch.COLS) * 26} width="26" height="26"
                  stroke="var(--border)" strokeWidth="0.8"
                  fill={`color-mix(in srgb, ${color} ${Math.round(100 * Math.min(1, v))}%, var(--bg))`}/>
        ))}
    </g>
)

// 실제 episode와, 처음 두 장만 보고 행동만 받으며 이어 간 모델의 예측을 나란히 재생한다.
export const OpenLoopScene = ({arrays}: {arrays: Record<string, number[]>}) => {
    const t = useTr()
    // 두 기록이 같은 episode의 것이도록 한 배열로 묶어 재생한다.
    const record = useMemo(() => ({real: arrays.real, predicted: arrays.predicted, reward: arrays.reward}), [arrays])
    const {current, index} = usePlayback(record, (r) => images(r.real), 4)
    const at = (r: number[]) => r.slice(index * PIXELS, (index + 1) * PIXELS)
    const reward = current.reward[index]
    return (
        <svg viewBox="0 0 400 214" className="w-full h-auto block" role="img" aria-label="real and imagined images">
            <text x="115" y="16" textAnchor="middle" fontSize="12" fill="var(--text)">{t("real", "실제")}</text>
            <text x="285" y="16" textAnchor="middle" fontSize="12" fill="var(--text)">
                {index < CONTEXT ? t("model, posterior", "모델, posterior") : t("model, open-loop prediction", "모델, open-loop prediction")}
            </text>
            <Screen pixels={at(current.real)} x={50} color="var(--accent)"/>
            <Screen pixels={at(current.predicted)} x={220} color="#f59e0b"/>
            <text x="200" y="204" textAnchor="middle" fontSize="12"
                  fill={reward > 0 ? "#22c55e" : reward < 0 ? "#f43f5e" : "var(--muted)"}>
                {reward > 0 ? t("caught", "받음") : reward < 0 ? t("missed", "놓침") : `${index} / ${images(current.real) - 1}`}
            </text>
        </svg>
    )
}
