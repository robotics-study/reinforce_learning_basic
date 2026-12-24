import {CartPole, Pendulum, PointNav} from "../../libs/rl/envs/control"
import {GridSpec, MOVES} from "../../libs/rl/envs/gridworld"
import {usePlayback} from "./usePlayback"

// 환경을 그리는 SVG 장면들. 색은 CSS 변수라 밝은 테마와 어두운 테마에 자동으로 맞는다.

const mix = (color: string, pct: number) => `color-mix(in srgb, ${color} ${Math.round(pct)}%, var(--bg))`

// 값 0은 배경색, 양수는 청록, 음수는 주황 쪽으로 진해진다.
export const heat = (v: number, scale: number): string => {
    const a = scale > 0 ? Math.min(1, Math.abs(v) / scale) : 0
    return mix(v >= 0 ? "var(--accent-2)" : "#f97316", 6 + 62 * a)
}

interface GridSceneProps {
    grid: GridSpec
    values?: number[]                  // 상태마다 하나
    q?: number[]                       // 상태 x 행동 (행 우선). 있으면 칸을 네 삼각형으로 나눈다
    policy?: Array<number | null>      // 상태마다 행동 번호. null이면 화살표 없음
    path?: number[]                    // 지나간 상태들
    agent?: number | null
    marks?: Array<{state: number; color: string; label?: string}>
    showNumbers?: boolean
    onToggleWall?: (state: number) => void
}

const CELL = 44

export const GridScene = ({
    grid, values, q, policy, path, agent, marks = [], showNumbers = true, onToggleWall,
}: GridSceneProps) => {
    const width = grid.rows[0].length
    const height = grid.rows.length
    const cells = grid.rows.join("")
    const live = [...cells].map((c) => c !== "#" && c !== "G" && c !== "X")
    const shown = (q ?? values ?? []).filter((_, i) => live[q ? Math.floor(i / 4) : i])
    const scale = Math.max(1e-9, ...shown.map(Math.abs))
    const center = (s: number): [number, number] => [(s % width + 0.5) * CELL, (Math.floor(s / width) + 0.5) * CELL]
    const tri = (x: number, y: number, a: number) => {
        const corner = [[0, 0], [CELL, 0], [CELL, CELL], [0, CELL]]
        const [p, r] = [corner[a], corner[(a + 1) % 4]]
        return `${x + p[0]},${y + p[1]} ${x + r[0]},${y + r[1]} ${x + CELL / 2},${y + CELL / 2}`
    }
    return (
        <svg viewBox={`-1 -1 ${width * CELL + 2} ${height * CELL + 2}`} className="w-full h-auto block"
             style={{maxHeight: "62vh"}} role="img" aria-label="grid world">
            {[...cells].map((kind, s) => {
                const x = (s % width) * CELL
                const y = Math.floor(s / width) * CELL
                const fill = kind === "#" ? "var(--muted)" : kind === "G" ? mix("#22c55e", 45)
                    : kind === "X" ? mix("#f43f5e", 40) : values ? heat(values[s], scale) : "var(--bg)"
                const label = kind === "S" || kind === "G" ? kind : null
                return (
                    <g key={s} onClick={onToggleWall && (() => onToggleWall(s))}
                       style={onToggleWall && (kind === "#" || kind === ".") ? {cursor: "pointer"} : undefined}>
                        <rect x={x} y={y} width={CELL} height={CELL} fill={fill} stroke="var(--border)"/>
                        {q && live[s] && [0, 1, 2, 3].map((a) => (
                            <polygon key={a} points={tri(x, y, a)} fill={heat(q[s * 4 + a], scale)}
                                     stroke="var(--border)" strokeWidth="0.5"/>
                        ))}
                        {values && !q && showNumbers && live[s] && (
                            <text x={x + CELL / 2} y={y + CELL - 5} textAnchor="middle" fontSize="9" fill="var(--text)">
                                {Math.abs(values[s]) >= 100 ? values[s].toFixed(0) : values[s].toFixed(2)}
                            </text>
                        )}
                        {label && <text x={x + 5} y={y + 13} fontSize="11" fontWeight="700" fill="var(--text)">{label}</text>}
                    </g>
                )
            })}
            {path && path.length > 1 && (
                <polyline points={path.map((s) => center(s).join(",")).join(" ")} fill="none" stroke="var(--accent)"
                          strokeWidth="3.5" strokeLinecap="round" strokeLinejoin="round" opacity="0.85"/>
            )}
            {policy?.map((a, s) => {
                if (a === null || !live[s]) return null
                const [x, y] = center(s)
                const [dy, dx] = MOVES[a]
                return (
                    <g key={s} transform={`translate(${x} ${y - (values && showNumbers ? 4 : 0)}) rotate(${Math.atan2(dy, dx) * 180 / Math.PI})`}>
                        <path d="M-8 0H6M1 -5L7 0L1 5" fill="none" stroke="var(--text)" strokeWidth="1.8"
                              strokeLinecap="round" strokeLinejoin="round"/>
                    </g>
                )
            })}
            {marks.map((m) => {
                const [x, y] = center(m.state)
                return <g key={`${m.state}-${m.color}`}>
                    <circle cx={x} cy={y} r="7" fill={m.color}/>
                    {m.label && <text x={x} y={y - 10} textAnchor="middle" fontSize="10" fill="var(--text)">{m.label}</text>}
                </g>
            })}
            {agent != null && (
                <circle cx={center(agent)[0]} cy={center(agent)[1]} r="10" fill="var(--accent)" stroke="var(--bg)" strokeWidth="2"/>
            )}
        </svg>
    )
}

const pairs = (r: number[]) => r.length / 2

// poses: [카트 위치, 막대 각도]의 나열. 방금 끝난 episode를 실제 속도(50 fps)로 재생한다.
export const CartPoleScene = ({poses}: {poses: number[]}) => {
    const {current, index} = usePlayback(poses, pairs, 50)
    const x = 230 + (current[2 * index] ?? 0) * 70
    const th = current[2 * index + 1] ?? 0
    const lim = CartPole.X_LIMIT * 70
    return (
        <svg viewBox="0 0 460 190" className="w-full h-auto block" role="img" aria-label="cart-pole">
            <line x1={230 - lim - 26} x2={230 + lim + 26} y1="160" y2="160" stroke="var(--border)" strokeWidth="2"/>
            {[-1, 1].map((k) => <line key={k} x1={230 + k * lim} x2={230 + k * lim} y1="152" y2="168" stroke="#f43f5e" strokeWidth="2"/>)}
            <rect x={x - 24} y="140" width="48" height="20" rx="4" fill="var(--accent)"/>
            <line x1={x} y1="142" x2={x + Math.sin(th) * 110} y2={142 - Math.cos(th) * 110} stroke="var(--accent-2)"
                  strokeWidth="7" strokeLinecap="round"/>
            <circle cx={x} cy="142" r="4" fill="var(--bg)"/>
            <text x="8" y="16" fontSize="11" fill="var(--muted)">{`${index} / ${pairs(current) - 1}`}</text>
        </svg>
    )
}

// poses: [각도, 토크]의 나열 (20 fps). 각도 0이 위쪽이다.
export const PendulumScene = ({poses}: {poses: number[]}) => {
    const {current, index} = usePlayback(poses, pairs, 20)
    const th = current[2 * index] ?? 0
    const u = (current[2 * index + 1] ?? 0) / Pendulum.MAX_TORQUE
    const sweep = u * 1.9
    const arc = `M100 58A42 42 0 0 ${sweep > 0 ? 1 : 0} ${100 + 42 * Math.sin(sweep)} ${100 - 42 * Math.cos(sweep)}`
    return (
        <svg viewBox="0 0 200 200" className="w-full h-auto block mx-auto" style={{maxWidth: 300}} role="img" aria-label="pendulum">
            <circle cx="100" cy="100" r="78" fill="none" stroke="var(--border)" strokeDasharray="3 5"/>
            <line x1="100" y1="100" x2={100 + Math.sin(th) * 74} y2={100 - Math.cos(th) * 74} stroke="var(--accent)"
                  strokeWidth="9" strokeLinecap="round"/>
            {Math.abs(u) > 0.04 && <path d={arc} fill="none" stroke="#f59e0b" strokeWidth="3" strokeLinecap="round"/>}
            <circle cx="100" cy="100" r="4" fill="var(--text)"/>
        </svg>
    )
}

export interface Trail {
    points: number[]            // x, y가 번갈아 나온다 (m)
    color?: string
    opacity?: number
    dashed?: boolean
}

// 바닥 지도와 여러 궤적. arrows는 [x, y, dx, dy]의 나열로 정책의 방향장을 그린다.
export const PointNavScene = ({trails, arrows = []}: {trails: Trail[]; arrows?: number[]}) => {
    const k = 30
    const X = (x: number) => x * k
    const Y = (y: number) => (PointNav.SIZE - y) * k
    const side = PointNav.SIZE * k
    return (
        <svg viewBox={`-2 -2 ${side + 4} ${side + 4}`} className="w-full h-auto block mx-auto" style={{maxWidth: 420}}
             role="img" aria-label="point robot navigation">
            <rect x="0" y="0" width={side} height={side} fill="var(--bg)" stroke="var(--border)" strokeWidth="2"/>
            {PointNav.OBSTACLES.map(([x, y, r]) => (
                <circle key={`${x},${y}`} cx={X(x)} cy={Y(y)} r={r * k} fill={mix("var(--muted)", 45)}/>
            ))}
            <circle cx={X(PointNav.GOAL[0])} cy={Y(PointNav.GOAL[1])} r={PointNav.GOAL_RADIUS * k} fill={mix("#22c55e", 40)}
                    stroke="#22c55e"/>
            {Array.from({length: arrows.length / 4}, (_, i) => {
                const [x, y, dx, dy] = arrows.slice(4 * i, 4 * i + 4)
                return <line key={i} x1={X(x)} y1={Y(y)} x2={X(x) + dx * 13} y2={Y(y) - dy * 13} stroke="var(--muted)"
                             strokeWidth="1.4" opacity="0.7"/>
            })}
            {trails.map((tr, i) => {
                const pts = Array.from({length: tr.points.length / 2}, (_, j) => `${X(tr.points[2 * j])},${Y(tr.points[2 * j + 1])}`)
                const n = tr.points.length
                const color = tr.color ?? "var(--accent)"
                return n < 2 ? null : (
                    <g key={i} opacity={tr.opacity ?? 1}>
                        <polyline points={pts.join(" ")} fill="none" stroke={color} strokeWidth="2.4" strokeLinejoin="round"
                                  strokeDasharray={tr.dashed ? "6 4" : undefined}/>
                        <circle cx={X(tr.points[0])} cy={Y(tr.points[1])} r="3.5" fill={color}/>
                        <circle cx={X(tr.points[n - 2])} cy={Y(tr.points[n - 1])} r={PointNav.RADIUS * k} fill="none"
                                stroke={color} strokeWidth="2"/>
                    </g>
                )
            })}
        </svg>
    )
}

// 막대 그래프. 확률, action value, 방문 횟수에 쓴다.
export const BarScene = ({values, labels, highlight, range, marks}: {
    values: number[]; labels: string[]; highlight?: number; range?: [number, number]; marks?: number[]
}) => {
    const low = range?.[0] ?? Math.min(0, ...values, ...(marks ?? []))
    const high = range?.[1] ?? Math.max(1e-9, ...values, ...(marks ?? []))
    const w = 440 / values.length
    const y = (v: number) => 12 + (1 - (v - low) / (high - low)) * 140
    return (
        <svg viewBox="0 0 460 180" className="w-full h-auto block" role="img" aria-label="bar chart">
            <line x1="10" x2="450" y1={y(0)} y2={y(0)} stroke="var(--border)"/>
            {values.map((v, i) => (
                <g key={i}>
                    <rect x={10 + i * w + w * 0.14} width={w * 0.72} y={Math.min(y(v), y(0))} height={Math.abs(y(v) - y(0))}
                          rx="2" fill={i === highlight ? "var(--accent)" : mix("var(--accent-2)", 55)}/>
                    {marks && <line x1={10 + i * w + w * 0.06} x2={10 + i * w + w * 0.94} y1={y(marks[i])} y2={y(marks[i])}
                                    stroke="#f59e0b" strokeWidth="2.2"/>}
                    <text x={10 + (i + 0.5) * w} y="172" textAnchor="middle" fontSize="11" fill="var(--muted)">{labels[i]}</text>
                </g>
            ))}
        </svg>
    )
}
