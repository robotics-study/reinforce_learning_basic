import {ComponentType, lazy, Suspense} from "react"
import {GridSpec, MOVES} from "../../libs/rl/envs/gridworld"

export type {Trail} from "./scenes3d"

// 환경을 그리는 장면들. 색은 CSS 변수라 밝은 테마와 어두운 테마에 자동으로 맞는다.

export const mix = (color: string, pct: number) => `color-mix(in srgb, ${color} ${Math.round(pct)}%, var(--bg))`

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

// 3D 장면. three.js는 이런 장면이 있는 페이지에서만 받는다. shape은 받는 동안 자리를 잡아 둔다.
const lazy3d = <P extends object>(pick: (m: typeof import("./scenes3d")) => ComponentType<P>, shape: string) => {
    const Scene = lazy(async () => ({default: pick(await import("./scenes3d")) as ComponentType<object>}))
    return (props: P) => <Suspense fallback={<div className={shape}/>}><Scene {...props}/></Suspense>
}

export const CartPoleScene = lazy3d((m) => m.CartPole3D, "aspect-[2/1]")
export const PendulumScene = lazy3d((m) => m.Pendulum3D, "aspect-square")
export const PointNavScene = lazy3d((m) => m.PointNav3D, "aspect-[5/4]")
export const RobotGridScene = lazy3d((m) => m.Grid3D, "aspect-[4/3]")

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
