import {GridSpec} from "../../libs/rl/envs/gridworld"
import {GridScene} from "./scenes"

// tabular 페이지에서만 쓰는 장면들.

const CELL = 44     // GridScene의 칸 크기와 같아야 겹쳐 그린 선이 맞는다

// 발산한 학습은 NaN이나 무한대를 낸다. 그림 밖으로 나가지 않게 범위 안으로 자른다.
const clamp = (v: number, low: number, high: number) => (Number.isNaN(v) ? high : Math.min(high, Math.max(low, v)))

export interface GridPath {
    states: number[]
    color: string
    label: string
}

const Legend = ({items}: {items: Array<{color: string; label: string}>}) => (
    <div className="flex flex-wrap justify-center gap-x-4 gap-y-0.5 mt-1.5 text-xs text-muted">
        {items.map((it) => (
            <span key={it.label} className="inline-flex items-center gap-1.5">
                <span className="inline-block w-3.5 h-1 rounded" style={{background: it.color}} aria-hidden="true"/>
                {it.label}
            </span>
        ))}
    </div>
)

// 한 지도 위에 여러 방법의 greedy 경로를 겹쳐 그린다. 겹친 구간이 보이도록 조금씩 어긋나게 놓는다.
export const PathsScene = ({grid, q, paths, onToggleWall}: {
    grid: GridSpec; q?: number[]; paths: GridPath[]; onToggleWall?: (state: number) => void
}) => {
    const width = grid.rows[0].length
    const height = grid.rows.length
    const at = (s: number, shift: number) =>
        `${(s % width + 0.5) * CELL + shift},${(Math.floor(s / width) + 0.5) * CELL + shift}`
    return (
        <div>
            <div className="relative">
                <GridScene grid={grid} q={q} onToggleWall={onToggleWall}/>
                <svg viewBox={`-1 -1 ${width * CELL + 2} ${height * CELL + 2}`} aria-hidden="true"
                     className="absolute inset-0 w-full h-full" style={{pointerEvents: "none"}}>
                    {paths.map((p, i) => (
                        <polyline key={p.label} points={p.states.map((s) => at(s, (i - (paths.length - 1) / 2) * 6)).join(" ")}
                                  fill="none" stroke={p.color} strokeWidth="3.5" strokeLinecap="round" strokeLinejoin="round"/>
                    ))}
                </svg>
            </div>
            <Legend items={paths}/>
        </div>
    )
}

export interface ValueLine {
    values: number[]
    color: string
    label: string
    dashed?: boolean
}

// 일렬로 놓인 상태의 value. values의 양 끝은 종료 상태라 그리지 않는다. trace는 아래쪽 막대다.
export const WalkScene = ({lines, trace, traceLabel}: {
    lines: ValueLine[]; trace?: number[]; traceLabel?: string
}) => {
    const n = lines[0].values.length - 2
    const X = (s: number) => 34 + (s - 0.5) / n * 412
    const Y = (v: number) => 14 + (1 - clamp(v, -1.25, 1.25)) * 72 + 18
    const bars = trace && trace.some((e) => e > 0) ? trace.slice(1, -1) : null
    const top = Math.max(1, ...(bars ?? []).map((e) => clamp(e, 0, 1e9)))
    const inner = Array.from({length: n}, (_, i) => i + 1)
    return (
        <div>
            <svg viewBox="0 0 460 258" className="w-full h-auto block" role="img" aria-label="state values of the random walk">
                {[-1, 0, 1].map((v) => (
                    <g key={v}>
                        <line x1="30" x2="450" y1={Y(v)} y2={Y(v)} stroke="var(--border)"/>
                        <text x="24" y={Y(v) + 3.5} textAnchor="end" fontSize="10.5" fill="var(--muted)">{v}</text>
                    </g>
                ))}
                {lines.map((line) => (
                    <g key={line.label}>
                        <polyline points={inner.map((s) => `${X(s)},${Y(line.values[s])}`).join(" ")} fill="none" stroke={line.color}
                                  strokeWidth="2" strokeDasharray={line.dashed ? "5 4" : undefined} strokeLinejoin="round"/>
                        {!line.dashed && inner.map((s) => (
                            <circle key={s} cx={X(s)} cy={Y(line.values[s])} r="3" fill={line.color}/>
                        ))}
                    </g>
                ))}
                {bars?.map((e, i) => {
                    const h = clamp(e, 0, top) / top * 30
                    return <rect key={i} x={X(i + 1) - 6} width="12" y={236 - h} height={h} rx="1.5" fill="#f59e0b" opacity="0.8"/>
                })}
                <line x1="30" x2="450" y1="236" y2="236" stroke="var(--border)"/>
                {inner.filter((s) => n <= 9 || s === 1 || s % 5 === 0 || s === n).map((s) => (
                    <text key={s} x={X(s)} y="250" textAnchor="middle" fontSize="10.5" fill="var(--muted)">{s}</text>
                ))}
            </svg>
            <Legend items={[...lines, ...(bars && traceLabel ? [{color: "#f59e0b", label: traceLabel}] : [])]}/>
        </div>
    )
}

// 독립 실행마다 얻은 추정값을 점으로 늘어놓는다. 세로선이 참값이다. 범위 밖의 점은 가장자리에 속이 빈 점으로 둔다.
export const EstimatesScene = ({rows, truth, range, truthLabel}: {
    rows: Array<{label: string; color: string; values: number[]}>
    truth: number; range: [number, number]; truthLabel: string
}) => {
    const [low, high] = range
    const X = (v: number) => 20 + (clamp(v, low, high) - low) / (high - low) * 420
    const ROW = 56
    const bottom = 18 + rows.length * ROW
    return (
        <svg viewBox={`0 0 460 ${bottom + 20}`} className="w-full h-auto block" role="img" aria-label="estimates of independent runs">
            {Array.from({length: Math.floor(high - low) + 1}, (_, i) => Math.ceil(low) + i).map((v) => (
                <g key={v}>
                    <line x1={X(v)} x2={X(v)} y1="18" y2={bottom} stroke="var(--border)"/>
                    <text x={X(v)} y={bottom + 14} textAnchor="middle" fontSize="10.5" fill="var(--muted)">{v}</text>
                </g>
            ))}
            {rows.map((row, r) => (
                <g key={row.label}>
                    <text x="20" y={18 + r * ROW + 12} fontSize="11" fill="var(--text)">{row.label}</text>
                    {row.values.map((v, i) => {
                        const outside = v < low || v > high
                        // 겹친 점을 구분하려고 번호에 따라 위아래로 흩뜨린다. 세로 위치에는 뜻이 없다.
                        return <circle key={i} cx={X(v)} cy={18 + r * ROW + 22 + (i * 7) % 26} r="2.8" stroke={row.color}
                                       fill={outside ? "none" : row.color} fillOpacity="0.55" strokeOpacity={outside ? 1 : 0}/>
                    })}
                </g>
            ))}
            <line x1={X(truth)} x2={X(truth)} y1="14" y2={bottom} stroke="var(--text)" strokeWidth="1.6" strokeDasharray="4 3"/>
            <text x={X(truth)} y="10" textAnchor="middle" fontSize="10.5" fill="var(--text)">{truthLabel}</text>
        </svg>
    )
}

// 갱신 한 번이 쓰는 표본의 범위(backup diagram). 빈 원은 상태, 작은 점은 행동, 사각형은 종료 상태다.
export const BackupFigure = ({labels}: {labels: {dp: string; td: string; nstep: string; mc: string; bootstrap: string; end: string}}) => {
    const STEP = 44
    const column = (x: number, steps: number, title: string, terminal: boolean) => (
        <g key={title}>
            <text x={x} y="16" textAnchor="middle" fontSize="12" fontWeight="600" fill="var(--text)">{title}</text>
            <line x1={x} x2={x} y1="38" y2={38 + steps * STEP} stroke="var(--muted)" strokeWidth="1.5"/>
            {Array.from({length: steps + 1}, (_, i) => {
                const y = 38 + i * STEP
                const last = i === steps
                return (
                    <g key={i}>
                        {!last && <circle cx={x} cy={y + STEP / 2} r="3.5" fill="var(--text)"/>}
                        {last && terminal
                            ? <rect x={x - 8} y={y - 8} width="16" height="16" fill="var(--muted)" stroke="var(--text)"/>
                            : <circle cx={x} cy={y} r="8" fill={last ? "var(--accent)" : "var(--bg)"} stroke="var(--text)" strokeWidth="1.5"/>}
                    </g>
                )
            })}
        </g>
    )
    const leaves = [-39, -13, 13, 39]
    return (
        <svg viewBox="0 0 520 270" className="w-full h-auto block mx-auto my-4" style={{maxWidth: 560}} role="img" aria-label="backup diagrams">
            <text x="75" y="16" textAnchor="middle" fontSize="12" fontWeight="600" fill="var(--text)">{labels.dp}</text>
            {[-26, 26].map((d, i) => (
                <g key={d} stroke="var(--muted)" strokeWidth="1.5">
                    <line x1="75" y1="38" x2={75 + d} y2="60"/>
                    {leaves.slice(2 * i, 2 * i + 2).map((x) => <line key={x} x1={75 + d} y1="60" x2={75 + x} y2="82"/>)}
                    <circle cx={75 + d} cy="60" r="3.5" fill="var(--text)" stroke="none"/>
                </g>
            ))}
            {leaves.map((x) => <circle key={x} cx={75 + x} cy="82" r="8" fill="var(--accent)" stroke="var(--text)" strokeWidth="1.5"/>)}
            <circle cx="75" cy="38" r="8" fill="var(--bg)" stroke="var(--text)" strokeWidth="1.5"/>
            {column(205, 1, labels.td, false)}
            {column(325, 3, labels.nstep, false)}
            {column(445, 4, labels.mc, true)}
            <circle cx="70" cy="246" r="7" fill="var(--accent)" stroke="var(--text)"/>
            <text x="84" y="250" fontSize="11.5" fill="var(--muted)">{labels.bootstrap}</text>
            <rect x="313" y="239" width="14" height="14" fill="var(--muted)" stroke="var(--text)"/>
            <text x="334" y="250" fontSize="11.5" fill="var(--muted)">{labels.end}</text>
        </svg>
    )
}
