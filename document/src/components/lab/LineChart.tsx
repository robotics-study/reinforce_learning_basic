import {useMemo} from "react"

// 학습 곡선. SVG라서 테마 색(CSS 변수)과 확대가 그대로 적용된다.
export interface Series {
    label: string
    color: string
    points: Array<[number, number]>
    faint?: boolean          // 비교용 이전 실행
    dashed?: boolean
}

interface LineChartProps {
    title: string
    series: Series[]
    smooth?: number          // 이동 평균 창(점 개수). 원래 값은 옅게 함께 그린다
    yRange?: [number, number]
    xLabel?: string
    height?: number
    marks?: Array<{y: number; label: string}>   // 수평 기준선 (최적값 등)
}

const W = 460
const PAD = {left: 46, right: 12, top: 10, bottom: 30}
const MAX_POINTS = 400

export const SERIES_COLORS = ["var(--accent)", "var(--accent-2)", "#f59e0b", "#f43f5e", "#22c55e"]

const movingAverage = (pts: Array<[number, number]>, n: number): Array<[number, number]> => {
    let sum = 0
    return pts.map(([x, y], i) => {
        sum += y
        if (i >= n) sum -= pts[i - n][1]
        return [x, sum / Math.min(i + 1, n)]
    })
}

// 화면 너비보다 촘촘한 점은 일정한 간격으로 솎는다. 마지막 점은 항상 남긴다.
const thin = (pts: Array<[number, number]>) => {
    const step = Math.ceil(pts.length / MAX_POINTS)
    return step <= 1 ? pts : pts.filter((_, i) => i % step === 0 || i === pts.length - 1)
}

export const niceTicks = (low: number, high: number, count = 4): number[] => {
    const span = high - low || 1
    const raw = span / count
    const mag = 10 ** Math.floor(Math.log10(raw))
    const step = [1, 2, 5, 10].map((m) => m * mag).find((s) => span / s <= count + 0.5) ?? raw
    const out: number[] = []
    for (let k = Math.ceil(low / step - 1e-9); k * step <= high + step * 1e-9; k++) out.push(k * step)
    return out
}

export const formatTick = (v: number): string => {
    const a = Math.abs(v)
    if (a >= 1e6) return `${+(v / 1e6).toFixed(1)}M`
    if (a >= 1e4) return `${+(v / 1e3).toFixed(1)}k`
    return String(+v.toPrecision(3))
}

const LineChart = ({title, series, smooth = 1, yRange, xLabel, height = 210, marks = []}: LineChartProps) => {
    const drawn = useMemo(() => series.map((s) => {
        const clean = s.points.filter(([, y]) => Number.isFinite(y))
        return {...s, raw: thin(clean), line: thin(movingAverage(clean, smooth))}
    }), [series, smooth])

    const xs = drawn.flatMap((s) => s.line.map((p) => p[0]))
    const ys = drawn.flatMap((s) => (smooth > 1 ? s.line : s.raw).map((p) => p[1])).concat(marks.map((m) => m.y))
    const x0 = xs.length ? Math.min(...xs) : 0
    const x1 = Math.max(xs.length ? Math.max(...xs) : 1, x0 + 1)
    let [y0, y1] = yRange ?? (ys.length ? [Math.min(...ys), Math.max(...ys)] : [0, 1])
    if (!yRange) {
        const pad = (y1 - y0) * 0.08 || Math.max(Math.abs(y0) * 0.1, 0.5)
        y0 -= pad
        y1 += pad
    }
    const px = (x: number) => PAD.left + (x - x0) / (x1 - x0) * (W - PAD.left - PAD.right)
    const py = (y: number) => PAD.top + (1 - (Math.min(y1, Math.max(y0, y)) - y0) / (y1 - y0)) * (height - PAD.top - PAD.bottom)
    const path = (pts: Array<[number, number]>) => pts.map(([x, y]) => `${px(x).toFixed(1)},${py(y).toFixed(1)}`).join(" ")

    return (
        <figure className="m-0 w-full">
            <figcaption className="flex flex-wrap items-center gap-x-3 gap-y-0.5 mb-1 text-xs">
                <span className="font-semibold">{title}</span>
                {drawn.length > 1 && drawn.map((s) => (
                    <span key={s.label} className="inline-flex items-center gap-1 text-muted">
                        <svg width="14" height="6" aria-hidden="true">
                            <line x1="0" y1="3" x2="14" y2="3" stroke={s.color} strokeWidth="2"
                                  strokeDasharray={s.dashed ? "4 3" : undefined} opacity={s.faint ? 0.45 : 1}/>
                        </svg>
                        {s.label}
                    </span>
                ))}
            </figcaption>
            <svg viewBox={`0 0 ${W} ${height}`} className="w-full h-auto block" role="img" aria-label={title}>
                {niceTicks(y0, y1).map((v) => (
                    <g key={v}>
                        <line x1={PAD.left} x2={W - PAD.right} y1={py(v)} y2={py(v)} stroke="var(--border)"/>
                        <text x={PAD.left - 6} y={py(v) + 3.5} textAnchor="end" fontSize="10.5" fill="var(--muted)">
                            {formatTick(v)}
                        </text>
                    </g>
                ))}
                {niceTicks(x0, x1, 5).map((v) => (
                    <text key={v} x={px(v)} y={height - PAD.bottom + 14} textAnchor="middle" fontSize="10.5"
                          fill="var(--muted)">{formatTick(v)}</text>
                ))}
                {xLabel && <text x={(PAD.left + W - PAD.right) / 2} y={height - 3} textAnchor="middle" fontSize="10.5"
                                 fill="var(--muted)">{xLabel}</text>}
                {marks.map((m) => (
                    <g key={m.label}>
                        <line x1={PAD.left} x2={W - PAD.right} y1={py(m.y)} y2={py(m.y)} stroke="var(--muted)"
                              strokeDasharray="3 4"/>
                        <text x={W - PAD.right} y={py(m.y) - 4} textAnchor="end" fontSize="10.5"
                              fill="var(--muted)">{m.label}</text>
                    </g>
                ))}
                {drawn.map((s) => (
                    <g key={s.label} fill="none" stroke={s.color} strokeLinejoin="round">
                        {smooth > 1 && !s.faint && <polyline points={path(s.raw)} strokeWidth="1" opacity="0.22"/>}
                        <polyline points={path(s.line)} strokeWidth="1.8" opacity={s.faint ? 0.4 : 1}
                                  strokeDasharray={s.dashed ? "5 4" : undefined}/>
                    </g>
                ))}
            </svg>
        </figure>
    )
}

export default LineChart
