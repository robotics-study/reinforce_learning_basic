import {ReactNode, useCallback, useEffect, useMemo, useRef, useState} from "react"
import CanvasFigure from "../CanvasFigure"
import cn from "../../libs/cn"
import {Localized} from "../../../types/global"
import {pick, useLang, useTr} from "../../libs/i18n"
import {Frame} from "../../libs/rl/core/frame"
import {ParamValue} from "../../libs/rl/core/params"
import {GridSpec, loadGrid} from "../../libs/rl/envs/gridworld"
import {configOf} from "../../libs/rl/registry"
import {useTraining} from "../../libs/rl/useTraining"
import LineChart, {Series, SERIES_COLORS} from "./LineChart"

// 페이지의 알고리즘을 브라우저에서 처음부터 학습시키는 실험대. 저장된 결과를 재생하지 않는다.
// 파라미터를 바꾸면 새로 시작하고, 직전 실행의 곡선은 옅게 남아 비교할 수 있다.

export interface ChartSpec {
    title: Localized
    series: Array<{metric: string; label: Localized; dashed?: boolean}>
    smooth?: number
    yRange?: [number, number]
    marks?: Array<{y: number; label: Localized}>
}

export interface ControlSpec {
    name: string                 // config의 파라미터 이름
    label?: Localized
    values: ParamValue[]         // 고를 수 있는 값
}

export interface SceneProps {
    frame: Frame
    frames: Frame[]
    params: Record<string, ParamValue>
    grid: GridSpec | null
    // 격자를 편집할 수 있을 때만 있다. 셀 번호를 받아 벽과 빈 칸을 바꾼다.
    onToggleWall?: (state: number) => void
}

interface TrainingLabProps {
    slug: string
    label: string
    controls: ControlSpec[]
    charts: ChartSpec[]
    xLabel: Localized
    scene?: (props: SceneProps) => ReactNode
    // "보통" 속도의 초당 프레임 수. 빠른 tabular method는 낮게, 느린 deep RL은 0(제한 없음)으로 둔다.
    fps?: number
    // config의 grid 파라미터를 쓰는 격자 과제면 true. 셀을 눌러 벽을 고칠 수 있다.
    editableGrid?: boolean
    // 화면에 보여 줄 때 기본값 대신 쓰는 값.
    overrides?: Record<string, ParamValue>
    hint?: ReactNode
}

const Button = ({active, onClick, children, label}: {
    active?: boolean; onClick: () => void; children: ReactNode; label?: string
}) => (
    <button type="button" onClick={onClick} aria-label={label} aria-pressed={active}
            className={cn("px-2 py-0.5 rounded border font-mono tabular-nums inline-flex items-center gap-1",
                active ? "border-[var(--accent)] text-[var(--accent)] font-semibold"
                    : "border-border text-muted hover:bg-surface")}>
        {children}
    </button>
)

const TrainingLab = ({
    slug, label, controls, charts, xLabel, scene, fps = 0, editableGrid, overrides, hint,
}: TrainingLabProps) => {
    const t = useTr()
    const {lang} = useLang()
    const {frames, last, grid: drawn, status, error, play, pause, start} = useTraining(slug)
    const defaults = useMemo(() => {
        const out: Record<string, ParamValue> = {}
        for (const p of configOf(slug).params) out[p.name] = p.default
        return {...out, ...overrides}
        // overrides는 페이지의 상수다.
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [slug])
    const [params, setParams] = useState(defaults)
    const [seed, setSeed] = useState(1)
    const [grid, setGrid] = useState<GridSpec | null>(() => (editableGrid ? loadGrid(String(defaults.grid)) : null))
    const [fast, setFast] = useState(fps === 0)
    const [previous, setPrevious] = useState<{frames: Frame[]; label: string} | null>(null)
    const [visible, setVisible] = useState(false)
    const box = useRef<HTMLDivElement>(null)

    // 화면에 들어올 때 첫 프레임을 계산한다. 보지 않는 실험대는 CPU를 쓰지 않는다.
    useEffect(() => {
        const el = box.current
        if (!el) return
        const io = new IntersectionObserver(([entry]) => {
            if (entry.isIntersecting) setVisible(true)
        }, {rootMargin: "200px"})
        io.observe(el)
        return () => io.disconnect()
    }, [])

    useEffect(() => {
        if (visible) start(params, seed, grid ?? undefined)
        // 첫 실행만 여기서 시작한다. 이후에는 restart가 맡는다.
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [visible])

    const speed = (isFast: boolean) => (isFast ? 0 : fps)

    // 바뀐 설정으로 다시 시작한다. 달라진 값은 이전 곡선의 이름이 된다.
    const restart = useCallback((next: {params?: Record<string, ParamValue>; seed?: number; grid?: GridSpec | null}) => {
        const p = next.params ?? params
        const sd = next.seed ?? seed
        const g = next.grid === undefined ? grid : next.grid
        if (frames.length > 1) {
            const changed = controls.filter((c) => p[c.name] !== params[c.name]).map((c) => `${c.name}=${params[c.name]}`)
            if (sd !== seed) changed.push(`seed=${seed}`)
            setPrevious({frames, label: changed.join(", ") || t("previous run", "이전 실행")})
        }
        const wasRunning = status === "running"
        setParams(p)
        setSeed(sd)
        setGrid(g)
        start(p, sd, g ?? undefined)
        if (wasRunning) play(speed(fast))
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [params, seed, grid, frames, status, fast, start, play, controls])

    const setParam = (name: string, value: ParamValue) => {
        if (params[name] === value) return
        restart({
            params: {...params, [name]: value},
            grid: editableGrid && name === "grid" ? loadGrid(String(value)) : undefined,
        })
    }

    const toggleWall = (s: number) => {
        if (!grid) return
        const width = grid.rows[0].length
        const [r, c] = [Math.floor(s / width), s % width]
        const cell = grid.rows[r][c]
        if (cell !== "#" && cell !== ".") return
        const row = grid.rows[r].slice(0, c) + (cell === "#" ? "." : "#") + grid.rows[r].slice(c + 1)
        restart({grid: {...grid, rows: grid.rows.map((old, i) => (i === r ? row : old))}})
    }

    const seriesOf = (spec: ChartSpec): Series[] => {
        const now = spec.series.map((s, i) => ({
            label: pick(lang, s.label), color: SERIES_COLORS[i % SERIES_COLORS.length], dashed: s.dashed,
            points: frames.map((f) => [f.t, f.metrics[s.metric]] as [number, number]),
        }))
        if (!previous) return now
        // 바꾼 파라미터가 영향을 준 곡선을 비교 대상으로 고른다. 고정된 기준선은 달라지지 않는다.
        const s = spec.series.find(({metric}) => previous.frames.some((f, i) =>
            frames[i] && f.metrics[metric] !== frames[i].metrics[metric])) ?? spec.series[0]
        return [{
            label: previous.label, color: "var(--muted)", faint: true,
            points: previous.frames.map((f) => [f.t, f.metrics[s.metric]] as [number, number]),
        }, ...now]
    }

    const running = status === "running"
    const body = last && (
        <>
            {scene && (
                <div className="w-full max-w-[520px] mx-auto">
                    {scene({frame: last, frames, params, grid: drawn, onToggleWall: editableGrid ? toggleWall : undefined})}
                </div>
            )}
            <div className={cn("grid gap-4 w-full mt-3", charts.length > 1 && "sm:grid-cols-2")}>
                {charts.map((spec) => (
                    <LineChart key={spec.title.en} title={pick(lang, spec.title)} series={seriesOf(spec)}
                               smooth={spec.smooth} yRange={spec.yRange} xLabel={pick(lang, xLabel)}
                               marks={spec.marks?.map((m) => ({y: m.y, label: pick(lang, m.label)}))}/>
                ))}
            </div>
        </>
    )

    return (
        <div ref={box} data-lab={slug} className="my-5 rounded-[var(--radius)] border border-border bg-surface p-3 sm:p-4">
            <div className="flex flex-wrap items-center gap-1.5 text-xs">
                <button type="button" disabled={status === "loading" || status === "done" || status === "error"}
                        onClick={() => (running ? pause() : play(speed(fast)))}
                        className="btn btn-primary !py-1 !px-3 !text-xs disabled:opacity-50">
                    {running ? t("Pause", "일시정지") : status === "done" ? t("Finished", "학습 끝") : t("Train", "학습")}
                </button>
                <Button onClick={() => restart({})}>{t("restart", "처음부터")}</Button>
                <Button onClick={() => restart({seed: seed + 1})} label={t("change the random seed", "seed 바꾸기")}>
                    {`seed ${seed}`}
                </Button>
                {fps > 0 && (
                    <Button active={fast} onClick={() => {
                        setFast(!fast)
                        if (running) play(speed(!fast))
                    }}>{t("full speed", "최대 속도")}</Button>
                )}
                {last && <span className="ml-auto text-muted font-mono tabular-nums" aria-live="off">
                    {pick(lang, xLabel)} {last.t}
                </span>}
            </div>
            <div className="flex flex-wrap gap-x-4 gap-y-1.5 mt-2 text-xs">
                {controls.map((c) => (
                    <div key={c.name} className="flex flex-wrap items-center gap-1">
                        <span className="text-muted mr-0.5">{c.label ? pick(lang, c.label) : <code>{c.name}</code>}</span>
                        {c.values.map((v) => (
                            <Button key={String(v)} active={params[c.name] === v} onClick={() => setParam(c.name, v)}>
                                {typeof v === "boolean" ? (v ? "on" : "off") : String(v)}
                            </Button>
                        ))}
                    </div>
                ))}
            </div>
            {error
                ? <p className="text-sm text-center py-8" style={{color: "#f43f5e"}}>{t("The run stopped", "실행이 멈췄습니다")}: <code>{error}</code></p>
                : <CanvasFigure label={label} modal={<div>{body}</div>} bodyClassName="w-[min(86vw,900px)]">
                    <div style={{minHeight: 240}}>{body ?? <div className="grid place-items-center h-60 text-muted">…</div>}</div>
                </CanvasFigure>}
            {hint && <div className="text-xs text-muted text-center">{hint}</div>}
        </div>
    )
}

export default TrainingLab
