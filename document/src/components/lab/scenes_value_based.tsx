import {PointerEvent, useMemo, useState} from "react"
import cn from "../../libs/cn"
import {useTr} from "../../libs/i18n"
import {MountainCar} from "../../libs/rl/envs/mountain_car"
import {NarrowGap} from "../../libs/rl/envs/narrow_gap"
import {heat} from "./scenes"
import {usePlayback} from "./usePlayback"

// deep value method 페이지의 장면과 그림. 색은 CSS 변수라 두 테마에 자동으로 맞는다.

const tint = (color: string, pct: number) => `color-mix(in srgb, ${color} ${pct}%, var(--bg))`
const pairs = (r: number[]) => r.length / 2
const toPoints = (xy: number[], X: (x: number) => number, Y: (y: number) => number) =>
    Array.from({length: pairs(xy)}, (_, i) => `${X(xy[2 * i]).toFixed(1)},${Y(xy[2 * i + 1]).toFixed(1)}`).join(" ")

// 언덕 위의 차(왼쪽)와, 위치-속도 평면에 그린 남은 비용의 추정과 trajectory(오른쪽).
// path: [위치, 속도]의 나열. cost: 속도 행 x 위치 열의 정사각 격자.
export const MountainCarScene = ({cost, path}: {cost: number[]; path: number[]}) => {
    const t = useTr()
    const {current, index} = usePlayback(path, pairs, 60)
    const [pos, vel] = [current[2 * index] ?? -0.5, current[2 * index + 1] ?? 0]
    const {X_MIN, X_GOAL, V_MAX} = MountainCar
    const X = (x: number) => 14 + (x - X_MIN) / (X_GOAL - X_MIN) * 200
    const height = (x: number) => 150 - 45 * (Math.sin(3 * x) + 1)
    const track = Array.from({length: 61}, (_, i) => X_MIN + (X_GOAL - X_MIN) * i / 60)
    const slope = Math.atan2(-45 * 3 * Math.cos(3 * pos) * (X_GOAL - X_MIN) / 200, 1) * 180 / Math.PI
    const n = Math.round(Math.sqrt(cost.length))
    const top = Math.max(1e-9, ...cost)
    const PX = (x: number) => 254 + (x - X_MIN) / (X_GOAL - X_MIN) * 196
    const PY = (v: number) => 172 - (v + V_MAX) / (2 * V_MAX) * 160
    return (
        <svg viewBox="0 0 460 200" className="w-full h-auto block" role="img" aria-label="mountain car">
            <polyline points={track.map((x) => `${X(x)},${height(x)}`).join(" ")} fill="none" stroke="var(--muted)" strokeWidth="2.5"/>
            <path d={`M${X(X_GOAL)} ${height(X_GOAL)}v-26l12 6l-12 6`} fill="#22c55e" stroke="#22c55e" strokeWidth="1.5"/>
            <g transform={`translate(${X(Math.min(pos, X_GOAL))} ${height(pos)}) rotate(${slope})`}>
                <rect x="-11" y="-14" width="22" height="9" rx="3" fill="var(--accent)"/>
                <circle cx="-6" cy="-4" r="3.6" fill="var(--text)"/>
                <circle cx="6" cy="-4" r="3.6" fill="var(--text)"/>
            </g>
            <text x="14" y="192" fontSize="11" fill="var(--muted)">{`${index} / ${pairs(current) - 1}`}</text>
            {cost.map((c, i) => (
                <rect key={i} x={254 + (i % n) * 196 / n} y={12 + (n - 1 - Math.floor(i / n)) * 160 / n}
                      width={196 / n + 0.4} height={160 / n + 0.4} fill={heat(c, top)}/>
            ))}
            <polyline points={toPoints(current, PX, PY)} fill="none" stroke="var(--accent)" strokeWidth="1.6" strokeLinejoin="round"/>
            <circle cx={PX(pos)} cy={PY(vel)} r="4.5" fill="var(--accent)" stroke="var(--bg)" strokeWidth="1.5"/>
            <text x="352" y="190" textAnchor="middle" fontSize="11" fill="var(--muted)">{t("position", "위치")}</text>
            <text x="244" y="92" textAnchor="middle" fontSize="11" fill="var(--muted)" transform="rotate(-90 244 92)">{t("velocity", "속도")}</text>
        </svg>
    )
}

const short = (v: number) => (Math.abs(v) >= 1e4 ? v.toExponential(1).replace("e+", "e") : v.toFixed(2))

// Baird의 반례. 위 여섯 상태와 아래 한 상태의 현재 추정값, 공유하는 가중치.
export const BairdScene = ({values, weights}: {values: number[]; weights: number[]}) => {
    const t = useTr()
    const scale = Math.max(...values.map(Math.abs))
    const at = (i: number): [number, number] => (i < 6 ? [48 + i * 73, 36] : [230, 128])
    return (
        <svg viewBox="0 0 460 212" className="w-full h-auto block" role="img" aria-label="Baird's counterexample">
            <defs>
                <marker id="baird-tip" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="6" markerHeight="6" orient="auto">
                    <path d="M0 0L8 4L0 8z" fill="var(--muted)"/>
                </marker>
            </defs>
            {[0, 1, 2, 3, 4, 5].map((i) => {
                const [x, y] = at(i)
                const len = Math.hypot(230 - x, 128 - y)
                const [ux, uy] = [(230 - x) / len, (128 - y) / len]
                return <line key={i} x1={x + ux * 27} y1={y + uy * 27} x2={230 - ux * 29} y2={128 - uy * 29}
                             stroke="var(--muted)" strokeWidth="1.3" markerEnd="url(#baird-tip)"/>
            })}
            <path d="M252 144c34 18 34 -46 4 -26" fill="none" stroke="var(--muted)" strokeWidth="1.3" markerEnd="url(#baird-tip)"/>
            {values.map((v, i) => {
                const [x, y] = at(i)
                return (
                    <g key={i}>
                        <circle cx={x} cy={y} r="26" fill={heat(v, scale)} stroke="var(--border)"/>
                        <text x={x} y={y - 7} textAnchor="middle" fontSize="9.5" fill="var(--muted)">{`v(${i + 1})`}</text>
                        <text x={x} y={y + 8} textAnchor="middle" fontSize="11" fontWeight="600" fill="var(--text)">{short(v)}</text>
                    </g>
                )
            })}
            <text x="14" y="176" fontSize="10.5" fill="var(--muted)">{t("weights", "가중치")}</text>
            {weights.map((w, i) => (
                <g key={i}>
                    <rect x={14 + i * 54} y="182" width="50" height="22" rx="4" fill={tint("var(--accent)", 12)} stroke="var(--border)"/>
                    <text x={39 + i * 54} y="197" textAnchor="middle" fontSize="10.5" fill="var(--text)">{short(w)}</text>
                </g>
            ))}
        </svg>
    )
}

// 두 구덩이 사이의 틈과 greedy 정책의 trajectory 여러 개. sizes는 trajectory마다 숫자가 몇 개인지 알려 준다.
export const NarrowGapScene = ({paths, sizes}: {paths: number[]; sizes: number[]}) => {
    const k = 46
    const X = (x: number) => x * k
    const Y = (y: number) => (NarrowGap.HEIGHT - y) * k
    const [w, h] = [NarrowGap.WIDTH * k, NarrowGap.HEIGHT * k]
    const trails = useMemo(() => {
        let from = 0
        return sizes.map((n) => {
            from += n
            return paths.slice(from - n, from)
        })
    }, [paths, sizes])
    const [sx, sy] = NarrowGap.START
    const [gx, gy] = NarrowGap.GOAL
    return (
        <svg viewBox={`-2 -2 ${w + 4} ${h + 4}`} className="w-full h-auto block mx-auto" style={{maxWidth: 420}} role="img"
             aria-label="narrow gap between two pits">
            <rect width={w} height={h} fill="var(--bg)" stroke="var(--border)" strokeWidth="2"/>
            {NarrowGap.PITS.map(([x0, y0, x1, y1]) => (
                <rect key={y0} x={X(x0)} y={Y(y1)} width={X(x1 - x0)} height={(y1 - y0) * k} rx="4"
                      fill={tint("#f43f5e", 38)} stroke="#f43f5e"/>
            ))}
            <circle cx={X(gx)} cy={Y(gy)} r={NarrowGap.GOAL_RADIUS * k} fill={tint("#22c55e", 40)} stroke="#22c55e"/>
            {trails.map((tr, i) => {
                const [x, y] = tr.slice(-2)
                const fell = NarrowGap.PITS.some(([x0, y0, x1, y1]) => x0 <= x && x <= x1 && y0 <= y && y <= y1)
                return (
                    <g key={i} opacity="0.75">
                        <polyline points={toPoints(tr, X, Y)} fill="none" strokeWidth="2" strokeLinejoin="round"
                                  stroke={fell ? "#f43f5e" : "var(--accent)"}/>
                        <circle cx={X(x)} cy={Y(y)} r="4" fill={fell ? "#f43f5e" : "var(--accent)"}/>
                    </g>
                )
            })}
            <circle cx={X(sx)} cy={Y(sy)} r="7" fill="var(--text)"/>
        </svg>
    )
}

// 출발 상태의 return 분포. 위쪽은 신경망이 예측한 quantile, 아래쪽은 실제로 굴려 얻은 return이다.
export const ReturnDistribution = ({quantiles, returns}: {quantiles: number[]; returns: number[]}) => {
    const t = useTr()
    const [low, bins] = [-45, 45]
    const X = (g: number) => 12 + (g - low) / bins * 436
    const share = (xs: number[]) => {
        const out = new Array<number>(bins).fill(0)
        for (const x of xs) out[Math.min(bins - 1, Math.max(0, Math.floor(x - low)))] += 1 / xs.length
        return out
    }
    const [up, down] = [share(quantiles), share(returns)]
    const unit = 62 / Math.max(...up, ...down)
    const mean = (xs: number[]) => xs.reduce((s, x) => s + x, 0) / xs.length
    const bar = 436 / bins
    return (
        <svg viewBox="0 0 460 172" className="w-full h-auto block" role="img" aria-label="return distribution">
            {up.map((v, i) => <rect key={i} x={X(low + i) + 0.5} width={bar - 1} y={78 - v * unit} height={v * unit} fill="var(--accent)"/>)}
            {down.map((v, i) => <rect key={i} x={X(low + i) + 0.5} width={bar - 1} y={80} height={v * unit} fill="var(--accent-2)"/>)}
            <line x1="12" x2="448" y1="79" y2="79" stroke="var(--border)"/>
            <line x1={X(Math.max(low, mean(quantiles)))} x2={X(Math.max(low, mean(quantiles)))} y1="14" y2="78" stroke="var(--text)" strokeDasharray="3 3"/>
            <line x1={X(Math.max(low, mean(returns)))} x2={X(Math.max(low, mean(returns)))} y1="80" y2="144" stroke="var(--text)" strokeDasharray="3 3"/>
            <text x="12" y="22" fontSize="11" fill="var(--accent)">{t("learned quantiles", "학습한 quantile")}</text>
            <text x="12" y="140" fontSize="11" fill="var(--accent-2)">{t("returns of real episodes", "실제 episode의 return")}</text>
            {[-40, -30, -20, -10, 0].map((g) => (
                <text key={g} x={X(g)} y="164" textAnchor="middle" fontSize="10.5" fill="var(--muted)">{g}</text>
            ))}
        </svg>
    )
}

type FeatureKind = "table" | "tiles1" | "tiles8" | "rbf"
const CELLS = 96

// 상태 하나의 value를 고쳤을 때 이웃 상태가 얼마나 따라 움직이는지 보여 준다. 누른 자리에
// semi-gradient 갱신을 한 번 한다. target은 누른 높이다.
export const GeneralizationFigure = () => {
    const t = useTr()
    const [kind, setKind] = useState<FeatureKind>("tiles8")
    const [clicks, setClicks] = useState<Array<[number, number]>>([[0.3, 0.8]])
    const features = useMemo(() => Array.from({length: CELLS}, (_, s) => {
        const x = s / CELLS
        if (kind === "table") return Array.from({length: CELLS}, (_, i) => (i === s ? 1 : 0))
        if (kind === "rbf") {
            const g = Array.from({length: 13}, (_, i) => Math.exp(-(((x - i / 12) / 0.08) ** 2) / 2))
            return g
        }
        const tilings = kind === "tiles1" ? 1 : 8
        return Array.from({length: tilings * 7}, (_, i) =>
            (Math.floor(x * 6 + Math.floor(i / 7) / tilings) === i % 7 ? 1 : 0))
    }), [kind])
    const values = useMemo(() => {
        const w = features[0].map(() => 0)
        const dot = (a: number[], b: number[]) => a.reduce((sum, v, i) => sum + v * b[i], 0)
        for (const [x, target] of clicks) {
            const f = features[Math.min(CELLS - 1, Math.floor(x * CELLS))]
            const step = 0.8 * (target - dot(f, w)) / dot(f, f)
            f.forEach((v, i) => {
                w[i] += step * v
            })
        }
        return features.map((f) => dot(f, w))
    }, [features, clicks])
    const X = (x: number) => 20 + x * 420
    const Y = (v: number) => 150 - v * 125
    const add = (e: PointerEvent<SVGSVGElement>) => {
        const box = e.currentTarget.getBoundingClientRect()
        const x = ((e.clientX - box.left) / box.width * 460 - 20) / 420
        const v = (150 - (e.clientY - box.top) / box.height * 175) / 125
        if (x >= 0 && x < 1) setClicks([...clicks, [x, Math.min(1, Math.max(0, v))]])
    }
    const kinds: Array<[FeatureKind, string]> = [
        ["table", t("table", "표")], ["tiles1", t("1 tiling", "tiling 1개")],
        ["tiles8", t("8 tilings", "tiling 8개")], ["rbf", "RBF"],
    ]
    const button = "px-2 py-0.5 rounded border font-mono"
    return (
        <figure className="my-5 rounded-[var(--radius)] border border-border bg-surface p-3 sm:p-4">
            <div className="flex flex-wrap items-center gap-1.5 text-xs">
                {kinds.map(([k, label]) => (
                    <button key={k} type="button" aria-pressed={k === kind} onClick={() => setKind(k)}
                            className={cn(button, k === kind ? "border-[var(--accent)] text-[var(--accent)] font-semibold"
                                : "border-border text-muted")}>{label}</button>
                ))}
                <button type="button" className={cn(button, "border-border text-muted ml-auto")} onClick={() => setClicks([])}>
                    {t("clear", "지우기")}
                </button>
            </div>
            <svg viewBox="0 0 460 175" className="w-full h-auto block mt-2 cursor-crosshair" onPointerDown={add} role="img"
                 aria-label={t("effect of one update on other states", "갱신 한 번이 다른 상태에 끼치는 영향")}>
                <line x1="20" x2="440" y1="150" y2="150" stroke="var(--border)"/>
                {values.map((v, s) => (
                    <rect key={s} x={X(s / CELLS)} width={420 / CELLS - 0.6} y={Math.min(Y(v), 150)}
                          height={Math.abs(Y(v) - 150)} fill="var(--accent-2)" opacity="0.7"/>
                ))}
                {clicks.map(([x, v], i) => (
                    <circle key={i} cx={X(x)} cy={Y(v)} r="4.5" fill={i === clicks.length - 1 ? "var(--accent)" : "none"}
                            stroke="var(--accent)" strokeWidth="1.5"/>
                ))}
                <text x="230" y="168" textAnchor="middle" fontSize="11" fill="var(--muted)">{t("state", "상태")}</text>
            </svg>
            <figcaption className="text-xs text-muted text-center">
                {t("Click to give a state a target value. The bars are the estimates after one update per click.",
                    "그래프를 누르면 그 상태에 target이 주어진다. 막대는 누를 때마다 한 번씩 갱신한 뒤의 추정값이다.")}
            </figcaption>
        </figure>
    )
}

// 표현 가능한 함수의 평면 위에서 본 true value, projection, TD fixed point.
export const ProjectionFigure = () => {
    const t = useTr()
    const dot = (x: number, y: number, color: string) => <circle cx={x} cy={y} r="4.5" fill={color}/>
    return (
        <figure className="my-5">
            <svg viewBox="0 0 460 210" className="w-full h-auto block mx-auto" style={{maxWidth: 560}} role="img"
                 aria-label={t("projection onto the representable functions", "표현 가능한 함수로의 projection")}>
                <defs>
                    <marker id="proj-tip" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="6" markerHeight="6" orient="auto">
                        <path d="M0 0L8 4L0 8z" fill="var(--muted)"/>
                    </marker>
                </defs>
                <path d="M20 190L110 110H445L355 190z" fill={tint("var(--accent-2)", 10)} stroke="var(--border)"/>
                <text x="34" y="184" fontSize="11" fill="var(--muted)">{t("values Xw that the features can represent", "feature로 나타낼 수 있는 value Xw")}</text>
                <g stroke="var(--muted)" strokeWidth="1.4" fill="none">
                    <line x1="345" y1="26" x2="345" y2="134" strokeDasharray="4 4" markerEnd="url(#proj-tip)"/>
                    <line x1="170" y1="150" x2="222" y2="56" markerEnd="url(#proj-tip)"/>
                    <line x1="224" y1="56" x2="224" y2="137" strokeDasharray="4 4" markerEnd="url(#proj-tip)"/>
                    <line x1="279" y1="142" x2="279" y2="78" markerEnd="url(#proj-tip)"/>
                </g>
                {dot(345, 22, "#22c55e")}{dot(345, 140, "#f59e0b")}{dot(170, 152, "var(--text)")}
                {dot(224, 52, "var(--text)")}{dot(224, 143, "var(--text)")}{dot(279, 146, "var(--accent)")}{dot(279, 73, "var(--text)")}
                <g fontSize="12" fill="var(--text)">
                    <text x="354" y="26">{t("true value v", "true value v")}</text>
                    <text x="354" y="144">{t("projection Πv", "projection Πv")}</text>
                    <text x="128" y="148">{t("current v̂", "현재 v̂")}</text>
                    <text x="196" y="44">Tv̂</text>
                    <text x="204" y="162">ΠTv̂</text>
                    <text x="288" y="72">Tv_TD</text>
                    <text x="262" y="166" fill="var(--accent)">{t("TD fixed point", "TD fixed point")}</text>
                </g>
            </svg>
            <figcaption className="text-xs text-muted text-center">
                {t("T leaves the plane and Π brings the result back. At the TD fixed point the two moves cancel.",
                    "T를 적용하면 평면을 벗어나고 Π가 다시 평면으로 내린다. TD fixed point에서는 두 이동을 거치면 제자리로 돌아온다.")}
            </figcaption>
        </figure>
    )
}
