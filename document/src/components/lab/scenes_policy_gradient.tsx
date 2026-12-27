import {useState} from "react"
import {useTr} from "../../libs/i18n"
import CanvasFigure from "../CanvasFigure"

// policy gradient 페이지의 정적 그림과 작은 조작 그림. 학습 엔진과는 무관하고 식의 모양만 보여 준다.

const LAMBDAS = [0, 0.5, 0.9, 0.95, 1]
const TERMS = 20
const GAMMA = 0.99

// GAE가 k스텝 뒤의 TD error에 주는 가중치 (gamma * lambda)^k.
export const GaeWeights = () => {
    const t = useTr()
    const [lam, setLam] = useState(0.95)
    const w = 430 / TERMS
    return (
        <CanvasFigure label={t("Weight of each TD error in GAE", "GAE에서 TD error마다 붙는 가중치")}>
            <div className="w-full max-w-[520px] mx-auto">
                <div className="flex flex-wrap items-center justify-center gap-1.5 text-xs mb-2">
                    <span className="text-muted mr-1">λ</span>
                    {LAMBDAS.map((v) => (
                        <button key={v} type="button" onClick={() => setLam(v)} aria-pressed={v === lam}
                                className={`px-2 py-0.5 rounded border font-mono tabular-nums ${v === lam
                                    ? "border-[var(--accent)] text-[var(--accent)] font-semibold"
                                    : "border-border text-muted hover:bg-surface"}`}>
                            {v}
                        </button>
                    ))}
                </div>
                <svg viewBox="0 0 480 190" className="w-full h-auto block" role="img"
                     aria-label={t("bar chart of the GAE weights", "GAE 가중치 막대그래프")}>
                    {[0, 0.5, 1].map((v) => (
                        <g key={v}>
                            <line x1="36" x2="470" y1={150 - 135 * v} y2={150 - 135 * v} stroke="var(--border)"/>
                            <text x="30" y={153.5 - 135 * v} textAnchor="end" fontSize="10.5" fill="var(--muted)">{v}</text>
                        </g>
                    ))}
                    {Array.from({length: TERMS}, (_, k) => {
                        const h = 135 * (GAMMA * lam) ** k
                        return (
                            <g key={k}>
                                <rect x={38 + k * w + 2} y={150 - h} width={w - 4} height={h} rx="2" fill="var(--accent)"/>
                                {k % 5 === 0 && <text x={38 + (k + 0.5) * w} y="165" textAnchor="middle" fontSize="10.5"
                                                     fill="var(--muted)">{k}</text>}
                            </g>
                        )
                    })}
                    <text x="253" y="184" textAnchor="middle" fontSize="11" fill="var(--muted)">
                        {t("steps after the action (γ = 0.99)", "행동 뒤로 지난 스텝 수 (γ = 0.99)")}
                    </text>
                </svg>
            </div>
        </CanvasFigure>
    )
}

const EPS = 0.2

// probability ratio r에 대한 PPO의 objective. 왼쪽은 advantage가 양수, 오른쪽은 음수인 sample이다.
export const ClipFigure = () => {
    const t = useTr()
    const panel = (sign: 1 | -1) => {
        const x = (r: number) => 24 + (r - 0.4) / 1.2 * 192
        const y = (v: number) => (sign > 0 ? 148 - v / 1.6 * 120 : 28 - v / 1.6 * 120)
        const points = (f: (r: number) => number) => Array.from({length: 61}, (_, i) => {
            const r = 0.4 + i * 0.02
            return `${x(r).toFixed(1)},${y(f(r)).toFixed(1)}`
        }).join(" ")
        const clipped = (r: number) => Math.min(sign * r, sign * Math.min(Math.max(r, 1 - EPS), 1 + EPS))
        return (
            <svg viewBox="0 0 236 196" className="w-full h-auto block" role="img"
                 aria-label={sign > 0 ? t("objective for a positive advantage", "advantage가 양수일 때의 objective")
                     : t("objective for a negative advantage", "advantage가 음수일 때의 objective")}>
                <rect x={x(1 - EPS)} y="20" width={x(1 + EPS) - x(1 - EPS)} height="136" fill="var(--surface-2)"/>
                <line x1="20" x2="222" y1={y(0)} y2={y(0)} stroke="var(--border)" strokeWidth="1.5"/>
                <polyline points={points((r) => sign * r)} fill="none" stroke="var(--muted)" strokeWidth="1.8"
                          strokeDasharray="5 4"/>
                <polyline points={points(clipped)} fill="none" stroke="var(--accent)" strokeWidth="2.6"/>
                <circle cx={x(1)} cy={y(sign)} r="4" fill="#f59e0b"/>
                {[1 - EPS, 1, 1 + EPS].map((r) => (
                    <text key={r} x={x(r)} y="172" textAnchor="middle" fontSize="11" fill="var(--muted)">
                        {r === 1 ? "1" : r < 1 ? "1−ε" : "1+ε"}
                    </text>
                ))}
                <text x="120" y="190" textAnchor="middle" fontSize="11.5" fill="var(--text)">
                    {sign > 0 ? "Â > 0" : "Â < 0"}
                </text>
            </svg>
        )
    }
    const key = (color: string, label: string, dashed = false) => (
        <span className="inline-flex items-center gap-1.5">
            <svg width="20" height="6" aria-hidden="true">
                <line x1="0" y1="3" x2="20" y2="3" stroke={color} strokeWidth="2.4" strokeDasharray={dashed ? "5 3" : undefined}/>
            </svg>
            {label}
        </span>
    )
    return (
        <CanvasFigure label={t("Clipped objective of one sample against the probability ratio",
            "probability ratio에 따른 sample 하나의 objective")}>
            <div className="w-full max-w-[560px] mx-auto">
                <div className="grid grid-cols-2 gap-3">{panel(1)}{panel(-1)}</div>
                <div className="flex flex-wrap justify-center gap-x-4 gap-y-1 text-xs text-muted mt-1">
                    {key("var(--accent)", t("clipped", "clipping 적용"))}
                    {key("var(--muted)", t("not clipped", "clipping 없음"), true)}
                    <span className="inline-flex items-center gap-1.5">
                        <span className="inline-block w-2 h-2 rounded-full" style={{background: "#f59e0b"}}/>
                        {t("start of the update", "갱신을 시작하는 점")}
                    </span>
                </div>
            </div>
        </CanvasFigure>
    )
}
