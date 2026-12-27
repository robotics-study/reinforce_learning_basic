import {ReactNode, useState} from "react"
import cn from "../../libs/cn"
import {Localized} from "../../../types/global"
import {pick, useLang, useTr} from "../../libs/i18n"
import {Frame} from "../../libs/rl/core/frame"
import {GridSpec} from "../../libs/rl/envs/gridworld"
import {SERIES_COLORS} from "./LineChart"
import {GridScene} from "./scenes"

// foundations 대분류에서만 쓰는 장면과 그림.

const soft = (color: string, pct: number) => `color-mix(in srgb, ${color} ${pct}%, var(--bg))`

const Tabs = ({labels, active, onPick, colors}: {
    labels: string[]; active: number; onPick: (i: number) => void; colors?: string[]
}) => (
    <div className="flex flex-wrap justify-center gap-1.5 mb-2 text-xs">
        {labels.map((label, i) => (
            <button key={label} type="button" aria-pressed={i === active} onClick={() => onPick(i)}
                    className={cn("px-2 py-0.5 rounded border inline-flex items-center gap-1.5",
                        i === active ? "border-[var(--accent)] text-[var(--accent)] font-semibold"
                            : "border-border text-muted hover:bg-surface")}>
                {colors && <span className="inline-block w-2 h-2 rounded-full" style={{background: colors[i]}}/>}
                {label}
            </button>
        ))}
    </div>
)

// 엔진이 배열을 늘어놓는 순서와 같아야 한다. note는 막대와 수염이 무엇인지 적는다.
export const BANDIT_AGENTS: Array<{metric: string; label: Localized; note: Localized}> = [
    {
        metric: "epsilon_greedy", label: {en: "ε-greedy", ko: "ε-greedy"},
        note: {en: "bar: sample average of the rewards", ko: "막대: 받은 보상의 평균"},
    },
    {
        metric: "optimistic", label: {en: "optimistic", ko: "optimistic"},
        note: {en: "bar: estimate, which starts at q0", ko: "막대: q0에서 시작하는 추정값"},
    },
    {
        metric: "ucb1", label: {en: "UCB", ko: "UCB"},
        note: {en: "bar: sample average, whisker: upper confidence bound", ko: "막대: 보상의 평균, 수염: upper confidence bound"},
    },
    {
        metric: "thompson", label: {en: "Thompson", ko: "Thompson"},
        note: {
            en: "bar: posterior mean, whisker: two posterior standard deviations",
            ko: "막대: posterior 평균, 수염: posterior 표준편차의 두 배",
        },
    },
    {
        metric: "gradient", label: {en: "gradient", ko: "gradient"},
        note: {en: "bar: probability of choosing the arm", ko: "막대: 그 arm을 고를 확률"},
    },
]

// agent 하나를 골라 첫 번째 실행의 arm별 상태를 본다. 고르기만 하면 되므로 다시 학습하지 않는다.
export const BanditScene = ({frame}: {frame: Frame}) => {
    const {lang} = useLang()
    const t = useTr()
    const [agent, setAgent] = useState(2)
    const {means, height, low, high, pulls} = frame.arrays
    const k = means.length
    const part = (xs: number[]) => xs.slice(agent * k, (agent + 1) * k)
    const [h, lo, hi, n] = [part(height), part(low), part(high), part(pulls)]
    const top = Math.max(1, ...h, ...hi)
    const y = (v: number) => 14 + (1 - v / top) * 140
    const w = 440 / k
    const best = means.indexOf(Math.max(...means))
    const info = BANDIT_AGENTS[agent]
    return (
        <div>
            <Tabs labels={BANDIT_AGENTS.map((a) => pick(lang, a.label))} active={agent} onPick={setAgent}
                  colors={SERIES_COLORS}/>
            <svg viewBox="0 0 460 196" className="w-full h-auto block" role="img"
                 aria-label={t("state of every arm in the first run", "첫 번째 실행의 arm별 상태")}>
                <line x1="10" x2="450" y1={y(0)} y2={y(0)} stroke="var(--border)"/>
                {means.map((m, i) => {
                    const x = 10 + (i + 0.5) * w
                    return (
                        <g key={i}>
                            <rect x={x - w * 0.32} width={w * 0.64} y={y(h[i])} height={y(0) - y(h[i])} rx="2"
                                  fill={soft(i === best ? "var(--accent)" : "var(--accent-2)", 55)}/>
                            {hi[i] > lo[i] && <path d={`M${x} ${y(lo[i])}V${y(hi[i])}M${x - 6} ${y(hi[i])}h12`}
                                                    stroke="var(--text)" strokeWidth="1.6" fill="none"/>}
                            <line x1={x - w * 0.42} x2={x + w * 0.42} y1={y(m)} y2={y(m)} stroke="#f59e0b" strokeWidth="2.2"/>
                            <text x={x} y="170" textAnchor="middle" fontSize="11" fontWeight={i === best ? 700 : 400}
                                  fill="var(--text)">{i + 1}</text>
                            <text x={x} y="186" textAnchor="middle" fontSize="10.5" fill="var(--muted)">{`×${n[i]}`}</text>
                        </g>
                    )
                })}
            </svg>
            <p className="text-xs text-muted text-center !my-1">
                {pick(lang, info.note)}, <span style={{color: "#f59e0b"}}>━</span> {t("true mean, × pulls", "실제 평균, × 당긴 횟수")}
            </p>
            <p className="text-xs text-center tabular-nums !my-1">
                {t("average regret", "평균 regret")} {frame.metrics[`regret_${info.metric}`].toFixed(1)}
                <span className="text-muted"> · {t("Lai–Robbins lower bound", "Lai–Robbins lower bound")} C ln t = {frame.metrics.lai_robbins.toFixed(1)}</span>
            </p>
        </div>
    )
}

// 계산 중인 value, 정답, 둘의 차이를 같은 격자 위에서 바꿔 본다.
export const ValueScene = ({grid, v, exact, arrows, names, onToggleWall}: {
    grid: GridSpec; v: number[]; exact: number[]; arrows: number[]; names: [string, string]
    onToggleWall?: (state: number) => void
}) => {
    const t = useTr()
    const [view, setView] = useState(0)
    const values = [v, exact, v.map((x, s) => x - exact[s])][view]
    return (
        <div>
            <Tabs labels={[...names, t("difference", "차이")]} active={view} onPick={setView}/>
            <GridScene grid={grid} values={values} policy={arrows.map((a) => (a < 0 ? null : a))}
                       onToggleWall={onToggleWall}/>
        </div>
    )
}

const Figure = ({children, caption, width}: {children: ReactNode; caption: ReactNode; width: number}) => (
    <figure className="my-5 mx-auto" style={{maxWidth: width}}>
        {children}
        <figcaption className="text-xs text-muted text-center mt-2">{caption}</figcaption>
    </figure>
)

const Head = ({id}: {id: string}) => (
    <defs>
        <marker id={id} viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0 0L8 4L0 8Z" fill="var(--muted)"/>
        </marker>
    </defs>
)

// agent와 환경이 한 스텝마다 주고받는 신호.
export const AgentLoop = () => {
    const t = useTr()
    const box = (y: number, title: string, sub: string) => (
        <g>
            <rect x="150" y={y} width="200" height="52" rx="10" fill={soft("var(--accent)", 12)} stroke="var(--accent)"/>
            <text x="250" y={y + 22} textAnchor="middle" fontSize="14" fontWeight="700" fill="var(--text)">{title}</text>
            <text x="250" y={y + 39} textAnchor="middle" fontSize="11" fill="var(--muted)">{sub}</text>
        </g>
    )
    const sub = (base: string, index: string) => <>
        <tspan fontStyle="italic">{base}</tspan><tspan fontSize="9" dy="3">{index}</tspan>
    </>
    return (
        <Figure width={500} caption={t("One time step of the interaction.", "상호작용의 한 스텝.")}>
            <svg viewBox="0 0 500 190" className="w-full h-auto block" role="img"
                 aria-label={t("agent-environment loop", "agent와 환경의 상호작용")}>
                <Head id="loop-head"/>
                {box(12, t("Agent", "Agent"), t("policy π(a | s)", "정책 π(a | s)"))}
                {box(126, t("Environment", "환경"), t("dynamics p(s′, r | s, a)", "dynamics p(s′, r | s, a)"))}
                <g fill="none" stroke="var(--muted)" strokeWidth="1.8" markerEnd="url(#loop-head)">
                    <path d="M350 38H420V152H352"/>
                    <path d="M150 142H100V46H148"/>
                    <path d="M150 162H60V28H148"/>
                </g>
                <g fontSize="13" fill="var(--text)">
                    <text x="428" y="92">{sub("A", "t")}</text>
                    <text x="428" y="108" fontSize="11" fill="var(--muted)">{t("action", "행동")}</text>
                    <text x="108" y="92">{sub("R", "t+1")}</text>
                    <text x="108" y="108" fontSize="11" fill="var(--muted)">{t("reward", "보상")}</text>
                    <text x="52" y="92" textAnchor="end">{sub("S", "t+1")}</text>
                    <text x="52" y="108" fontSize="11" textAnchor="end" fill="var(--muted)">{t("state", "상태")}</text>
                </g>
            </svg>
        </Figure>
    )
}

// 두 Bellman equation이 각각 무엇을 평균하고 무엇에서 최댓값을 고르는지 보여 주는 backup 그림.
export const BackupDiagrams = () => {
    const t = useTr()
    const tree = (x0: number, max: boolean) => {
        const actions = [-62, 0, 62]
        return (
            <g transform={`translate(${x0} 0)`}>
                <text x="0" y="16" textAnchor="middle" fontSize="13" fontWeight="700" fill="var(--text)">
                    {max ? t("optimality equation", "optimality equation") : t("expectation equation", "expectation equation")}
                </text>
                {actions.map((ax) => (
                    <g key={ax} stroke="var(--muted)" strokeWidth="1.4">
                        <line x1="0" y1="42" x2={ax} y2="96"/>
                        {[-16, 16].map((dx) => <line key={dx} x1={ax} y1="96" x2={ax + dx} y2="152"/>)}
                    </g>
                ))}
                {max && <path d="M-26 65Q0 82 26 65" fill="none" stroke="var(--accent)" strokeWidth="2.4"/>}
                <circle cx="0" cy="40" r="8" fill="var(--bg)" stroke="var(--text)" strokeWidth="1.8"/>
                {actions.map((ax) => (
                    <g key={ax}>
                        <circle cx={ax} cy="96" r="5" fill="var(--text)"/>
                        {[-16, 16].map((dx) => <circle key={dx} cx={ax + dx} cy="154" r="7" fill="var(--bg)"
                                                       stroke="var(--text)" strokeWidth="1.6"/>)}
                    </g>
                ))}
            </g>
        )
    }
    return (
        <Figure width={560} caption={t(
            "Open circles are states and filled circles are state-action pairs. Values flow from the bottom to the top. " +
            "The arc marks a maximum over actions where the other tree takes an average under the policy.",
            "빈 원은 상태, 채운 원은 상태-행동 쌍이다. 값은 아래에서 위로 전해진다. 호가 그려진 곳에서는 행동 중 최댓값을 고르고, " +
            "호가 없는 나무에서는 정책의 확률로 평균한다.")}>
            <svg viewBox="0 0 560 172" className="w-full h-auto block" role="img"
                 aria-label={t("backup diagrams", "backup 그림")}>
                {tree(130, false)}
                {tree(330, true)}
                <g fontSize="11.5" fill="var(--muted)">
                    <text x="432" y="44">{t("state s", "상태 s")}</text>
                    <text x="432" y="100">{t("action a", "행동 a")}</text>
                    <text x="432" y="158">{t("next state s′, reward r", "다음 상태 s′, 보상 r")}</text>
                </g>
            </svg>
        </Figure>
    )
}
