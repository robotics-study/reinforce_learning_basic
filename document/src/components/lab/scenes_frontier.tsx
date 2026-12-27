import {ReactNode} from "react"
import {useTr} from "../../libs/i18n"
import {ROOMS} from "../../libs/rl/envs/rooms"
import {GridScene, heat, RobotGridScene} from "./scenes"

// frontier 대분류의 장면들. 색은 CSS 변수라 두 테마에 모두 맞는다.

const Caption = ({children}: {children: ReactNode}) => (
    <div className="text-xs text-muted text-center mb-1">{children}</div>
)

const TV_CELL = ROOMS.rows.join("").indexOf("T")

// 방문 횟수는 칸마다 자릿수가 달라 log로 칠한다. 그러지 않으면 출발점 근처만 보인다.
export const ExplorationScene = ({visits, bonus, path, noisyTv}: {
    visits: number[]; bonus: number[]; path: number[]; noisyTv: boolean
}) => {
    const t = useTr()
    const marks = noisyTv ? [{state: TV_CELL, color: "#f59e0b", label: "TV"}] : []
    return (
        <div className="grid sm:grid-cols-2 gap-3">
            <div>
                <Caption>{t("Visits so far (log scale), latest path", "누적 방문 횟수(log), 최근 경로")}</Caption>
                <RobotGridScene grid={ROOMS} values={visits.map((n) => Math.log1p(n))} walks={[{states: path}]} marks={marks}/>
            </div>
            <div>
                <Caption>{t("Bonus paid now for leaving each cell", "지금 칸마다 받을 수 있는 bonus")}</Caption>
                <GridScene grid={ROOMS} values={bonus} marks={marks} showNumbers={false}/>
            </div>
        </div>
    )
}

const FIXED = "#f59e0b"
const RANDOM = "var(--accent)"

// 물리 상수의 시험 범위 위에 두 정책이 버틴 스텝 수를 그린다. 색칠한 구간이 randomize한 범위다.
export const RobustnessScene = ({values, fixed, random, range, nominal, axis}: {
    values: number[]; fixed: number[]; random: number[]; range: number[]; nominal: number; axis: string
}) => {
    const t = useTr()
    // 길이와 힘은 배율이 중요하므로 log 축을 쓴다. 지연은 0이 있어 선형 축이다.
    const scale = (v: number) => (axis === "delay" ? v : Math.log(v))
    const [low, high] = [scale(values[0]), scale(values[values.length - 1])]
    const X = (v: number) => 44 + (scale(v) - low) / (high - low) * 396
    const Y = (v: number) => 24 + (1 - v / 200) * 150
    const line = (ys: number[]) => ys.map((y, i) => `${X(values[i])},${Y(y)}`).join(" ")
    const name = {
        length: t("half length of the pole (m)", "막대 길이의 절반 (m)"),
        force: t("motor force (N)", "모터의 힘 (N)"),
        delay: t("actuation delay (steps)", "actuation delay (스텝)"),
    }[axis]
    return (
        <svg viewBox="0 0 460 240" className="w-full h-auto block" role="img"
             aria-label={t("robustness curve", "robustness 곡선")}>
            {range[1] > range[0] && (
                <rect x={X(range[0])} width={X(range[1]) - X(range[0])} y={Y(200)} height={Y(0) - Y(200)}
                      fill={RANDOM} opacity="0.08"/>
            )}
            {[0, 50, 100, 150, 200].map((v) => (
                <g key={v}>
                    <line x1="44" x2="440" y1={Y(v)} y2={Y(v)} stroke="var(--border)"/>
                    <text x="38" y={Y(v) + 4} textAnchor="end" fontSize="11" fill="var(--muted)">{v}</text>
                </g>
            ))}
            <line x1={X(nominal)} x2={X(nominal)} y1={Y(200)} y2={Y(0)} stroke={FIXED} strokeDasharray="4 4"/>
            {values.map((v) => (
                <text key={v} x={X(v)} y={Y(0) + 15} textAnchor="middle" fontSize="10" fill="var(--muted)">{v}</text>
            ))}
            {([[fixed, FIXED], [random, RANDOM]] as const).map(([ys, color]) => (
                <g key={color}>
                    <polyline points={line(ys)} fill="none" stroke={color} strokeWidth="2.6" strokeLinejoin="round"/>
                    {ys.map((y, i) => <circle key={i} cx={X(values[i])} cy={Y(y)} r="3.4" fill={color}/>)}
                </g>
            ))}
            <text x="242" y="208" textAnchor="middle" fontSize="11" fill="var(--muted)">{name}</text>
            <text x="44" y="14" fontSize="11" fill="var(--muted)">{t("steps survived", "버틴 스텝 수")}</text>
            <g fontSize="11" fill="var(--text)">
                <circle cx="60" cy="226" r="4" fill={FIXED}/>
                <text x="69" y="230">{t("trained on the nominal value (dashed)", "점선의 기준값 하나로 학습")}</text>
                <circle cx="282" cy="226" r="4" fill={RANDOM}/>
                <text x="291" y="230">{t("randomized (shaded)", "색칠한 범위에서 randomize")}</text>
            </g>
        </svg>
    )
}

// 한 줄로 이어 붙인 문자열들을 다시 나눈다. -1은 빈자리다.
const split = (flat: number[], rows: number): number[][] => {
    const width = flat.length / rows
    return Array.from({length: rows}, (_, i) => flat.slice(i * width, (i + 1) * width).filter((x) => x >= 0))
}

// 언어 모델이 방금 만든 문장과 점수.
export const StringsScene = ({strings, words, colors, columns}: {
    strings: number[]
    words: string[]
    colors: Record<string, string>                       // 눈에 띄게 칠할 단어
    columns: Array<{title: string; values: number[]}>
}) => {
    const t = useTr()
    const rows = split(strings, columns[0].values.length)
    return (
        <div className="text-[0.8125rem] font-mono">
            <div className="flex gap-2 text-xs text-muted border-b border-border pb-1 font-sans">
                <span className="flex-1">{t("Strings sampled from the policy", "정책이 방금 만든 문장")}</span>
                {columns.map((c) => <span key={c.title} className="w-14 text-right">{c.title}</span>)}
            </div>
            {rows.map((row, i) => (
                <div key={i} className="flex gap-2 py-1 border-b border-border items-baseline">
                    <span className="flex-1 min-w-0">
                        {row.filter((k) => k > 0).map((k, j) => (
                            <span key={j} style={{color: colors[words[k]] ?? "var(--text)"}}>{words[k]} </span>
                        ))}
                        {row[row.length - 1] !== 0 && <span className="text-muted">…</span>}
                    </span>
                    {columns.map((c) => (
                        <span key={c.title} className="w-14 text-right tabular-nums">{c.values[i].toFixed(1)}</span>
                    ))}
                </div>
            ))}
        </div>
    )
}

// a + b 문제 100개의 정답 확률과 방금 뽑은 답. 점선 칸은 학습에 쓰지 않은 문제다.
export const AdditionScene = ({rate, heldOut, questions, strings, rewards}: {
    rate: number[]; heldOut: number[]; questions: number[]; strings: number[]; rewards: number[]
}) => {
    const t = useTr()
    const answers = split(strings, questions.length)
    return (
        <div className="grid grid-cols-[3fr_2fr] gap-4 items-center">
            <div>
                <Caption>{t("Probability of the right answer to a + b", "a + b의 정답을 낼 확률")}</Caption>
                <svg viewBox="0 0 222 222" className="w-full h-auto block" role="img"
                     aria-label={t("success rate per question", "문제별 정답률")}>
                    {Array.from({length: 10}, (_, k) => (
                        <g key={k} fontSize="9" fill="var(--muted)" textAnchor="middle">
                            <text x={30 + 20 * k} y="12">{k}</text>
                            <text x="11" y={33 + 20 * k}>{k}</text>
                        </g>
                    ))}
                    {rate.map((p, k) => (
                        <rect key={k} x={21 + 20 * (k % 10)} y={20 + 20 * Math.floor(k / 10)} width="18" height="18" rx="2"
                              fill={heat(p, 1)} stroke={heldOut[k] ? "var(--text)" : "var(--border)"}
                              strokeDasharray={heldOut[k] ? "2.5 2" : undefined}/>
                    ))}
                </svg>
            </div>
            <div className="text-[0.8125rem] font-mono">
                <Caption>{t("Sampled answers", "방금 뽑은 답")}</Caption>
                {questions.map((q, i) => (
                    <div key={i} className="flex justify-between py-0.5 border-b border-border">
                        <span>{`${Math.floor(q / 10)}+${q % 10}=${answers[i].filter((k) => k > 0)
                            .map((k) => (k <= 10 ? k - 1 : k === 11 ? "+" : "=")).join("")}`}</span>
                        <span style={{color: rewards[i] ? "#22c55e" : "#f43f5e"}}>{rewards[i]}</span>
                    </div>
                ))}
            </div>
        </div>
    )
}
