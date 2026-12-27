import {ReactNode} from "react"
import {useTr} from "../../libs/i18n"
import {CROSSING} from "../../libs/rl/algorithms/offline/common"
import {Pillar} from "../../libs/rl/envs/pillar"
import {BarScene, GridScene, PointNavScene, RobotGridScene, Trail} from "./scenes"
import {SceneProps} from "./TrainingLab"

// 고정된 데이터에서 배우는 방법들의 장면.

const FAILED = "#f43f5e"

// 길이가 제각각인 trajectory를 하나로 이은 배열을 다시 나눈다.
const unpack = (flat: number[], lengths: number[]): number[][] => {
    let at = 0
    return lengths.map((n) => flat.slice(at, at += n))
}

const Legend = ({items}: {items: Array<{color: string; label: string; faint?: boolean}>}) => (
    <div className="flex flex-wrap justify-center gap-x-4 gap-y-0.5 mt-1.5 text-xs text-muted">
        {items.map((it) => (
            <span key={it.label} className="inline-flex items-center gap-1.5">
                <svg width="16" height="6" aria-hidden="true">
                    <line x1="0" x2="16" y1="3" y2="3" stroke={it.color} strokeWidth="2.4" opacity={it.faint ? 0.45 : 1}/>
                </svg>
                {it.label}
            </span>
        ))}
    </div>
)

const MAX_TESTS = 12

const testTrails = (arrays: Record<string, number[]>): Trail[] =>
    unpack(arrays.trails, arrays.lengths).slice(0, MAX_TESTS).map((points, i) => ({
        points, color: arrays.success[i] ? "var(--accent)" : FAILED, opacity: 0.75,
    }))

// Behavior cloning과 DAgger: 방금 데이터에 더한 trajectory와 evaluation rollout.
export const ImitationScene = ({frame}: SceneProps) => {
    const t = useTr()
    return (
        <div>
            <PointNavScene trails={[
                {points: frame.arrays.demo, color: "#f59e0b", dashed: true}, ...testTrails(frame.arrays),
            ]}/>
            <Legend items={[
                {color: "var(--accent)", label: t("evaluation rollout that arrived", "도착한 evaluation rollout")},
                {color: FAILED, label: t("collision or timeout", "충돌 또는 시간 초과")},
                {color: "#f59e0b", label: t("latest trajectory added to the data", "방금 데이터에 더한 trajectory")},
            ]}/>
        </div>
    )
}

// CQL: 고정된 기록과 배운 정책의 evaluation rollout.
export const LoggedTrajectoriesScene = ({frame}: SceneProps) => {
    const t = useTr()
    const logged = unpack(frame.arrays.logged, frame.arrays.logged_lengths)
        .slice(0, 40).map((points): Trail => ({points, color: "var(--muted)", opacity: 0.22}))
    return (
        <div>
            <PointNavScene trails={[...logged, ...testTrails(frame.arrays)]}/>
            <Legend items={[
                {color: "var(--muted)", faint: true, label: t("logged trajectories", "기록된 trajectory")},
                {color: "var(--accent)", label: t("learned policy, arrived", "배운 정책, 도착")},
                {color: FAILED, label: t("learned policy, failed", "배운 정책, 실패")},
            ]}/>
        </div>
    )
}

export const CrossingValueScene = ({frame}: SceneProps) => (
    <RobotGridScene grid={CROSSING} values={frame.arrays.values} walks={[{states: frame.arrays.path}]}/>
)

const Panel = ({title, children}: {title: string; children: ReactNode}) => (
    <figure className="m-0 min-w-0">
        {children}
        <figcaption className="text-xs text-muted text-center mt-1">{title}</figcaption>
    </figure>
)

// Decision Transformer: 요청한 return마다 실제로 걸은 길과, 마지막 결정에서의 attention.
export const RequestedReturnScene = ({frame}: SceneProps) => {
    const t = useTr()
    const asked: Array<[string, number]> = [["short", -13], ["long", -19], ["dead", -41]]
    const attention = frame.arrays.attention_long
    return (
        <div className="flex flex-col gap-3">
            <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                {asked.map(([name, target]) => (
                    <Panel key={name} title={t(
                        `asked ${target}, got ${frame.metrics[`return_${name}`]}`,
                        `요청 ${target}, 실제 ${frame.metrics[`return_${name}`]}`)}>
                        <GridScene grid={CROSSING} path={frame.arrays[`path_${name}`]}/>
                    </Panel>
                ))}
            </div>
            <Panel title={t("attention of the last state token (request −19)", "마지막 상태 token의 attention (요청 −19)")}>
                <BarScene values={attention} labels={attention.map((_, i) => ["R", "s", "a"][i % 3])} range={[0, 1]}/>
            </Panel>
        </div>
    )
}

const K = 40

const PillarFloor = ({children, label}: {children: ReactNode; label: string}) => {
    const [ox, oy, rad] = Pillar.OBSTACLE
    return (
        <svg viewBox={`-2 -2 ${Pillar.LENGTH * K + 4} ${Pillar.WIDTH * K + 4}`} className="w-full h-auto block" role="img"
             aria-label={label}>
            <rect width={Pillar.LENGTH * K} height={Pillar.WIDTH * K} fill="var(--bg)" stroke="var(--border)" strokeWidth="2"/>
            <circle cx={ox * K} cy={(Pillar.WIDTH - oy) * K} r={rad * K} fill="var(--muted)" opacity="0.45"/>
            <circle cx={Pillar.GOAL[0] * K} cy={(Pillar.WIDTH - Pillar.GOAL[1]) * K} r={Pillar.GOAL_RADIUS * K}
                    fill="#22c55e" fillOpacity="0.3" stroke="#22c55e"/>
            {children}
        </svg>
    )
}

const line = (points: number[]): string => Array.from({length: points.length / 2},
    (_, i) => `${(points[2 * i] * K).toFixed(1)},${((Pillar.WIDTH - points[2 * i + 1]) * K).toFixed(1)}`).join(" ")

// 속도 명령 묶음을 출발점에서 이어 붙여 위치로 바꾼다.
const integrate = (sequence: number[]): number[] => {
    const out = [...Pillar.START] as number[]
    for (let i = 0; i < sequence.length; i += 2) {
        out.push(out[i] + Pillar.SPEED * sequence[i], out[i + 1] + Pillar.SPEED * sequence[i + 1])
    }
    return out
}

const SAMPLES = 12     // 엔진이 noise 단계마다 내보내는 sample 수
const PANELS = 5

// Diffusion Policy: evaluation rollout과, 출발점에서 뽑은 action sequence의 noise가 걷히는 과정.
export const DenoisingScene = ({frame, params}: SceneProps) => {
    const t = useTr()
    const {trails, lengths, success, demos, demo_lengths: demoLengths, denoise} = frame.arrays
    const size = 2 * Number(params.horizon)
    const count = denoise.length / (SAMPLES * size)
    const shown = count === 1 ? [0] : Array.from({length: PANELS}, (_, i) => Math.round(i * (count - 1) / (PANELS - 1)))
    return (
        <div>
            <PillarFloor label="pillar corridor">
                {unpack(demos, demoLengths).slice(0, 30).map((p, i) => (
                    <polyline key={`d${i}`} points={line(p)} fill="none" stroke="var(--muted)" strokeWidth="1.2" opacity="0.25"/>
                ))}
                {unpack(trails, lengths).map((p, i) => (
                    <polyline key={i} points={line(p)} fill="none" stroke={success[i] ? "var(--accent)" : FAILED}
                              strokeWidth="2.2" strokeLinejoin="round" opacity="0.75"/>
                ))}
            </PillarFloor>
            <Legend items={[
                {color: "var(--muted)", faint: true, label: t("demonstrations", "demonstration")},
                {color: "var(--accent)", label: t("policy, arrived", "정책, 도착")},
                {color: FAILED, label: t("policy, collision or timeout", "정책, 충돌 또는 시간 초과")},
            ]}/>
            <div className="grid gap-1.5 mt-3" style={{gridTemplateColumns: `repeat(${Math.max(3, shown.length)}, minmax(0, 1fr))`}}>
                {shown.map((h) => (
                    <Panel key={h} title={count === 1 ? t("predicted action sequence", "예측한 action sequence") : `k = ${count - 1 - h}`}>
                        <PillarFloor label={`denoising step ${h}`}>
                            {Array.from({length: SAMPLES}, (_, s) => {
                                const at = (h * SAMPLES + s) * size
                                return <polyline key={s} points={line(integrate(denoise.slice(at, at + size)))} fill="none"
                                                 stroke="var(--accent-2)" strokeWidth="4" strokeLinejoin="round" opacity="0.7"/>
                            })}
                        </PillarFloor>
                    </Panel>
                ))}
            </div>
        </div>
    )
}
