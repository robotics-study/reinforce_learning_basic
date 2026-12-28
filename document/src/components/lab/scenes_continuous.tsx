import {Pendulum} from "../../libs/rl/envs/control"
import {MAP_ANGLES, MAP_SPEEDS} from "../../libs/rl/algorithms/continuous/common"
import {useTr} from "../../libs/i18n"
import {heat, PendulumScene, PointNavScene} from "./scenes"

const W = 260
const H = 176
const LEFT = 30
const TOP = 8
const MAX_SPEED = 8       // rad/s. 환경이 각속도를 이 범위로 자른다
const DT = 0.05

const X = (th: number) => LEFT + (th + Math.PI) / (2 * Math.PI) * W
const Y = (w: number) => TOP + (1 - (w + MAX_SPEED) / (2 * MAX_SPEED)) * H
const wrap = (th: number) => th - 2 * Math.PI * Math.floor(th / (2 * Math.PI) + 0.5)

// (각도, 각속도) 평면에서 정책이 내는 토크를 색으로, 진자가 지나간 길을 선으로 그린다.
const PolicyMap = ({policy, poses}: {policy: number[]; poses: number[]}) => {
    const t = useTr()
    const [cw, ch] = [W / MAP_ANGLES, H / MAP_SPEEDS]
    // poses에는 각속도가 없다. 환경이 th += w * DT로 적분하므로 각도의 차이로 정확히 되찾는다.
    const path: string[] = []
    let last = Number.NaN
    for (let k = 1; 2 * k < poses.length; k++) {
        const th = wrap(poses[2 * k])
        const w = (poses[2 * k] - poses[2 * k - 2]) / DT
        // 각도가 -180도와 180도 사이를 넘어가면 선을 끊는다.
        path.push(`${Math.abs(th - last) < Math.PI ? "L" : "M"}${X(th).toFixed(1)} ${Y(w).toFixed(1)}`)
        last = th
    }
    return (
        <svg viewBox="0 0 300 222" className="w-full h-auto block" role="img" aria-label={t("action of the policy in each state", "상태별 정책의 행동")}>
            {policy.map((a, i) => (
                <rect key={i} x={LEFT + (i % MAP_ANGLES) * cw} y={TOP + (MAP_SPEEDS - 1 - Math.floor(i / MAP_ANGLES)) * ch}
                      width={cw + 0.4} height={ch + 0.4} fill={heat(a, 1)}/>
            ))}
            <path d={path.join("")} fill="none" stroke="var(--text)" strokeWidth="1.6" strokeLinejoin="round"/>
            <circle cx={X(0)} cy={Y(0)} r="5" fill="none" stroke="var(--text)" strokeWidth="1.5"/>
            <rect x={LEFT} y={TOP} width={W} height={H} fill="none" stroke="var(--border)"/>
            {[-180, -90, 0, 90, 180].map((d) => (
                <text key={d} x={X(d * Math.PI / 180)} y={TOP + H + 13} textAnchor="middle" fontSize="10"
                      fill="var(--muted)">{`${d}°`}</text>
            ))}
            {[-MAX_SPEED, 0, MAX_SPEED].map((w) => (
                <text key={w} x={LEFT - 5} y={Y(w) + 3.5} textAnchor="end" fontSize="10" fill="var(--muted)">{w}</text>
            ))}
            <text x={LEFT + W / 2} y="218" textAnchor="middle" fontSize="10.5" fill="var(--muted)">
                {t("angle, 0° upright (vertical axis: rad/s)", "각도, 0°가 위쪽 (세로축은 rad/s)")}
            </text>
        </svg>
    )
}

export const SwingUpScene = ({poses, policy}: {poses: number[]; policy: number[]}) => {
    const t = useTr()
    return (
        <div>
            <div className="grid sm:grid-cols-[2fr_3fr] items-center gap-3">
                <PendulumScene poses={poses}/>
                <PolicyMap policy={policy} poses={poses}/>
            </div>
            <div className="flex flex-wrap justify-center gap-x-4 text-xs text-muted">
                {[-1, 1].map((sign) => (
                    <span key={sign} className="inline-flex items-center gap-1">
                        <svg width="12" height="12" aria-hidden="true"><rect width="12" height="12" rx="2" fill={heat(sign, 1)}/></svg>
                        {`${t("torque", "토크")} ${sign > 0 ? "+" : "−"}${Pendulum.MAX_TORQUE} N·m`}
                    </span>
                ))}
            </div>
        </div>
    )
}

// 굵은 선은 평균 행동으로 네 곳에서 출발한 경로, 옅은 선은 한 곳에서 행동을 뽑아 가며 달린 여섯 번의 경로.
export const NavFanScene = ({arrays}: {arrays: Record<string, number[]>}) => {
    const pick = (prefix: string) => Object.keys(arrays).filter((k) => k.startsWith(prefix)).map((k) => arrays[k])
    return (
        <PointNavScene trails={[
            ...pick("sample").map((points) => ({points, color: "#f59e0b", opacity: 0.45})),
            ...pick("mean").map((points) => ({points})),
        ]}/>
    )
}
