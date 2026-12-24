import {useEffect} from "react"
import RobotView from "../lab/RobotView"
import {useTr} from "../../libs/i18n"
import {useTraining} from "../../libs/rl/useTraining"

// 홈 화면의 배경 그림. Go2가 걷는 법을 처음부터 배운다. 화면은 4초짜리 rollout을 하나씩 보여 주므로,
// 그 사이에 정책이 몇 번만 갱신되도록 천천히 학습한다.
const HeroTraining = () => {
    const t = useTr()
    const {last, status, error, start, play} = useTraining("go2_walk")
    useEffect(() => {
        start({}, 1)
        play(2)
    }, [start, play])

    return (
        <div className="w-full max-w-[860px] mx-auto">
            {last
                ? <RobotView robot="go2" poses={last.arrays.poses} dt={0.02} speed={last.metrics.goal / 4} ambient
                             label={t("Go2 learning to walk", "걷기를 배우는 Go2")}/>
                : <div className="grid place-items-center aspect-[16/10] text-sm text-muted">
                    {error ?? t("loading the simulator…", "시뮬레이터를 받는 중…")}
                </div>}
            <p className="m-0 mt-2 text-center text-xs text-muted font-mono tabular-nums">
                {last && <>
                    {status === "done" ? t("trained", "학습 끝") : t("training", "학습 중")}
                    {" · "}{last.t.toLocaleString("en")} {t("steps", "스텝")}
                    {" · "}{last.metrics.distance.toFixed(1)} / {last.metrics.goal.toFixed(1)} m
                </>}
            </p>
        </div>
    )
}

export default HeroTraining
