import {lazy, Suspense, useEffect, useRef, useState} from "react"
import {useTr} from "../../libs/i18n"
import {SceneProps} from "./TrainingLab"

// three.js는 3D 장면이 있는 페이지에서만 받는다.
const RobotView = lazy(() => import("./RobotView"))

// 지금까지 받은 주행을 모두 간직해, 학습 초반의 걸음을 다시 볼 수 있게 한다.
export const WalkScene = ({frame, frames, params}: SceneProps) => {
    const t = useTr()
    const kept = useRef(new Map<number, number[]>())
    const [chosen, setChosen] = useState<number | null>(null)      // null이면 가장 최근 주행
    if (frames.length <= 1) kept.current.clear()
    kept.current.set(frame.t, frame.arrays.poses)
    useEffect(() => {
        if (frames.length <= 1) setChosen(null)
    }, [frames.length])

    const times = [...kept.current.keys()]
    const index = chosen === null ? times.length - 1 : Math.min(chosen, times.length - 1)
    const at = times[index]
    const shown = frames.find((f) => f.t === at) ?? frame
    return (
        <div>
            <Suspense fallback={<div className="grid place-items-center aspect-[16/10] text-muted">…</div>}>
                <RobotView robot="go2" poses={kept.current.get(at) ?? frame.arrays.poses} dt={0.02}
                           speed={Number(params.command)} label={t("Go2 walking in the simulator", "시뮬레이터에서 걷는 Go2")}/>
            </Suspense>
            <label className="flex items-center gap-2 mt-2 text-xs text-muted">
                <span className="shrink-0">{t("steps trained", "학습 스텝")}</span>
                <input type="range" min={0} max={Math.max(times.length - 1, 1)} value={index} disabled={times.length < 2}
                       className="grow accent-[var(--accent)]"
                       onChange={(e) => {
                           const k = Number(e.target.value)
                           setChosen(k === times.length - 1 ? null : k)
                       }}/>
                <span className="font-mono tabular-nums w-16 text-right shrink-0">{at.toLocaleString("en")}</span>
            </label>
            <p className="text-xs text-center text-muted mt-1 font-mono tabular-nums">
                {t("walked", "걸은 거리")} {shown.metrics.distance.toFixed(2)} m / {shown.metrics.goal.toFixed(1)} m
                {" · "}{t("upright for", "버틴 시간")} {shown.metrics.seconds.toFixed(1)} s
            </p>
        </div>
    )
}
