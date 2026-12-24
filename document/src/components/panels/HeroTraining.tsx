import {useEffect} from "react"
import {GridScene} from "../lab/scenes"
import {loadGrid} from "../../libs/rl/envs/gridworld"
import {useTraining} from "../../libs/rl/useTraining"

const GRID = loadGrid("maze")
const OPTIONS = {grid: "maze", gamma: 0.98, alpha: 0.4, episodes: 220}

// 홈 화면의 배경 그림. Q-learning이 미로를 처음부터 배우고, 다 배우면 새 seed로 다시 시작한다.
const HeroTraining = () => {
    const {last, status, start, play} = useTraining("q_learning")
    const still = window.matchMedia("(prefers-reduced-motion: reduce)").matches

    useEffect(() => {
        start(OPTIONS, 1)
        play(still ? 0 : 14)
    }, [start, play, still])

    useEffect(() => {
        if (status !== "done" || still) return
        const id = window.setTimeout(() => {
            start(OPTIONS, Math.floor(Math.random() * 1e6))
            play(14)
        }, 2500)
        return () => window.clearTimeout(id)
    }, [status, start, play, still])

    return (
        <div className="w-full max-w-[520px] mx-auto" style={{aspectRatio: "354 / 310"}}>
            {last && <GridScene grid={GRID} q={last.arrays.q} path={last.arrays.path}/>}
        </div>
    )
}

export default HeroTraining
