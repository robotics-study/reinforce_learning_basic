import {useEffect, useState} from "react"

// 길이 n인 기록을 실시간 속도로 되풀이해 재생하는 현재 위치. 끝에서 잠깐 멈췄다 다시 시작한다.
// 재생 도중 새 기록이 와도 끊지 않고, 한 번이 끝났을 때 다음 기록으로 넘어간다.
export function usePlayback<T>(record: T, length: (r: T) => number, fps: number): {current: T; index: number} {
    const [state, setState] = useState({current: record, index: 0})
    useEffect(() => {
        const HOLD = Math.round(fps * 0.6)
        const id = window.setInterval(() => {
            setState((s) => {
                const n = length(s.current)
                return s.index < n - 1 + HOLD ? {...s, index: s.index + 1} : {current: record, index: 0}
            })
        }, 1000 / fps)
        return () => window.clearInterval(id)
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [record, fps])
    return {current: state.current, index: Math.min(state.index, Math.max(0, length(state.current) - 1))}
}
