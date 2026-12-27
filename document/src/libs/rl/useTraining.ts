import {useCallback, useEffect, useRef, useState} from "react"
import {Frame} from "./core/frame"
import {ParamValue} from "./core/params"
import {GridSpec} from "./envs/gridworld"
import type {FromWorker, ToWorker} from "./train.worker"

export type Status = "loading" | "paused" | "running" | "done" | "error"

export interface Training {
    frames: Frame[]       // 지금까지의 모든 프레임. arrays는 마지막 것에만 있다고 본다
    last: Frame | null    // arrays가 채워진 가장 최근 프레임
    grid: GridSpec | null // last를 만든 격자. 새 실행의 첫 프레임이 오기 전에는 이전 격자다
    status: Status
    error: string | null
    play: (fps: number) => void
    pause: () => void
    // 새 실행을 시작하고 첫 프레임에서 멈춘다.
    start: (overrides: Record<string, ParamValue>, seed: number, grid?: GridSpec) => void
}

// 학습 worker 하나를 화면 상태로 잇는다.
export function useTraining(slug: string): Training {
    const worker = useRef<Worker | null>(null)
    const run = useRef(0)
    const buffer = useRef<Frame[]>([])
    const [frames, setFrames] = useState<Frame[]>([])
    const asked = useRef<GridSpec | null>(null)
    const [shown, setShown] = useState<{last: Frame | null; grid: GridSpec | null}>({last: null, grid: null})
    const [status, setStatus] = useState<Status>("loading")
    const [error, setError] = useState<string | null>(null)

    useEffect(() => {
        const w = new Worker(new URL("./train.worker.ts", import.meta.url), {type: "module"})
        worker.current = w
        w.onmessage = (event: MessageEvent<FromWorker>) => {
            const msg = event.data
            if (msg.run !== run.current) return
            if (msg.type === "error") {
                setError(msg.message)
                setStatus("error")
                return
            }
            if (msg.frames.length) {
                buffer.current = buffer.current.concat(msg.frames)
                setFrames(buffer.current)
                setShown({last: msg.frames[msg.frames.length - 1], grid: asked.current})
            }
            setStatus((s) => (msg.done ? "done" : s === "loading" ? "paused" : s))
        }
        w.onerror = (event) => {
            setError(event.message)
            setStatus("error")
        }
        return () => w.terminate()
    }, [])

    const send = useCallback((msg: ToWorker) => worker.current?.postMessage(msg), [])

    const start = useCallback((overrides: Record<string, ParamValue>, seed: number, grid?: GridSpec) => {
        run.current++
        buffer.current = []
        asked.current = grid ?? null
        setFrames([])
        setError(null)
        setStatus("loading")
        send({type: "start", run: run.current, slug, overrides, seed, grid})
    }, [send, slug])

    const play = useCallback((fps: number) => {
        setStatus("running")
        send({type: "play", fps})
    }, [send])

    const pause = useCallback(() => {
        setStatus((s) => (s === "running" ? "paused" : s))
        send({type: "pause"})
    }, [send])

    return {frames, ...shown, status, error, play, pause, start}
}
