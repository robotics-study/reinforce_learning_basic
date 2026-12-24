import {Algorithm, Frame} from "./core/frame"
import {ParamValue, resolve} from "./core/params"
import {Rng} from "./core/rng"
import {GridSpec} from "./envs/gridworld"
import {configOf, loadAlgorithm} from "./registry"

// 학습은 화면과 다른 thread에서 돈다. 신경망을 갱신하는 동안에도 페이지가 멈추지 않는다.
export type ToWorker =
    | {type: "start"; run: number; slug: string; overrides: Record<string, ParamValue>; seed: number; grid?: GridSpec}
    | {type: "play"; fps: number}     // fps가 0이면 속도를 제한하지 않는다
    | {type: "pause"}

export type FromWorker =
    | {type: "frames"; run: number; frames: Frame[]; done: boolean}
    | {type: "error"; run: number; message: string}

const post = (msg: FromWorker) => postMessage(msg)

let it: Generator<Frame, void, void> | null = null
let run = 0
let fps = 0
let playing = false
let timer: ReturnType<typeof setTimeout> | undefined

// 이만큼 계산할 때마다 화면에 보낸다(ms).
const SLICE = 50

function advance(limit: number): boolean {
    if (!it) return true
    const frames: Frame[] = []
    const until = performance.now() + SLICE
    let done = false
    while (frames.length < limit && performance.now() < until) {
        const next = it.next()
        if (next.done) {
            done = true
            break
        }
        // 장면은 마지막 프레임만 그리므로 앞 프레임의 배열은 보내지 않는다.
        if (frames.length) frames[frames.length - 1] = {...frames[frames.length - 1], arrays: {}}
        frames.push(next.value)
    }
    post({type: "frames", run, frames, done})
    return done
}

function loop() {
    if (!playing) return
    const started = performance.now()
    const interval = fps > 0 ? Math.max(1000 / fps, SLICE) : 0
    const done = guarded(() => advance(fps > 0 ? Math.max(1, Math.round(fps * interval / 1000)) : Infinity))
    if (done) {
        playing = false
        return
    }
    timer = setTimeout(loop, Math.max(0, interval - (performance.now() - started)))
}

// 엔진이 던진 오류는 삼키지 않고 화면에 알린다. 실행은 거기서 끝난다.
function guarded(step: () => boolean): boolean {
    try {
        return step()
    } catch (e) {
        post({type: "error", run, message: e instanceof Error ? e.message : String(e)})
        return true
    }
}

addEventListener("message", async (event: MessageEvent<ToWorker>) => {
    const msg = event.data
    if (msg.type === "pause") {
        playing = false
        clearTimeout(timer)
    } else if (msg.type === "play") {
        fps = msg.fps
        clearTimeout(timer)
        playing = true
        if (it) loop()
    } else {
        playing = false
        clearTimeout(timer)
        run = msg.run
        it?.return()                  // 물리 엔진의 메모리처럼 직접 돌려줘야 하는 것을 정리한다
        it = null
        const mine = run
        let algorithm: Algorithm
        try {
            algorithm = await loadAlgorithm(msg.slug)
        } catch (e) {
            post({type: "error", run: mine, message: e instanceof Error ? e.message : String(e)})
            return
        }
        if (mine !== run) return      // 불러오는 사이에 다시 시작했다
        guarded(() => {
            it = algorithm({
                params: resolve(configOf(msg.slug), msg.overrides), rng: new Rng(msg.seed), grid: msg.grid,
            })
            return advance(1)         // 첫 장면을 바로 보여 준다
        })
        if (playing) loop()
    }
})
