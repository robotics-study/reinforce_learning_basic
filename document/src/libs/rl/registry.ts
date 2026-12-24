import {Algorithm} from "./core/frame"
import {AlgoConfig} from "./core/params"

// 알고리즘 모듈과 config를 파일 경로로 찾는다. algorithms/<section>/<slug>.ts를 만들고
// configs/<section>/<slug>.json을 두면 등록이 끝난다.
// prepare가 있으면 첫 실행 전에 기다린다. 물리 엔진처럼 비동기로 받아야 하는 것이 있을 때 쓴다.
const modules = import.meta.glob<{run: Algorithm; prepare?: () => Promise<void>}>(["./algorithms/*/*.ts", "!**/common.ts"])
const configs = import.meta.glob<AlgoConfig>("../../../../configs/*/*.json", {eager: true, import: "default"})

export const loadAlgorithm = async (slug: string): Promise<Algorithm> => {
    const key = Object.keys(modules).find((path) => path.endsWith(`/${slug}.ts`))
    if (!key) throw new Error(`no engine for ${slug}`)
    const module = await modules[key]()
    await module.prepare?.()
    return module.run
}

export const configOf = (slug: string): AlgoConfig => {
    const key = Object.keys(configs).find((path) => path.endsWith(`/${slug}.json`))
    if (!key) throw new Error(`no config for ${slug}`)
    return configs[key]
}
