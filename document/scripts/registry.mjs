// 빌드 스크립트가 쓰는 사이트 목차. src/pages/registry.ts를 그대로 묶어 읽으므로 화면과
// 어긋나지 않는다. 본문(.tsx)은 lazy import라 불러오지 않고 외부 모듈로 남긴다.
import {mkdtempSync, rmSync} from "node:fs"
import {join} from "node:path"
import {dirname} from "node:path"
import {fileURLToPath, pathToFileURL} from "node:url"
import {build} from "esbuild"

export const root = join(dirname(fileURLToPath(import.meta.url)), "..")
export const ORIGIN = "https://robotics-study.github.io"
export const BASE = "/reinforce_learning_basic/"
export const SITE = "RL · Study"

export const loadRegistry = async () => {
    // node_modules 안에 두어야 react를 찾을 수 있다.
    const dir = mkdtempSync(join(root, "node_modules/.registry-"))
    try {
        const outfile = join(dir, "registry.mjs")
        await build({
            entryPoints: [join(root, "src/pages/registry.ts")], outfile, bundle: true, format: "esm",
            platform: "node", packages: "external", logLevel: "error",
            plugins: [{
                name: "skip-page-bodies",
                setup: (b) => b.onResolve({filter: /^\.\//}, (args) =>
                    args.kind === "dynamic-import" ? {path: args.path, external: true} : undefined),
            }],
        })
        const {SECTIONS, ALGORITHMS} = await import(pathToFileURL(outfile))
        return {
            sections: SECTIONS.filter((s) => s.contents),
            algorithms: ALGORITHMS.filter((a) => a.contents),
        }
    } finally {
        rmSync(dir, {recursive: true})
    }
}
