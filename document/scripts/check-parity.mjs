// 브라우저 엔진이 python과 같은 결과를 내는지 확인한다. tools/export_golden.py가 쓴
// scripts/golden/<slug>.json의 실행을 그대로 되풀이해 모든 숫자를 비교한다.
//   node scripts/check-parity.mjs [slug ...]
import {existsSync, mkdtempSync, readdirSync, readFileSync, rmSync} from "node:fs"
import {dirname, join} from "node:path"
import {fileURLToPath, pathToFileURL} from "node:url"
import {build} from "esbuild"

const here = dirname(fileURLToPath(import.meta.url))
const root = join(here, "../..")
const lib = join(here, "../src/libs/rl")
// 행렬곱의 덧셈 순서와 초월함수의 마지막 비트는 numpy와 다를 수 있다.
const TOL = 1e-6

const engines = []
for (const section of readdirSync(join(root, "configs"))) {
    if (section === "envs") continue
    for (const f of readdirSync(join(root, "configs", section))) {
        engines.push({slug: f.replace(".json", ""), section})
    }
}
const only = process.argv.slice(2)
const picked = engines.filter((e) => !only.length || only.includes(e.slug))
const problems = []
const ready = picked.filter(({slug, section}) => {
    const missing = [join(lib, "algorithms", section, `${slug}.ts`), join(here, "golden", `${slug}.json`)]
        .filter((f) => !existsSync(f))
    missing.forEach((f) => problems.push(`${slug}: missing ${f.slice(root.length + 1)}`))
    return !missing.length
})

const entry = `
export {Rng} from "${lib}/core/rng.ts"
export {resolve} from "${lib}/core/params.ts"
${ready.map((e) => `import * as ${e.slug} from "${lib}/algorithms/${e.section}/${e.slug}.ts"`).join("\n")}
export const engines = {${ready.map((e) => e.slug).join(", ")}}
`
// 묶지 않고 남겨 둔 물리 엔진을 찾을 수 있도록 node_modules 안에 쓴다.
const dir = mkdtempSync(join(here, "../node_modules/.rl-parity-"))
const outfile = join(dir, "engine.mjs")
await build({
    stdin: {contents: entry, resolveDir: here, loader: "ts"}, bundle: true, format: "esm",
    platform: "node", outfile, logLevel: "error", external: ["@mujoco/mujoco"],
    plugins: [{
        name: "raw",
        setup(b) {
            b.onResolve({filter: /\?raw$/}, (a) => ({path: join(a.resolveDir, a.path.slice(0, -4)), namespace: "raw"}))
            b.onLoad({filter: /.*/, namespace: "raw"}, (a) => ({contents: readFileSync(a.path, "utf8"), loader: "text"}))
        },
    }],
})
const {Rng, resolve, engines: runs} = await import(pathToFileURL(outfile))
rmSync(dir, {recursive: true})

const compare = (where, a, b) => {
    if (typeof a !== "number" || typeof b !== "number") return `${where}: ${a} vs ${b}`
    return Math.abs(a - b) <= TOL * Math.max(1, Math.abs(a)) ? null : `${where}: python ${a}, browser ${b}`
}

for (const {slug, section} of ready) {
    const golden = JSON.parse(readFileSync(join(here, "golden", `${slug}.json`), "utf8"))
    const config = JSON.parse(readFileSync(join(root, "configs", section, `${slug}.json`), "utf8"))
    const started = performance.now()
    await runs[slug].prepare?.()
    const it = runs[slug].run({params: resolve(config, golden.overrides), rng: new Rng(golden.seed)})
    let bad = null
    for (const [k, want] of golden.frames.entries()) {
        const {value: got} = it.next()
        if (!got) {
            bad = `frame ${k}: browser run ended early`
            break
        }
        bad = compare(`frame ${k} t`, want.t, got.t)
        for (const part of ["metrics", "arrays"]) {
            const keys = new Set([...Object.keys(want[part]), ...Object.keys(got[part])])
            for (const key of keys) {
                const [a, b] = [want[part][key], got[part][key]].map((v) => (typeof v === "number" ? [v] : v))
                if (!a || !b || a.length !== b.length) bad ??= `frame ${k} ${part}.${key}: length ${a?.length} vs ${b?.length}`
                else for (let i = 0; i < a.length && !bad; i++) bad = compare(`frame ${k} ${part}.${key}[${i}]`, a[i], b[i])
            }
        }
        if (bad) break
    }
    if (bad) problems.push(`${slug}: ${bad}`)
    console.log(`${bad ? "FAIL" : "ok  "} ${slug} (${golden.frames.length} frames, ${(performance.now() - started).toFixed(0)} ms)`)
}
problems.forEach((p) => console.log(p))
console.log(problems.length ? `${problems.length} problem(s)` : `all ${ready.length} engines match python`)
process.exit(problems.length ? 1 : 0)
