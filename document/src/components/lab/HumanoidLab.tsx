import {lazy, ReactNode, Suspense, useCallback, useEffect, useRef, useState} from "react"
import cn from "../../libs/cn"
import {useTr} from "../../libs/i18n"
import {SNAPSHOTS, WalkPolicy} from "../../libs/rl/algorithms/robotics/g1_walk"
import {DT, G1} from "../../libs/rl/envs/g1"
import {loadPhysics} from "../../libs/rl/envs/physics"

const RobotView = lazy(() => import("./RobotView"))

const GET_UP = 1.5           // 넘어진 뒤 다시 세우기까지의 시간(초)
const START = [0.6, 0, 0]

interface Stats {
    speed: number
    seconds: number          // 마지막으로 선 뒤 버틴 시간
    falls: number
}

// 돌고 있는 시뮬레이션. 화면을 그릴 때마다 지난 시간만큼 앞으로 나아간다.
class Walker {
    private robot = new G1()
    private policy = new WalkPolicy(-1)
    private obs = this.robot.reset()
    private behind = 0
    private down = 0
    stats: Stats = {speed: 0, seconds: 0, falls: 0}

    set command(c: number[]) {
        this.robot.command = c
    }

    set snapshot(k: number) {
        this.policy = new WalkPolicy(k)
        this.stand()
        this.stats.falls = 0
    }

    push(dx: number, dy: number) {
        this.robot.push(dx, dy)
    }

    stand() {
        this.obs = this.robot.reset()
        this.down = 0
        this.stats = {...this.stats, speed: 0, seconds: 0}
    }

    advance(elapsed: number): number[] {
        this.behind += elapsed
        while (this.behind >= DT) {
            this.behind -= DT
            // 넘어진 로봇은 정책을 끄고 잠시 그대로 둔다. 배운 적이 없는 자세다.
            const out = this.robot.step(this.down ? new Array(12).fill(0) : this.policy.act(this.obs))
            this.obs = out.obs
            if (this.down) {
                this.down += DT
                if (this.down > GET_UP) this.stand()
            } else if (out.fell) {
                this.down = DT
                this.stats = {...this.stats, falls: this.stats.falls + 1}
            } else {
                // 한 걸음 안에서 출렁이는 속도를 고르게 보여 준다.
                const speed = this.stats.speed + 0.03 * (this.robot.velocity()[0] - this.stats.speed)
                this.stats = {...this.stats, speed, seconds: this.stats.seconds + DT}
            }
        }
        return this.robot.pose()
    }

    free() {
        this.robot.free()
    }
}

const Slider = ({name, min, max, value, unit, onChange}: {
    name: string; min: number; max: number; value: number; unit: string; onChange: (v: number) => void
}) => (
    <label className="flex items-center gap-2">
        <span className="w-20 shrink-0 text-muted">{name}</span>
        <input type="range" min={min} max={max} step={0.1} value={value} className="grow min-w-0 accent-[var(--accent)]"
               onChange={(e) => onChange(Number(e.target.value))}/>
        <span className="w-20 shrink-0 text-right font-mono tabular-nums">{value.toFixed(1)} {unit}</span>
    </label>
)

const Chip = ({active, onClick, label, children}: {
    active?: boolean; onClick: () => void; label?: string; children: ReactNode
}) => (
    <button type="button" onClick={onClick} aria-pressed={active} aria-label={label} title={label}
            className={cn("px-2 py-1 rounded border font-mono tabular-nums inline-flex items-center",
                active ? "border-[var(--accent)] text-[var(--accent)] font-semibold"
                    : "border-border text-muted hover:bg-surface")}>
        {children}
    </button>
)

// 미리 학습한 정책으로 걷는 G1. 물리는 이 페이지에서 실시간으로 계산하므로 속도를 바꾸고 밀 수 있다.
const HumanoidLab = () => {
    const t = useTr()
    const box = useRef<HTMLDivElement>(null)
    const walker = useRef<Walker | null>(null)
    const [ready, setReady] = useState(false)
    const [error, setError] = useState<string | null>(null)
    const [command, setCommand] = useState(START)
    const [snapshot, setSnapshot] = useState(SNAPSHOTS.length - 1)
    const [strength, setStrength] = useState(0.6)
    const [stats, setStats] = useState<Stats>({speed: 0, seconds: 0, falls: 0})

    useEffect(() => {
        const el = box.current
        if (!el) return
        let gone = false
        const io = new IntersectionObserver(([entry]) => {
            if (!entry.isIntersecting) return
            io.disconnect()
            loadPhysics().then(() => {
                if (gone) return
                walker.current = new Walker()
                walker.current.command = START
                setReady(true)
            }).catch((e: unknown) => setError(e instanceof Error ? e.message : String(e)))
        }, {rootMargin: "200px"})
        io.observe(el)
        const id = window.setInterval(() => {
            if (walker.current) setStats(walker.current.stats)
        }, 200)
        return () => {
            gone = true
            io.disconnect()
            window.clearInterval(id)
            walker.current?.free()
            walker.current = null
        }
    }, [])

    const live = useCallback((elapsed: number) => walker.current?.advance(elapsed) ?? [], [])
    const steer = (k: number) => (v: number) => {
        const next = command.map((c, i) => (i === k ? v : c))
        setCommand(next)
        if (walker.current) walker.current.command = next
    }
    const push = (dx: number, dy: number) => walker.current?.push(dx * strength, dy * strength)

    return (
        <div ref={box} data-lab="g1_walk" className="my-5 rounded-[var(--radius)] border border-border bg-surface p-3 sm:p-4 text-xs">
            <div className="w-full max-w-[620px] mx-auto">
                {ready
                    ? <Suspense fallback={<div className="aspect-[16/10]"/>}>
                        <RobotView robot="g1" live={live} height={0.7} distance={3.2}
                                   label={t("G1 humanoid walking", "걷는 G1 휴머노이드")}/>
                    </Suspense>
                    : <div className="grid place-items-center aspect-[16/10] text-muted text-center">
                        {error ?? t("loading the simulator…", "시뮬레이터를 받는 중…")}
                    </div>}
            </div>
            <p className="m-0 my-2 text-center text-muted font-mono tabular-nums">
                {t("speed", "속도")} {stats.speed.toFixed(2)} m/s{" · "}
                {t("upright", "버틴 시간")} {stats.seconds.toFixed(0)} s{" · "}
                {t("falls", "넘어진 횟수")} {stats.falls}
            </p>
            <div className="grid gap-x-8 gap-y-3 sm:grid-cols-2">
                <div className="grid gap-1">
                    <Slider name={t("forward", "전진")} min={-0.4} max={1} value={command[0]} unit="m/s" onChange={steer(0)}/>
                    <Slider name={t("sideways", "옆걸음")} min={-0.3} max={0.3} value={command[1]} unit="m/s" onChange={steer(1)}/>
                    <Slider name={t("turn", "회전")} min={-0.8} max={0.8} value={command[2]} unit="rad/s" onChange={steer(2)}/>
                </div>
                <div className="grid gap-2 content-start">
                    <div className="flex flex-wrap items-center gap-1.5">
                        <span className="w-20 text-muted">{t("push", "밀기")}</span>
                        <Chip label={t("push to the left", "왼쪽으로 밀기")} onClick={() => push(0, 1)}>←</Chip>
                        <Chip label={t("push forward", "앞으로 밀기")} onClick={() => push(1, 0)}>↑</Chip>
                        <Chip label={t("push backward", "뒤로 밀기")} onClick={() => push(-1, 0)}>↓</Chip>
                        <Chip label={t("push to the right", "오른쪽으로 밀기")} onClick={() => push(0, -1)}>→</Chip>
                    </div>
                    <div className="flex flex-wrap items-center gap-1.5">
                        <span className="w-20 text-muted">{t("strength", "세기")}</span>
                        {[0.3, 0.6, 1, 2].map((s) => (
                            <Chip key={s} active={s === strength} onClick={() => setStrength(s)}>{s}</Chip>
                        ))}
                        <span className="text-muted">m/s</span>
                    </div>
                    <div className="flex flex-wrap items-center gap-1.5">
                        <span className="w-20 text-muted">{t("trained for", "학습량")}</span>
                        {SNAPSHOTS.map((steps, k) => (
                            <Chip key={steps} active={k === snapshot} onClick={() => {
                                setSnapshot(k)
                                if (walker.current) walker.current.snapshot = k
                            }}>{(steps / 1e6).toFixed(steps < 1e7 ? 1 : 0)}M</Chip>
                        ))}
                        <span className="text-muted">{t("steps", "스텝")}</span>
                    </div>
                </div>
            </div>
        </div>
    )
}

export default HumanoidLab
