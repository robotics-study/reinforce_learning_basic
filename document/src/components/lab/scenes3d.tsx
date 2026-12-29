import {useRef} from "react"
import * as THREE from "three"
import {useTr} from "../../libs/i18n"
import {CartPole, Pendulum, PointNav} from "../../libs/rl/envs/control"
import {GridSpec} from "../../libs/rl/envs/gridworld"
import {PathWalk, StrideRobot} from "../../libs/strideRobot"
import {heat, mix} from "./scenes"
import StageBox from "./StageBox"
import {Stage, useStage} from "./useStage"

// 학습 환경의 3D 장면들. 값은 모두 알고리즘이 보낸 Frame에서 온다.

type Point = [number, number]

const solid = (color: THREE.ColorRepresentation, roughness = 0.5) =>
    new THREE.MeshStandardMaterial({color, roughness, metalness: 0.15})

const shadowed = (geometry: THREE.BufferGeometry, material: THREE.Material): THREE.Mesh => {
    const mesh = new THREE.Mesh(geometry, material)
    mesh.castShadow = true
    mesh.receiveShadow = true
    return mesh
}

const shadowFloor = (size: number, z = 0): THREE.Mesh => {
    const floor = new THREE.Mesh(new THREE.PlaneGeometry(size, size), new THREE.ShadowMaterial({opacity: 0.25}))
    floor.position.z = z
    floor.receiveShadow = true
    return floor
}

const FOV = 34

// 가로 w, 세로 h인 바닥이 화면에 꽉 차도록 비스듬히 내려다보는 카메라의 위치. aspect는 화면의 가로세로비다.
const overlook = (w: number, h: number, aspect: number): [number, number, number] => {
    const [side, back, up] = [-0.06, -0.6, 0.8]
    const view = 2 * Math.tan(FOV / 2 * Math.PI / 180)
    const d = 1.12 * Math.max(w / (view * aspect), h * up / view) + 0.3 * h
    return [side * d, back * d, up * d]
}

// 바닥에 눕힌 띠. WebGL의 선은 굵기가 1픽셀이라 두께가 있는 도형으로 그린다.
const ribbon = (points: Point[], width: number, z: number, material: THREE.Material): THREE.Mesh => {
    const at: number[] = []
    const quad = (a: Point, b: Point, c: Point, d: Point) =>
        [a, b, c, a, c, d].forEach(([x, y]) => at.push(x, y, 0))
    const w = width / 2
    points.forEach(([x, y], i) => {
        const next = points[i + 1]
        // 꺾이는 곳의 틈을 메우는 마름모.
        quad([x - w, y], [x, y - w], [x + w, y], [x, y + w])
        if (!next) return
        const [dx, dy] = [next[0] - x, next[1] - y]
        const n = Math.hypot(dx, dy)
        if (!n) return
        const [px, py] = [-dy / n * w, dx / n * w]
        quad([x - px, y - py], [next[0] - px, next[1] - py], [next[0] + px, next[1] + py], [x + px, y + py])
    })
    const geometry = new THREE.BufferGeometry()
    geometry.setAttribute("position", new THREE.Float32BufferAttribute(at, 3))
    const mesh = new THREE.Mesh(geometry, material)
    mesh.position.z = z
    return mesh
}

const discard = (group: THREE.Group) => {
    for (const child of [...group.children]) {
        if (child instanceof THREE.Mesh) {
            child.geometry.dispose()
            child.material.dispose()
        }
        group.remove(child)
    }
}

// 두 값씩 묶인 기록을 실제 속도로 되풀이한다. 새 기록은 지금 재생이 끝난 뒤에 넘어간다.
const useRecord = (poses: number[], fps: number) => {
    const next = useRef(poses)
    next.current = poses
    const now = useRef({poses, time: 0})
    return (elapsed: number, still: boolean): [number, number] => {
        const s = now.current
        s.time += elapsed
        const over = s.time > (s.poses.length / 2 - 1) / fps + 0.6
        if (still ? s.poses !== next.current : over) now.current = {poses: next.current, time: 0}
        const {poses: p, time} = now.current
        const last = p.length / 2 - 1
        const k = 2 * (still ? last : Math.min(last, Math.floor(time * fps)))
        return [p[k] ?? 0, p[k + 1] ?? 0]
    }
}

// poses: [카트 위치, 막대 각도]의 나열. 방금 끝난 episode를 실제 속도(50 fps)로 보여 준다.
export const CartPole3D = ({poses}: {poses: number[]}) => {
    const t = useTr()
    const record = useRecord(poses, 50)
    const {box, error, move} = useStage({
        from: [0.95, -5.2, 1.3], target: [0, 0, 0.65], shadow: 3, fov: 32,
    }, ({scene, color, onTheme}) => {
        const limit = CartPole.X_LIMIT
        const rail = shadowed(new THREE.BoxGeometry(2 * limit + 0.7, 0.09, 0.05), solid(0x94a3b8))
        rail.position.z = 0.16
        const stops = [-1, 1].map((k) => {
            const stop = shadowed(new THREE.BoxGeometry(0.06, 0.34, 0.3), solid(0xf43f5e))
            stop.position.set(k * (limit + 0.28), 0, 0.15)
            return stop
        })
        const cart = new THREE.Group()
        const paint = solid(0x6366f1)
        const base = shadowed(new THREE.BoxGeometry(0.5, 0.34, 0.16), paint)
        base.position.z = 0.28
        const wheels = [-0.16, 0.16].flatMap((x) => [-0.19, 0.19].map((y) => {
            const wheel = shadowed(new THREE.CylinderGeometry(0.07, 0.07, 0.04, 24), solid(0x1e293b))
            wheel.position.set(x, y, 0.2)
            return wheel
        }))
        const axle = shadowed(new THREE.CylinderGeometry(0.05, 0.05, 0.4, 24), solid(0x1e293b))
        axle.position.z = 0.36
        const pole = new THREE.Group()
        const accent = solid(0x06b6d4)
        const rod = shadowed(new THREE.CylinderGeometry(0.035, 0.035, 1, 20), accent)
        rod.rotation.x = Math.PI / 2
        rod.position.z = 0.5
        const tip = shadowed(new THREE.SphereGeometry(0.075, 24, 16), accent)
        tip.position.z = 1
        pole.add(rod, tip)
        pole.position.z = 0.36
        cart.add(base, axle, pole, ...wheels)
        scene.add(rail, ...stops, cart, shadowFloor(30))
        onTheme(() => {
            paint.color.copy(color("var(--accent)"))
            accent.color.copy(color("var(--accent-2)"))
        })
        return (elapsed, still) => {
            const [x, angle] = record(elapsed, still)
            cart.position.x = x
            pole.rotation.y = angle
        }
    }, [])
    return <StageBox box={box} error={error} move={move} label={t("cart-pole", "막대를 세우는 카트")} shape="aspect-[2/1]"/>
}

// poses: [각도, 토크]의 나열 (20 fps). 각도 0이 위쪽이다. 화살표 고리는 토크의 방향과 크기다.
export const Pendulum3D = ({poses}: {poses: number[]}) => {
    const t = useTr()
    const record = useRecord(poses, 20)
    const {box, error, move} = useStage({
        from: [1.5, -4.6, 0.7], target: [0, 0, 1.25], shadow: 2, fov: 34,
    }, ({scene, color, onTheme}) => {
        const stand = shadowed(new THREE.BoxGeometry(0.16, 0.16, 1.25), solid(0x94a3b8))
        stand.position.set(0, 0.24, 0.625)
        const foot = shadowed(new THREE.BoxGeometry(0.7, 0.6, 0.06), solid(0x94a3b8))
        foot.position.set(0, 0.24, 0.03)
        const motor = shadowed(new THREE.CylinderGeometry(0.17, 0.17, 0.4, 32), solid(0x1e293b))
        motor.position.set(0, 0.14, 1.25)
        const arm = new THREE.Group()
        const paint = solid(0x6366f1)
        const link = shadowed(new THREE.BoxGeometry(0.12, 0.07, 1), paint)
        link.position.z = 0.5
        const tip = shadowed(new THREE.CylinderGeometry(0.1, 0.1, 0.12, 24), paint)
        tip.position.z = 1
        arm.add(link, tip)
        arm.position.set(0, -0.12, 1.25)
        const amber = new THREE.MeshBasicMaterial({color: 0xf59e0b})
        const arc = new THREE.Mesh(new THREE.BufferGeometry(), amber)
        const head = new THREE.Mesh(new THREE.ConeGeometry(0.06, 0.14, 16), amber)
        const torque = new THREE.Group()
        torque.position.set(0, -0.2, 1.25)
        torque.visible = false
        torque.add(arc, head)
        scene.add(stand, foot, motor, arm, torque, shadowFloor(30))
        onTheme(() => paint.color.copy(color("var(--accent)")))
        let drawn = NaN
        return (elapsed, still) => {
            const [angle, u] = record(elapsed, still)
            arm.rotation.y = angle
            const sweep = Math.round(u / Pendulum.MAX_TORQUE * 40) / 40 * 1.9
            torque.visible = Math.abs(sweep) > 0.08
            if (sweep === drawn || !torque.visible) return
            drawn = sweep
            // 위쪽에서 시작해 도는 방향으로 그린 고리.
            const r = 0.42
            const at = (a: number) => new THREE.Vector3(r * Math.sin(a), 0, r * Math.cos(a))
            const points = Array.from({length: 17}, (_, i) => at(sweep * i / 16))
            arc.geometry.dispose()
            arc.geometry = new THREE.TubeGeometry(new THREE.CatmullRomCurve3(points), 24, 0.022, 8)
            head.position.copy(at(sweep))
            head.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0),
                new THREE.Vector3(Math.cos(sweep), 0, -Math.sin(sweep)).multiplyScalar(Math.sign(sweep)))
        }
    }, [])
    return (
        <div className="w-full mx-auto" style={{maxWidth: 340}}>
            <StageBox box={box} error={error} move={move} label={t("pendulum", "진자")} shape="aspect-square"/>
        </div>
    )
}

// Go2를 불러와 경로를 되풀이해 걷게 한다. pick은 한 번 다 걸을 때마다 다음 경로를 준다.
// 움직임을 줄여 달라고 설정한 독자에게는 출발점에 선 모습만 보여 준다.
const walkAlong = ({scene, load}: Stage, speed: number, pick: () => Point[]) => {
    let robot: StrideRobot | null = null
    let walk: PathWalk | null = null
    load(StrideRobot.load(), (loaded) => {
        robot = loaded
        scene.add(robot.group)
    })
    return (elapsed: number, still: boolean) => {
        if (!robot) return
        if (!walk) {
            const points = pick()
            robot.group.visible = points.length > 0
            if (!points.length) return
            walk = new PathWalk(points, speed)
        }
        if (walk.advance(still ? 0 : elapsed, robot)) walk = null
    }
}

export interface Trail {
    points: number[]            // x, y가 번갈아 나온다 (m)
    color?: string
    opacity?: number
    dashed?: boolean
}

const unzip = (flat: number[]): Point[] =>
    Array.from({length: flat.length / 2}, (_, i) => [flat[2 * i], flat[2 * i + 1]])

const outline = (side: number): Point[] => [[0, 0], [side, 0], [side, side], [0, side], [0, 0]]

// 장애물 사이의 여러 trajectory. Go2는 눈에 띄게 그린 trajectory를 차례로 하나씩 걷는다.
export const PointNav3D = ({trails}: {trails: Trail[]}) => {
    const t = useTr()
    const next = useRef(trails)
    next.current = trails
    const side = PointNav.SIZE
    const {box, error, move} = useStage({
        from: overlook(side, side, 5 / 4), target: [side / 2, side / 2, 0], shadow: 0.75 * side, fov: FOV,
    }, (stage) => {
        const {scene, color, onTheme} = stage
        const ground = new THREE.MeshBasicMaterial()
        const floor = new THREE.Mesh(new THREE.PlaneGeometry(side, side), ground)
        floor.position.set(side / 2, side / 2, -0.01)
        const edge = new THREE.MeshBasicMaterial()
        const stone = solid(0x94a3b8, 0.8)
        for (const [x, y, r] of PointNav.OBSTACLES) {
            const post = shadowed(new THREE.CylinderGeometry(r, r, 0.6, 40), stone)
            post.rotation.x = Math.PI / 2
            post.position.set(x, y, 0.3)
            scene.add(post)
        }
        const goal = new THREE.Mesh(new THREE.CircleGeometry(PointNav.GOAL_RADIUS, 40),
            new THREE.MeshBasicMaterial({color: 0x22c55e, transparent: true, opacity: 0.55}))
        goal.position.set(PointNav.GOAL[0], PointNav.GOAL[1], 0.004)
        const lines = new THREE.Group()
        scene.add(floor, ribbon(outline(side), 0.06, 0.002, edge), goal, lines, shadowFloor(3 * side, 0.001))
        let shown: Trail[] | null = null
        const paint = () => {
            shown = next.current
            discard(lines)
            shown.forEach(({points, color: css = "var(--accent)", opacity = 1, dashed}, i) => {
                if (points.length < 4) return
                // 투명하게 그리면 띠가 겹친 곳만 진해진다. 바닥색과 섞은 불투명한 색을 쓴다.
                const material = new THREE.MeshBasicMaterial({color: color(mix(css, 100 * opacity))})
                const all = unzip(points)
                // 점선은 토막을 하나씩 건너뛰어 그린다.
                const parts = dashed ? all.flatMap((p, k) => (k % 2 || !all[k + 1] ? [] : [[p, all[k + 1]]])) : [all]
                for (const part of parts) lines.add(ribbon(part, 0.07, 0.006 + 0.0006 * i, material))
            })
        }
        onTheme(() => {
            ground.color.copy(color("var(--bg)"))
            edge.color.copy(color("var(--border)"))
            paint()
        })
        let turn = 0
        const walk = walkAlong(stage, 1.6, () => {
            const strong = next.current.filter((tr) => tr.points.length >= 4 && (tr.opacity ?? 1) > 0.5 && !tr.dashed)
            return strong.length ? unzip(strong[turn++ % strong.length].points) : []
        })
        return (elapsed, still) => {
            if (shown !== next.current) paint()
            walk(elapsed, still)
        }
    }, [])
    return <StageBox box={box} error={error} move={move} label={t("robot navigation", "로봇 navigation")} shape="aspect-[5/4]"/>
}

export interface GridWalk {
    states: number[]
    color?: string
}

export interface Grid3DProps {
    grid: GridSpec
    values?: number[]                  // 상태마다 하나
    q?: number[]                       // 상태 x 행동. 있으면 칸을 네 삼각형으로 나눈다
    walks?: GridWalk[]                 // 경로마다 Go2 한 대가 걷는다
    marks?: Array<{state: number; color: string}>
    onToggleWall?: (state: number) => void
}

const TILE = 0.9                       // 칸 하나의 크기(m). Go2의 길이가 0.7 m다
const WALL = 0.45
const LANE = 0.16                      // 겹치는 경로를 나란히 놓는 간격(m)

// 칸의 색이 value를 나타내는 격자. 벽은 상자이고, 로봇은 주어진 경로를 걷는다.
export const Grid3D = (props: Grid3DProps) => {
    const t = useTr()
    const next = useRef(props)
    next.current = props
    const {grid, walks = [], onToggleWall} = props
    const [w, h] = [grid.rows[0].length, grid.rows.length]
    const span = Math.max(w, h) * TILE
    const wide = w > 1.8 * h
    const at = (s: number, shift = 0): Point =>
        [(s % w + 0.5) * TILE + shift, (h - Math.floor(s / w) - 0.5) * TILE + shift]
    const lane = ({states}: GridWalk, i: number, n: number) => states.map((s) => at(s, (i - (n - 1) / 2) * LANE))

    const {box, error, move} = useStage({
        from: overlook(w * TILE, h * TILE, wide ? 2.4 : 4 / 3), target: [w * TILE / 2, h * TILE / 2, 0],
        shadow: 0.75 * span, fov: FOV,
    }, (stage) => {
        const {scene, color, camera, canvas, onTheme} = stage
        const tiles = new THREE.BufferGeometry()
        const corners: number[] = []
        for (let s = 0; s < w * h; s++) {
            const [cx, cy] = at(s)
            const r = 0.485 * TILE
            const ring: Point[] = [[-r, r], [r, r], [r, -r], [-r, -r]]
            // 위, 오른쪽, 아래, 왼쪽 순서. 행동 번호와 같다.
            for (let a = 0; a < 4; a++) {
                const [p, o] = [ring[(a + 1) % 4], ring[a]]
                corners.push(cx, cy, 0, cx + p[0], cy + p[1], 0, cx + o[0], cy + o[1], 0)
            }
        }
        tiles.setAttribute("position", new THREE.Float32BufferAttribute(corners, 3))
        tiles.setAttribute("color", new THREE.Float32BufferAttribute(new Float32Array(corners.length), 3))
        const floor = new THREE.Mesh(tiles, new THREE.MeshBasicMaterial({vertexColors: true}))
        const under = new THREE.MeshBasicMaterial()
        const base = new THREE.Mesh(new THREE.PlaneGeometry(w * TILE, h * TILE), under)
        base.position.set(w * TILE / 2, h * TILE / 2, -0.01)
        const brick = solid(0x64748b, 0.8)
        const walls = new THREE.InstancedMesh(new THREE.BoxGeometry(0.97 * TILE, 0.97 * TILE, WALL), brick, w * h)
        walls.castShadow = true
        walls.receiveShadow = true
        const extras = new THREE.Group()
        scene.add(base, floor, walls, extras, shadowFloor(3 * span, 0.001))

        let shown: Grid3DProps | null = null
        const paint = () => {
            shown = next.current
            const {grid: g, values, q, walks: paths = [], marks = []} = shown
            const cells = g.rows.join("")
            const live = [...cells].map((c) => c !== "#" && c !== "G" && c !== "X")
            const all = (q ?? values ?? []).filter((_, i) => live[q ? Math.floor(i / 4) : i])
            const scale = Math.max(1e-9, ...all.map(Math.abs))
            const ink = tiles.getAttribute("color")
            const place = new THREE.Matrix4()
            let n = 0
            for (const [s, kind] of [...cells].entries()) {
                const plain = kind === "G" ? mix("#22c55e", 60) : kind === "X" ? mix("#f43f5e", 55)
                    : values && live[s] ? heat(values[s], scale) : "var(--bg)"
                for (let a = 0; a < 4; a++) {
                    const c = color(q && live[s] ? heat(q[4 * s + a], scale) : plain)
                    for (let k = 0; k < 3; k++) ink.setXYZ(12 * s + 3 * a + k, c.r, c.g, c.b)
                }
                if (kind === "#") walls.setMatrixAt(n++, place.makeTranslation(...at(s), WALL / 2))
            }
            ink.needsUpdate = true
            walls.count = n
            walls.instanceMatrix.needsUpdate = true
            // three.js가 벽 전체를 감싸는 구를 기억해 두므로, 벽이 바뀌면 다시 계산하게 한다.
            walls.boundingSphere = null
            discard(extras)
            paths.forEach((path, i) => {
                const line = lane(path, i, paths.length)
                const material = new THREE.MeshBasicMaterial({color: color(path.color ?? "var(--accent)")})
                if (line.length > 1) extras.add(ribbon(line, 0.09, 0.006 + 0.002 * i, material))
            })
            for (const m of marks) {
                const sign = shadowed(new THREE.BoxGeometry(0.5, 0.12, 0.36), solid(color(m.color)))
                sign.position.set(...at(m.state), 0.3)
                extras.add(sign)
            }
        }
        onTheme(() => {
            under.color.copy(color("var(--border)"))
            brick.color.copy(color("var(--muted)"))
            paint()
        })

        // 끌어서 돌리는 것과 칸을 누르는 것을 구분한다.
        let pressed: Point | null = null
        canvas.addEventListener("pointerdown", (e) => {
            pressed = [e.clientX, e.clientY]
        })
        canvas.addEventListener("pointerup", (e) => {
            const toggle = next.current.onToggleWall
            if (!toggle || !pressed || e.button !== 0 || Math.hypot(e.clientX - pressed[0], e.clientY - pressed[1]) > 5) return
            const r = canvas.getBoundingClientRect()
            const ray = new THREE.Raycaster()
            ray.setFromCamera(new THREE.Vector2(
                2 * (e.clientX - r.left) / r.width - 1, 1 - 2 * (e.clientY - r.top) / r.height), camera)
            const hit = ray.intersectObjects([walls, base])[0]
            if (!hit) return
            const [col, row] = [Math.floor(hit.point.x / TILE), h - 1 - Math.floor(hit.point.y / TILE)]
            if (col >= 0 && col < w && row >= 0 && row < h) toggle(row * w + col)
        })

        const robots = walks.map((_, i) => walkAlong(stage, 1.5, () => {
            const paths = next.current.walks ?? []
            return lane(paths[i], i, paths.length)
        }))
        return (elapsed, still) => {
            if (shown !== next.current) paint()
            robots.forEach((walk) => walk(elapsed, still))
        }
    }, [w, h, walks.length])
    return (
        <div style={onToggleWall && {cursor: "pointer"}}>
            <StageBox box={box} error={error} move={move} label={t("robot on a grid", "grid 위의 로봇")}
                      shape={wide ? "aspect-[12/5]" : "aspect-[4/3]"}/>
        </div>
    )
}
