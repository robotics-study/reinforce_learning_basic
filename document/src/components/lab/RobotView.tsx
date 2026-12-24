import {useEffect, useRef, useState} from "react"
import * as THREE from "three"
import {OrbitControls} from "three/examples/jsm/controls/OrbitControls.js"
import {loadRobot} from "../../libs/robotModel"
import {useTr} from "../../libs/i18n"

const POSE = 7             // body마다 위치 3개와 quaternion(w, x, y, z)
const NONE: number[] = []
const HOLD = 0.6           // 한 번 재생이 끝난 뒤 멈춰 있는 시간(초)

export interface RobotViewProps {
    robot: string          // document/public/robots/<robot>.bin
    poses?: number[]       // 스텝마다 모든 body의 자세를 이어 붙인 기록
    dt?: number            // 기록의 시간 간격(초)
    // 기록 대신 지금 돌고 있는 시뮬레이션을 보여 줄 때. 지난 화면 이후의 시간(초)을 받아 현재 자세를 준다.
    live?: (elapsed: number) => number[]
    speed?: number         // 목표 속도(m/s). 있으면 그 속도로 움직이는 선을 그린다
    label: string
    // 배경 그림으로 쓸 때 true. 마우스 조작을 끄고 카메라가 천천히 돈다.
    ambient?: boolean
}

const isDark = () => document.documentElement.classList.contains("dark")

// 시뮬레이터가 기록한 자세를 실제 속도로 되풀이하거나, 돌고 있는 시뮬레이션을 그대로 보여 준다. 카메라는
// 로봇을 따라가고, 새 기록이 오면 지금 재생이 끝난 뒤에 넘어간다.
const RobotView = ({robot, poses = NONE, dt = 0.02, live, speed, label, ambient}: RobotViewProps) => {
    const t = useTr()
    const box = useRef<HTMLDivElement>(null)
    const next = useRef({poses, speed})
    const source = useRef(live)
    source.current = live
    const [error, setError] = useState<string | null>(null)
    next.current = {poses, speed}

    useEffect(() => {
        const el = box.current
        if (!el) return
        let renderer: THREE.WebGLRenderer
        try {
            renderer = new THREE.WebGLRenderer({antialias: true, alpha: true})
        } catch (e) {
            setError(e instanceof Error ? e.message : String(e))
            return
        }
        renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2))
        renderer.shadowMap.enabled = true
        el.appendChild(renderer.domElement)
        renderer.domElement.style.display = "block"

        // MuJoCo처럼 z가 위쪽이다.
        const scene = new THREE.Scene()
        const camera = new THREE.PerspectiveCamera(35, 1, 0.05, 40)
        camera.up.set(0, 0, 1)
        camera.position.set(0.9, -1.75, 0.75).multiplyScalar(ambient ? 0.78 : 1)
        const controls = new OrbitControls(camera, renderer.domElement)
        controls.target.set(0, 0, 0.2)
        controls.enablePan = false
        controls.enableZoom = !ambient
        controls.enableRotate = !ambient
        controls.autoRotate = Boolean(ambient)
        controls.autoRotateSpeed = 0.8
        controls.minDistance = 0.8
        controls.maxDistance = 6
        controls.maxPolarAngle = Math.PI / 2 - 0.03

        scene.add(new THREE.HemisphereLight(0xffffff, 0x8890a0, 1.6))
        const sun = new THREE.DirectionalLight(0xffffff, 2.2)
        sun.castShadow = true
        sun.shadow.mapSize.set(1024, 1024)
        Object.assign(sun.shadow.camera, {left: -1.2, right: 1.2, top: 1.2, bottom: -1.2, near: 0.1, far: 8})
        scene.add(sun, sun.target)
        const floor = new THREE.Mesh(new THREE.PlaneGeometry(60, 60), new THREE.ShadowMaterial({opacity: 0.28, fog: false}))
        floor.receiveShadow = true
        scene.add(floor)
        // 0.5 m 간격의 바닥 눈금. 로봇이 얼마나 갔는지 눈으로 잴 수 있다.
        const lines = new THREE.GridHelper(60, 120)
        lines.rotation.x = Math.PI / 2
        lines.position.z = 0.0005
        scene.add(lines)
        const marker = new THREE.Mesh(new THREE.PlaneGeometry(0.02, 1.2),
            new THREE.MeshBasicMaterial({color: 0x06b6d4, side: THREE.DoubleSide}))
        marker.position.z = 0.002
        scene.add(marker)
        // 먼 눈금은 카드 배경색 안개에 묻혀 사라진다.
        const fog = new THREE.Fog(0xffffff, 3.5, 11)
        scene.fog = fog
        const paint = () => {
            fog.color.set(getComputedStyle(el).getPropertyValue("--surface").trim() || "#ffffff")
            const material = lines.material as THREE.LineBasicMaterial
            material.vertexColors = false
            material.transparent = true
            material.opacity = isDark() ? 0.22 : 0.3
            material.color.set(isDark() ? 0x94a3b8 : 0x64748b)
            material.needsUpdate = true
        }
        paint()
        const theme = new MutationObserver(paint)
        theme.observe(document.documentElement, {attributes: true, attributeFilter: ["class"]})

        let bodies: THREE.Group[] = []
        let gone = false
        loadRobot(robot).then((loaded) => {
            if (gone) return
            bodies = loaded
            scene.add(...bodies)
        }).catch((e: unknown) => setError(e instanceof Error ? e.message : String(e)))

        let visible = false
        const seen = new IntersectionObserver(([entry]) => {
            visible = entry.isIntersecting
        })
        seen.observe(el)
        const resize = new ResizeObserver(() => {
            const [w, h] = [el.clientWidth, el.clientHeight]
            if (!w || !h) return
            renderer.setSize(w, h)
            camera.aspect = w / h
            camera.updateProjectionMatrix()
        })
        resize.observe(el)

        const still = window.matchMedia("(prefers-reduced-motion: reduce)").matches
        let now = {...next.current, time: 0}
        let before = performance.now()
        let handle = 0
        const shift = new THREE.Vector3()
        const draw = (stamp: number) => {
            handle = requestAnimationFrame(draw)
            const elapsed = Math.min((stamp - before) / 1000, 0.1)
            before = stamp
            if (!visible || !bodies.length) return
            const stride = bodies.length * POSE
            if (source.current) now = {poses: source.current(elapsed), speed: undefined, time: 0}
            const length = now.poses.length / stride
            now.time += still || source.current ? 0 : elapsed
            // 멈춘 화면을 원하는 독자에게는 마지막 자세만 보여 준다.
            const pick = still && !source.current ? length - 1 : Math.min(Math.floor(now.time / dt), length - 1)
            if ((!still && now.time > length * dt + HOLD) || (still && !source.current && now.poses !== next.current.poses)) {
                now = {...next.current, time: 0}
                return
            }
            for (const [b, body] of bodies.entries()) {
                const k = pick * stride + b * POSE
                const p = now.poses
                body.position.set(p[k], p[k + 1], p[k + 2])
                body.quaternion.set(p[k + 4], p[k + 5], p[k + 6], p[k + 3])
            }
            marker.visible = now.speed !== undefined
            marker.position.x = (now.speed ?? 0) * pick * dt
            // 사용자가 돌려 놓은 각도를 유지한 채 로봇과 함께 움직인다.
            const root = bodies[0].position
            shift.set(root.x - controls.target.x, root.y - controls.target.y, 0)
            camera.position.add(shift)
            controls.target.add(shift)
            sun.target.position.set(root.x, root.y, 0)
            sun.position.set(root.x + 1.2, root.y - 1.5, 3)
            controls.update()
            renderer.render(scene, camera)
        }
        handle = requestAnimationFrame(draw)

        return () => {
            gone = true
            cancelAnimationFrame(handle)
            theme.disconnect()
            seen.disconnect()
            resize.disconnect()
            controls.dispose()
            scene.traverse((o) => {
                if (o instanceof THREE.Mesh) {
                    o.geometry.dispose()
                    o.material.dispose()
                }
            })
            lines.dispose()
            renderer.dispose()
            renderer.domElement.remove()
        }
    }, [robot, dt, ambient])

    return error
        ? <p className="text-sm text-center text-muted py-8">{t("The 3D view is not available", "3D 화면을 열 수 없습니다")}: <code>{error}</code></p>
        : <div ref={box} role="img" aria-label={label} className="w-full aspect-[16/10] overflow-hidden rounded-md"/>
}

export default RobotView
