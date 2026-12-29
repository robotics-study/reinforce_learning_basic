import {useRef} from "react"
import * as THREE from "three"
import {loadRobot} from "../../libs/robotModel"
import StageBox from "./StageBox"
import {useStage} from "./useStage"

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
    height?: number        // 카메라가 바라보는 높이(m)
    distance?: number      // 카메라와 로봇의 거리(m)
    // 배경 그림으로 쓸 때 true. 마우스 조작을 끄고 카메라가 천천히 돈다.
    ambient?: boolean
}

// 시뮬레이터가 기록한 자세를 실제 속도로 되풀이하거나, 돌고 있는 시뮬레이션을 그대로 보여 준다. 카메라는
// 로봇을 따라가고, 새 기록이 오면 지금 재생이 끝난 뒤에 넘어간다.
const RobotView = ({
    robot, poses = NONE, dt = 0.02, live, speed, label, height = 0.2, distance = 2.05, ambient,
}: RobotViewProps) => {
    const next = useRef({poses, speed, live})
    next.current = {poses, speed, live}
    const zoom = ambient ? 0.78 * distance : distance

    const {box, error, move} = useStage({
        from: [0.44 * zoom, -0.86 * zoom, 0.27 * zoom], target: [0, 0, height], ambient,
    }, ({scene, color, onTheme, follow, load}) => {
        const floor = new THREE.Mesh(new THREE.PlaneGeometry(60, 60), new THREE.ShadowMaterial({opacity: 0.28, fog: false}))
        floor.receiveShadow = true
        // 0.5 m 간격의 바닥 눈금. 로봇이 얼마나 갔는지 눈으로 잴 수 있다. 먼 눈금은 안개에 묻혀 사라진다.
        const ink = new THREE.LineBasicMaterial({transparent: true, opacity: 0.28})
        const lines = new THREE.GridHelper(60, 120)
        lines.material.dispose()
        lines.material = ink
        lines.rotation.x = Math.PI / 2
        lines.position.z = 0.0005
        const marker = new THREE.Mesh(new THREE.PlaneGeometry(0.02, 1.2),
            new THREE.MeshBasicMaterial({color: 0x06b6d4, side: THREE.DoubleSide}))
        marker.position.z = 0.002
        scene.add(floor, lines, marker)
        const fog = new THREE.Fog(0xffffff, 3.5, 11)
        scene.fog = fog
        onTheme(() => {
            fog.color.copy(color("var(--surface)"))
            ink.color.copy(color("var(--muted)"))
        })

        let bodies: THREE.Group[] = []
        load(loadRobot(robot), (loaded) => {
            bodies = loaded
            scene.add(...bodies)
        })

        let now = {...next.current, time: 0}
        return (elapsed, still) => {
            if (!bodies.length) return
            const stride = bodies.length * POSE
            const source = next.current.live
            if (source) now = {...now, poses: source(elapsed), time: 0}
            const length = now.poses.length / stride
            // 멈춘 화면을 원하는 독자에게는 기록의 마지막 자세만 보여 준다.
            const frozen = still && !source
            if (!source && !frozen) now.time += elapsed
            if (frozen ? now.poses !== next.current.poses : now.time > length * dt + HOLD) {
                now = {...next.current, time: 0}
                return
            }
            if (!length) return
            const pick = frozen ? length - 1 : Math.min(Math.floor(now.time / dt), length - 1)
            for (const [b, body] of bodies.entries()) {
                const k = pick * stride + b * POSE
                const p = now.poses
                body.position.set(p[k], p[k + 1], p[k + 2])
                body.quaternion.set(p[k + 4], p[k + 5], p[k + 6], p[k + 3])
            }
            marker.visible = !source && now.speed !== undefined
            marker.position.x = (now.speed ?? 0) * pick * dt
            follow(bodies[0].position.x, bodies[0].position.y)
        }
    }, [robot, dt, height, distance, ambient])

    return <StageBox box={box} error={error} label={label} move={ambient ? undefined : move}/>
}

export default RobotView
