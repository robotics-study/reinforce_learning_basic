import type {MainModule} from "@mujoco/mujoco"

// MuJoCo의 WebAssembly 빌드. 6 MB라 물리가 필요한 데모를 열 때만 받는다.
let engine: MainModule | null = null

export async function loadPhysics(): Promise<void> {
    engine ??= await (await import("@mujoco/mujoco")).default()
}

export const physics = (): MainModule => {
    if (!engine) throw new Error("call loadPhysics() before using the simulator")
    return engine
}
