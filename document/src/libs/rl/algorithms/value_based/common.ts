import {Tensor} from "../../nn/tensor"

// Brings position, velocity, angle, and angular velocity to a similar size. The angle that
// decides everything stays within 0.21 rad, while velocities reach 3.
const OBS_SCALE = [1 / 2.4, 0.5, 1 / 0.21, 0.5]
export const scaled = (obs: number[]): number[] => obs.map((x, i) => x * OBS_SCALE[i])

// Mean Huber loss: e^2 / 2 near zero, |e| - 1/2 beyond 1 (DQN's error clipping).
// `weight` holds one importance weight per sample.
export function huber(error: Tensor, weight?: number[]): Tensor {
    const small = error.clip(-1, 1)
    // With small = clip(e), the product small * (e - small / 2) gives both branches at once.
    const loss = small.mul(error.sub(small.mul(0.5)))
    return (weight ? loss.mul(Tensor.column(weight)) : loss).mean()
}
