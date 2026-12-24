// G_t = r_t + gamma * G_{t+1}. last는 마지막 보상 뒤에 이어지는 가치다.
export function discountedReturns(rewards: ArrayLike<number>, gamma: number, last = 0): number[] {
    const out = new Array<number>(rewards.length).fill(0)
    let g = last
    for (let t = rewards.length - 1; t >= 0; t--) {
        g = rewards[t] + gamma * g
        out[t] = g
    }
    return out
}

// Schulman et al. (2016)의 advantage. batch 하나에 episode가 여러 개 들어 있어도 된다.
// 시간 제한으로 끊긴 자리에서는 nextValues[t]가 values[t + 1]과 다르다. 진짜 종료에서만
// bootstrap을 없애고, 어떤 이유로든 episode가 끝나면 합을 끊는다.
export function gae(
    rewards: ArrayLike<number>, values: ArrayLike<number>, nextValues: ArrayLike<number>,
    terminated: ArrayLike<boolean>, over: ArrayLike<boolean>, gamma: number, lam: number,
): number[] {
    const out = new Array<number>(rewards.length).fill(0)
    let acc = 0
    for (let t = rewards.length - 1; t >= 0; t--) {
        const bootstrap = terminated[t] ? 0 : gamma * nextValues[t]
        const delta = rewards[t] + bootstrap - values[t]
        acc = delta + (over[t] ? 0 : gamma * lam * acc)
        out[t] = acc
    }
    return out
}
