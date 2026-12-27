// xoshiro128**. python/rl/core/rng.py와 같은 seed에서 같은 수열을 낸다.
// 32비트 연산만 쓰므로 BigInt 없이 빠르게 돈다.
const rotl = (x: number, k: number): number => (x << k) | (x >>> (32 - k))

export class Rng {
    private s: Int32Array

    constructor(seed: number) {
        this.s = new Int32Array(4)
        let x = seed | 0
        for (let i = 0; i < 4; i++) {
            x = (x + 0x9E3779B9) | 0
            let z = x
            z = Math.imul(z ^ (z >>> 16), 0x21F0AAAD)
            z = Math.imul(z ^ (z >>> 15), 0x735A2D97)
            this.s[i] = z ^ (z >>> 15)
        }
    }

    nextU32(): number {
        const s = this.s
        const out = Math.imul(rotl(Math.imul(s[1], 5), 7), 9)
        const t = s[1] << 9
        s[2] ^= s[0]
        s[3] ^= s[1]
        s[1] ^= s[2]
        s[0] ^= s[3]
        s[2] ^= t
        s[3] = rotl(s[3], 11)
        return out >>> 0
    }

    // [low, high). 드로 두 번에서 53비트를 모은다.
    uniform(low = 0, high = 1): number {
        const hi = this.nextU32() >>> 5
        const lo = this.nextU32() >>> 6
        return low + (high - low) * ((hi * 67108864 + lo) / 9007199254740992)
    }

    integer(n: number): number {
        return Math.floor(this.uniform() * n)
    }

    // Box-Muller의 cos 쪽만 쓴다. 그래야 Gaussian 하나가 항상 균일 난수 두 개를 쓴다.
    gaussian(mu = 0, sigma = 1): number {
        const u1 = this.uniform()
        const u2 = this.uniform()
        return mu + sigma * Math.sqrt(-2 * Math.log(1 - u1)) * Math.cos(2 * Math.PI * u2)
    }

    categorical(probs: ArrayLike<number>): number {
        const u = this.uniform()
        let acc = 0
        for (let i = 0; i < probs.length; i++) {
            acc += probs[i]
            if (u < acc) return i
        }
        return probs.length - 1
    }

    permutation(n: number): number[] {
        const idx = Array.from({length: n}, (_, i) => i)
        for (let i = n - 1; i > 0; i--) {
            const j = this.integer(i + 1);
            [idx[i], idx[j]] = [idx[j], idx[i]]
        }
        return idx
    }
}
