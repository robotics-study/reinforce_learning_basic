// 2차원 float64 배열의 역방향 자동미분. python/rl/nn/tensor.py를 연산 단위로 옮겼다.
// 스칼라는 1x1, 배치는 (batch, features)이고, 크기가 1인 차원은 numpy처럼 broadcast한다.

type Backward = (grad: Float64Array) => void

const gradEnabled = {on: true}

// 그래프를 만들지 않고 계산한다.
export function noGrad<T>(fn: () => T): T {
    const before = gradEnabled.on
    gradEnabled.on = false
    try {
        return fn()
    } finally {
        gradEnabled.on = before
    }
}

export class Tensor {
    readonly rows: number
    readonly cols: number
    data: Float64Array
    grad: Float64Array | null = null
    requiresGrad: boolean
    private parents: Tensor[]
    private back: Backward | null

    constructor(rows: number, cols: number, data?: ArrayLike<number>, requiresGrad = false,
                parents: Tensor[] = [], back: Backward | null = null) {
        this.rows = rows
        this.cols = cols
        this.data = data instanceof Float64Array ? data
            : data ? Float64Array.from(data) : new Float64Array(rows * cols)
        if (this.data.length !== rows * cols) {
            throw new Error(`expected ${rows}x${cols} values, got ${this.data.length}`)
        }
        const tracked = gradEnabled.on && parents.some((p) => p.requiresGrad)
        this.requiresGrad = requiresGrad || tracked
        this.parents = tracked ? parents : []
        this.back = tracked ? back : null
    }

    static scalar(x: number): Tensor {
        return new Tensor(1, 1, [x])
    }

    static fromRows(rows: ArrayLike<number>[]): Tensor {
        const cols = rows[0].length
        const out = new Float64Array(rows.length * cols)
        rows.forEach((r, i) => out.set(r, i * cols))
        return new Tensor(rows.length, cols, out)
    }

    static column(values: ArrayLike<number>): Tensor {
        return new Tensor(values.length, 1, values)
    }

    item(): number {
        return this.data[0]
    }

    detach(): Tensor {
        return new Tensor(this.rows, this.cols, this.data)
    }

    row(i: number): Float64Array {
        return this.data.subarray(i * this.cols, (i + 1) * this.cols)
    }

    // g의 모양이 (rows, cols)보다 크면 늘어난 차원을 더해 되돌린다.
    private accumulate(g: Float64Array, rows: number, cols: number) {
        if (!this.requiresGrad) return
        if (!this.grad) this.grad = new Float64Array(this.data.length)
        const out = this.grad
        if (rows === this.rows && cols === this.cols) {
            for (let i = 0; i < out.length; i++) out[i] += g[i]
            return
        }
        for (let i = 0; i < rows; i++) {
            const oi = this.rows === 1 ? 0 : i
            for (let j = 0; j < cols; j++) {
                out[oi * this.cols + (this.cols === 1 ? 0 : j)] += g[i * cols + j]
            }
        }
    }

    backward() {
        if (this.rows !== 1 || this.cols !== 1) throw new Error("backward() needs a scalar")
        const order: Tensor[] = []
        const seen = new Set<Tensor>()
        const stack: Array<[Tensor, boolean]> = [[this, false]]
        while (stack.length) {
            const [node, expanded] = stack.pop()!
            if (expanded) {
                order.push(node)
            } else if (!seen.has(node)) {
                seen.add(node)
                stack.push([node, true])
                for (const p of node.parents) stack.push([p, false])
            }
        }
        // 여러 번 부를 때 기울기를 쌓는 것은 leaf뿐이다. 중간 노드에 남은 값은 두 번 전파된다.
        for (const node of order) if (node.back) node.grad = null
        this.grad = new Float64Array([1])
        for (let k = order.length - 1; k >= 0; k--) {
            const node = order[k]
            if (node.back && node.grad) node.back(node.grad)
        }
    }

    // --- 사칙연산 ---------------------------------------------------------------
    // f는 값, da와 db는 두 입력에 대한 편미분이다.
    private binary(other: Tensor | number, f: (a: number, b: number) => number,
                   da: (a: number, b: number) => number, db: (a: number, b: number) => number): Tensor {
        const o = typeof other === "number" ? Tensor.scalar(other) : other
        const rows = Math.max(this.rows, o.rows)
        const cols = Math.max(this.cols, o.cols)
        for (const x of [this, o]) {
            if ((x.rows !== rows && x.rows !== 1) || (x.cols !== cols && x.cols !== 1)) {
                throw new Error(`cannot broadcast ${this.rows}x${this.cols} with ${o.rows}x${o.cols}`)
            }
        }
        const A = this.data
        const B = o.data
        const ar = this.rows === 1 ? 0 : this.cols
        const ac = this.cols === 1 ? 0 : 1
        const br = o.rows === 1 ? 0 : o.cols
        const bc = o.cols === 1 ? 0 : 1
        const out = new Float64Array(rows * cols)
        for (let i = 0, k = 0; i < rows; i++) {
            for (let j = 0; j < cols; j++, k++) out[k] = f(A[i * ar + j * ac], B[i * br + j * bc])
        }
        const partial = (g: Float64Array, d: (a: number, b: number) => number) => {
            const res = new Float64Array(rows * cols)
            for (let i = 0, k = 0; i < rows; i++) {
                for (let j = 0; j < cols; j++, k++) res[k] = g[k] * d(A[i * ar + j * ac], B[i * br + j * bc])
            }
            return res
        }
        return new Tensor(rows, cols, out, false, [this, o], (g) => {
            if (this.requiresGrad) this.accumulate(partial(g, da), rows, cols)
            if (o.requiresGrad) o.accumulate(partial(g, db), rows, cols)
        })
    }

    add(o: Tensor | number): Tensor {
        return this.binary(o, (a, b) => a + b, () => 1, () => 1)
    }

    sub(o: Tensor | number): Tensor {
        return this.binary(o, (a, b) => a - b, () => 1, () => -1)
    }

    mul(o: Tensor | number): Tensor {
        return this.binary(o, (a, b) => a * b, (_, b) => b, (a) => a)
    }

    div(o: Tensor | number): Tensor {
        return this.binary(o, (a, b) => a / b, (_, b) => 1 / b, (a, b) => -a / (b * b))
    }

    // 두 값이 같으면 기울기는 this 쪽으로 보낸다.
    minimum(o: Tensor): Tensor {
        return this.binary(o, (a, b) => (a <= b ? a : b), (a, b) => (a <= b ? 1 : 0), (a, b) => (a <= b ? 0 : 1))
    }

    neg(): Tensor {
        return this.mul(-1)
    }

    matmul(o: Tensor): Tensor {
        if (this.cols !== o.rows) {
            throw new Error(`cannot multiply ${this.rows}x${this.cols} by ${o.rows}x${o.cols}`)
        }
        const [n, m, p] = [this.rows, this.cols, o.cols]
        const A = this.data
        const B = o.data
        const out = multiply(A, B, n, m, p)
        return new Tensor(n, p, out, false, [this, o], (g) => {
            if (this.requiresGrad) {   // g @ B^T
                const res = new Float64Array(n * m)
                for (let i = 0; i < n; i++) {
                    for (let k = 0; k < m; k++) {
                        let acc = 0
                        for (let j = 0; j < p; j++) acc += g[i * p + j] * B[k * p + j]
                        res[i * m + k] = acc
                    }
                }
                this.accumulate(res, n, m)
            }
            if (o.requiresGrad) {      // A^T @ g
                const res = new Float64Array(m * p)
                for (let i = 0; i < n; i++) {
                    for (let k = 0; k < m; k++) {
                        const a = A[i * m + k]
                        if (a === 0) continue
                        for (let j = 0; j < p; j++) res[k * p + j] += a * g[i * p + j]
                    }
                }
                o.accumulate(res, m, p)
            }
        })
    }

    // --- 원소별 함수 -------------------------------------------------------------
    // f(x)는 [값, 도함수]를 돌려준다.
    private unary(f: (x: number) => number, df: (x: number, y: number) => number): Tensor {
        const X = this.data
        const out = new Float64Array(X.length)
        for (let i = 0; i < X.length; i++) out[i] = f(X[i])
        return new Tensor(this.rows, this.cols, out, false, [this], (g) => {
            const res = new Float64Array(X.length)
            for (let i = 0; i < X.length; i++) res[i] = g[i] * df(X[i], out[i])
            this.accumulate(res, this.rows, this.cols)
        })
    }

    exp(): Tensor {
        return this.unary(Math.exp, (_, y) => y)
    }

    log(): Tensor {
        return this.unary(Math.log, (x) => 1 / x)
    }

    sqrt(): Tensor {
        return this.unary(Math.sqrt, (_, y) => 0.5 / y)
    }

    square(): Tensor {
        return this.unary((x) => x * x, (x) => 2 * x)
    }

    tanh(): Tensor {
        return this.unary(Math.tanh, (_, y) => 1 - y * y)
    }

    relu(): Tensor {
        return this.unary((x) => (x > 0 ? x : 0), (x) => (x > 0 ? 1 : 0))
    }

    sigmoid(): Tensor {
        return this.unary(sigmoid, (_, y) => y * (1 - y))
    }

    softplus(): Tensor {
        return this.unary(softplus, (x) => sigmoid(x))
    }

    clip(low: number, high: number): Tensor {
        return this.unary((x) => Math.min(Math.max(x, low), high), (x) => (x >= low && x <= high ? 1 : 0))
    }

    // --- 합과 모양 ---------------------------------------------------------------
    // axis 0은 행 방향, 1은 열 방향. 줄어든 차원은 크기 1로 남는다.
    sum(axis?: 0 | 1): Tensor {
        const {rows, cols, data} = this
        const r = axis === 1 ? rows : 1
        const c = axis === 0 ? cols : 1
        const out = new Float64Array(r * c)
        for (let i = 0; i < rows; i++) {
            for (let j = 0; j < cols; j++) out[(axis === 1 ? i : 0) * c + (axis === 0 ? j : 0)] += data[i * cols + j]
        }
        return new Tensor(r, c, out, false, [this], (g) => {
            const res = new Float64Array(rows * cols)
            for (let i = 0; i < rows; i++) {
                for (let j = 0; j < cols; j++) res[i * cols + j] = g[(axis === 1 ? i : 0) * c + (axis === 0 ? j : 0)]
            }
            this.accumulate(res, rows, cols)
        })
    }

    mean(axis?: 0 | 1): Tensor {
        const n = axis === undefined ? this.data.length : axis === 0 ? this.rows : this.cols
        return this.sum(axis).mul(1 / n)
    }

    logSoftmax(): Tensor {
        const {rows, cols, data} = this
        const out = new Float64Array(rows * cols)
        for (let i = 0; i < rows; i++) logSoftmaxRow(data, out, i * cols, cols)
        return new Tensor(rows, cols, out, false, [this], (g) => {
            const res = new Float64Array(rows * cols)
            for (let i = 0; i < rows; i++) {
                let total = 0
                for (let j = 0; j < cols; j++) total += g[i * cols + j]
                for (let j = 0; j < cols; j++) {
                    res[i * cols + j] = g[i * cols + j] - Math.exp(out[i * cols + j]) * total
                }
            }
            this.accumulate(res, rows, cols)
        })
    }

    softmax(): Tensor {
        return this.logSoftmax().exp()
    }

    // 행마다 한 원소: out[i] = this[i][index[i]].
    gather(index: ArrayLike<number>): Tensor {
        const {rows, cols, data} = this
        const out = new Float64Array(rows)
        for (let i = 0; i < rows; i++) out[i] = data[i * cols + index[i]]
        return new Tensor(rows, 1, out, false, [this], (g) => {
            const res = new Float64Array(rows * cols)
            for (let i = 0; i < rows; i++) res[i * cols + index[i]] = g[i]
            this.accumulate(res, rows, cols)
        })
    }

    // 행 고르기. 같은 행을 여러 번 골라도 된다(임베딩 조회로도 쓴다).
    selectRows(index: ArrayLike<number>): Tensor {
        const {rows, cols, data} = this
        const out = new Float64Array(index.length * cols)
        for (let i = 0; i < index.length; i++) {
            out.set(data.subarray(index[i] * cols, (index[i] + 1) * cols), i * cols)
        }
        return new Tensor(index.length, cols, out, false, [this], (g) => {
            const res = new Float64Array(rows * cols)
            for (let i = 0; i < index.length; i++) {
                for (let j = 0; j < cols; j++) res[index[i] * cols + j] += g[i * cols + j]
            }
            this.accumulate(res, rows, cols)
        })
    }

    // start열부터 stop-1열까지.
    selectCols(start: number, stop: number): Tensor {
        const {rows, cols, data} = this
        const w = stop - start
        const out = new Float64Array(rows * w)
        for (let i = 0; i < rows; i++) out.set(data.subarray(i * cols + start, i * cols + stop), i * w)
        return new Tensor(rows, w, out, false, [this], (g) => {
            const res = new Float64Array(rows * cols)
            for (let i = 0; i < rows; i++) res.set(g.subarray(i * w, (i + 1) * w), i * cols + start)
            this.accumulate(res, rows, cols)
        })
    }

    reshape(rows: number, cols: number): Tensor {
        return new Tensor(rows, cols, this.data, false, [this],
            (g) => this.accumulate(g, this.rows, this.cols))
    }

    transpose(): Tensor {
        const {rows, cols} = this
        return new Tensor(cols, rows, transposed(this.data, rows, cols), false, [this],
            (g) => this.accumulate(transposed(g, cols, rows), rows, cols))
    }

    // 행 수가 같은 텐서를 옆으로 잇는다.
    static concat(parts: Tensor[]): Tensor {
        const rows = parts[0].rows
        const cols = parts.reduce((n, p) => n + p.cols, 0)
        const out = new Float64Array(rows * cols)
        let at = 0
        const starts = parts.map((p) => {
            for (let i = 0; i < rows; i++) out.set(p.row(i), i * cols + at)
            at += p.cols
            return at - p.cols
        })
        return new Tensor(rows, cols, out, false, parts, (g) => {
            parts.forEach((p, k) => {
                if (!p.requiresGrad) return
                const res = new Float64Array(rows * p.cols)
                for (let i = 0; i < rows; i++) {
                    res.set(g.subarray(i * cols + starts[k], i * cols + starts[k] + p.cols), i * p.cols)
                }
                p.accumulate(res, rows, p.cols)
            })
        })
    }
}

export function softplus(x: number): number {
    return Math.max(x, 0) + Math.log1p(Math.exp(-Math.abs(x)))
}

export function sigmoid(x: number): number {
    return Math.exp(-softplus(-x))
}

function transposed(a: Float64Array, rows: number, cols: number): Float64Array {
    const out = new Float64Array(a.length)
    for (let i = 0; i < rows; i++) for (let j = 0; j < cols; j++) out[j * rows + i] = a[i * cols + j]
    return out
}

function multiply(A: Float64Array, B: Float64Array, n: number, m: number, p: number): Float64Array {
    const out = new Float64Array(n * p)
    for (let i = 0; i < n; i++) {
        for (let k = 0; k < m; k++) {
            const a = A[i * m + k]
            if (a === 0) continue
            for (let j = 0; j < p; j++) out[i * p + j] += a * B[k * p + j]
        }
    }
    return out
}

function logSoftmaxRow(x: Float64Array, out: Float64Array, at: number, n: number) {
    let max = -Infinity
    for (let j = 0; j < n; j++) max = Math.max(max, x[at + j])
    let total = 0
    for (let j = 0; j < n; j++) total += Math.exp(x[at + j] - max)
    const log = Math.log(total)
    for (let j = 0; j < n; j++) out[at + j] = x[at + j] - max - log
}
