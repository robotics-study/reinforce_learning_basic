// configs/<section>/<slug>.json의 파라미터 선언. python과 같은 파일을 읽는다.
export type ParamValue = number | boolean | string

export interface ParamSpec {
    name: string
    type: "float" | "int" | "bool" | "str"
    default: ParamValue
    min?: number
    max?: number
    choices?: string[]
    desc: string
}

export interface AlgoConfig {
    params: ParamSpec[]
    golden: {frames: number; seed?: number; overrides?: Record<string, ParamValue>}
}

export class Params {
    constructor(private values: Record<string, ParamValue>) {}

    private get(name: string): ParamValue {
        if (!(name in this.values)) throw new Error(`parameter '${name}' is not declared`)
        return this.values[name]
    }

    // 숫자(float, int 공용).
    n(name: string): number {
        return Number(this.get(name))
    }

    b(name: string): boolean {
        return Boolean(this.get(name))
    }

    s(name: string): string {
        return String(this.get(name))
    }
}

export function resolve(config: AlgoConfig, overrides: Record<string, ParamValue> = {}): Params {
    const values: Record<string, ParamValue> = {}
    for (const spec of config.params) values[spec.name] = spec.default
    for (const [name, value] of Object.entries(overrides)) {
        const spec = config.params.find((p) => p.name === name)
        if (!spec) throw new Error(`unknown parameter: ${name}`)
        if (typeof value === "number"
            && ((spec.min !== undefined && value < spec.min) || (spec.max !== undefined && value > spec.max))) {
            throw new Error(`${name}: ${value} is outside [${spec.min}, ${spec.max}]`)
        }
        if (spec.choices && !spec.choices.includes(String(value))) {
            throw new Error(`${name}: ${value} is not one of ${spec.choices}`)
        }
        values[name] = value
    }
    return new Params(values)
}
