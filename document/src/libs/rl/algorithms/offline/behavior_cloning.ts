import {Frame, RunContext} from "../../core/frame"
import {PointNav} from "../../envs/control"
import {MLP} from "../../nn/layers"
import {Adam} from "../../nn/optim"
import {Tensor} from "../../nn/tensor"
import {decayed, DOCK, drawNear, Episode, mean, pack, Point, rollout, steer} from "./common"

// What the expert would have done in every state where a decision was made.
function expertLabels(ep: Episode, clearance: number): Point[] {
    return ep.act.map((_, k) => steer(ep.points[2 * k], ep.points[2 * k + 1], PointNav.GOAL, clearance))
}

// Mean squared distance to the expert's action over the states of these episodes.
function squaredActionError(policy: MLP, episodes: Episode[], clearance: number): number {
    const got = policy.predict(Tensor.fromRows(episodes.flatMap((ep) => ep.obs.slice(0, -1))))
    const want = episodes.flatMap((ep) => expertLabels(ep, clearance))
    return mean(want.map((a, i) => (got.row(i)[0] - a[0]) ** 2 + (got.row(i)[1] - a[1]) ** 2))
}

// Mirrors python/rl/offline/behavior_cloning.py.
export function* run(ctx: RunContext): Generator<Frame, void, void> {
    const p = ctx.params
    const rng = ctx.rng
    const env = new PointNav()
    const clearance = p.n("clearance")
    const policy = new MLP([env.obsDim, p.n("hidden"), p.n("hidden"), env.actDim], rng, "tanh")
    const opt = new Adam(policy.params, p.n("lr"))
    const starts = Array.from({length: p.n("tests")}, () => drawNear(DOCK, rng))

    const expert = () => steer(env.x, env.y, PointNav.GOAL, clearance)
    const learner = (obs: number[]) => policy.predict(obs).data
    const reference = starts.map((s) => rollout(env, s, expert))

    const states: number[][] = []
    const labels: Point[] = []
    for (let episode = 1; episode <= p.n("episodes"); episode++) {
        // The first episode is always the expert's; an untrained learner visits nothing useful.
        const learnerDrives = p.b("dagger") && episode > 1
        const demo = rollout(env, drawNear(DOCK, rng), learnerDrives ? learner : expert)
        states.push(...demo.obs.slice(0, -1))
        labels.push(...expertLabels(demo, clearance))

        let loss = 0
        opt.lr = decayed(p.n("lr"), episode - 1, p.n("episodes"))
        for (let k = 0; k < p.n("updates"); k++) {
            const idx = Array.from({length: p.n("batch")}, () => rng.integer(states.length))
            const guess = policy.forward(Tensor.fromRows(idx.map((i) => states[i])))
            const objective = guess.sub(Tensor.fromRows(idx.map((i) => labels[i]))).square().sum(1).mean()
            opt.step(objective)
            loss = objective.item()
        }

        const tests = starts.map((s) => rollout(env, s, learner))
        const success = tests.map((ep) => Number(ep.success))
        const [trails, lengths] = pack(tests.map((ep) => ep.points))
        yield {
            t: episode,
            metrics: {
                success: mean(success),
                expert_state_error: squaredActionError(policy, reference, clearance),
                learner_state_error: squaredActionError(policy, tests, clearance),
                labels: states.length,
                loss,
            },
            arrays: {trails, lengths, success, demo: demo.points},
        }
    }
}
