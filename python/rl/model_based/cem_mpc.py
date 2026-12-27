"""PETS (Chua et al., 2018) on a pendulum: a probabilistic ensemble learns the dynamics and
the cross-entropy method plans through it at every step."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator

import numpy as np

from rl.core.frame import Frame, RunContext
from rl.core.rng import Rng
from rl.envs.control import Pendulum
from rl.nn.layers import MLP
from rl.nn.optim import Adam
from rl.nn.tensor import Tensor

# The state is (angle, angular velocity). Networks predict its change in these units, which
# brings both outputs to a similar size.
DELTA_SCALE = np.array([[0.5, 1.5]])
LOG_VAR_MIN, LOG_VAR_MAX = -10.0, 0.5
OPEN_LOOP_STEPS = 20  # decisions in each open-loop prediction that is compared with reality

# (states, actions, step index) -> next states, all of shape (members, candidates, ...)
Dynamics = Callable[[np.ndarray, np.ndarray, int], np.ndarray]


def features(state: np.ndarray, action: np.ndarray) -> np.ndarray:
    """Network input. Cosine and sine take the same value after a full turn."""
    th, w = state[:, 0], state[:, 1]
    return np.stack([np.cos(th), np.sin(th), w / 8.0, action], axis=1)


def reward(state: np.ndarray, action: np.ndarray) -> np.ndarray:
    """The task's reward, which PETS assumes to be known. Works on arrays of states."""
    turn = state[..., 0] / (2 * math.pi) + 0.5
    err = (turn - np.floor(turn)) * 2 * math.pi - math.pi
    u = Pendulum.MAX_TORQUE * action
    out: np.ndarray = -(err * err + 0.1 * state[..., 1] ** 2 + 0.001 * u * u) / 10.0
    return out


def split(out: Tensor) -> tuple[Tensor, Tensor]:
    """Mean and log variance. Softplus keeps the log variance between its bounds smoothly."""
    log_var = out.cols(2, 4)
    log_var = log_var.sub(LOG_VAR_MAX).neg().softplus().neg().add(LOG_VAR_MAX)
    log_var = log_var.sub(LOG_VAR_MIN).softplus().add(LOG_VAR_MIN)
    return out.cols(0, 2), log_var


def nll(net: MLP, x: np.ndarray, y: np.ndarray) -> Tensor:
    """Gaussian negative log-likelihood up to a constant."""
    mean, log_var = split(net(Tensor(x)))
    return mean.sub(Tensor(y)).square().mul(log_var.neg().exp()).add(log_var).mean()


def predict(net: MLP, state: np.ndarray, action: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean next state and standard deviation, in physical units."""
    mean, log_var = split(Tensor(net.predict(features(state, action))))
    return state + mean.data * DELTA_SCALE, np.exp(0.5 * log_var.data) * DELTA_SCALE


def true_dynamics(repeat: int) -> Dynamics:
    """The simulator's own equations, for comparison with a perfect model."""

    def step(state: np.ndarray, action: np.ndarray, _: int) -> np.ndarray:
        th, w = state[..., 0], state[..., 1]
        for _k in range(repeat):
            w = np.clip(w + (15.0 * np.sin(th) + 6.0 * action) * 0.05, -8.0, 8.0)
            th = th + w * 0.05
        return np.stack([th, w], axis=-1)

    return step


def learned_dynamics(nets: list[MLP], noise: np.ndarray) -> Dynamics:
    """Trajectory sampling: each particle keeps its network for the whole rollout.

    `noise` has shape (horizon, members, 2). All candidates share it, so they are compared
    with the same random numbers.
    """

    def step(state: np.ndarray, action: np.ndarray, t: int) -> np.ndarray:
        out = np.zeros_like(state)
        for e, net in enumerate(nets):
            mean, std = predict(net, state[e], action[e])
            out[e] = mean + std * noise[t, e]
        return out

    return step


def evaluate(
    dynamics: Dynamics, members: int, start: np.ndarray, plans: np.ndarray
) -> np.ndarray:
    """Predicted return of each action sequence, averaged over the particles."""
    n, horizon = plans.shape
    state = np.broadcast_to(start, (members, n, 2)).copy()
    total = np.zeros((members, n))
    for t in range(horizon):
        action = np.broadcast_to(plans[:, t], (members, n))
        state = dynamics(state, action, t)
        total += reward(state, action)
    out: np.ndarray = total.mean(axis=0)
    return out


def plan(ctx: RunContext, score: Callable[[np.ndarray], np.ndarray], guess: np.ndarray,
         rng: Rng) -> np.ndarray:
    """Improve an action sequence. `guess` is the previous plan shifted by one decision."""
    p = ctx.params
    n, kind = p.i("population"), p.s("planner")
    mean, std = guess.copy(), np.full(len(guess), p.f("init_std"))
    best, best_score = mean, -math.inf
    for _ in range(p.i("plan_iters")):
        if kind == "random":
            draws = [[rng.uniform(-1.0, 1.0) for _ in mean] for _ in range(n)]
        else:
            draws = [[m + s * rng.gaussian() for m, s in zip(mean, std, strict=True)]
                     for _ in range(n)]
        plans = np.clip(np.array(draws), -1.0, 1.0)
        value = score(plans)
        if kind == "cem":  # refit the sampling distribution to the best candidates
            elite = plans[np.argsort(-value, kind="stable")[: p.i("elites")]]
            mean, std = elite.mean(axis=0), elite.std(axis=0)
        elif kind == "mppi":  # weight every candidate by its exponentiated return
            weight = np.exp((value - value.max()) / p.f("temperature"))
            mean = weight @ plans / weight.sum()
        else:  # random shooting: keep the best sequence seen so far
            k = int(np.argmax(value))
            if value[k] > best_score:
                best, best_score = plans[k], float(value[k])
            mean = best
    return mean


def run(ctx: RunContext) -> Iterator[Frame]:
    p, rng = ctx.params, ctx.rng()
    env = Pendulum()
    repeat, horizon, learned = p.i("repeat"), p.i("horizon"), p.s("model") == "learned"
    members = p.i("ensemble") if learned else 1
    nets = [MLP([4, p.i("hidden"), p.i("hidden"), 4], rng) for _ in range(members)]
    opts = [Adam(net.params, p.f("lr")) for net in nets]
    inputs, targets = np.zeros((0, 4)), np.zeros((0, 2))
    resampled: list[list[int]] = [[] for _ in nets]  # bootstrap data set of each network

    for episode in range(p.i("episodes")):
        # Act for one episode with the models of the previous one.
        env.reset(rng)
        guess = np.zeros(horizon)
        states, actions = [[env.th, env.w]], list[float]()
        ret, poses, over = 0.0, env.pose(), False
        while not over:
            if learned and episode == 0:
                action = rng.uniform(-1.0, 1.0)
            else:
                if learned:
                    noise = np.array([[[rng.gaussian() for _ in range(2)] for _ in nets]
                                      for _ in range(horizon)])
                    dynamics = learned_dynamics(nets, noise)
                else:
                    dynamics = true_dynamics(repeat)
                start = np.array(states[-1])

                def score(
                    plans: np.ndarray, dyn: Dynamics = dynamics, s0: np.ndarray = start
                ) -> np.ndarray:
                    return evaluate(dyn, members, s0, plans)

                best = plan(ctx, score, guess, rng)
                action = float(best[0])  # execute one action, then plan again
                guess = np.append(best[1:], 0.0)
            for _ in range(repeat):
                out = env.step([action])
                if p.f("noise") > 0.0:
                    kicked = env.w + p.f("noise") * rng.gaussian()
                    env.w = min(8.0, max(-8.0, kicked))
                ret += out.reward
                poses += env.pose()
                over = out.over
                if over:
                    break
            states.append([env.th, env.w])
            actions.append(action)

        # Compare open-loop predictions with what happened, before training on it.
        s, a = np.array(states), np.array(actions)
        predicted, error = _open_loop(nets if learned else [], true_dynamics(repeat), s, a)
        one_step = [predict(net, s[:-1], a) for net in nets]
        spread = np.stack([mean[:, 1] for mean, _ in one_step]).std(axis=0)
        sigma = np.stack([std[:, 1] for _, std in one_step])
        yield Frame(
            t=episode + 1,
            metrics={
                "return": ret,
                "error_first": float(error[1]),
                "error_last": float(error[OPEN_LOOP_STEPS]),
                "epistemic": float(spread.mean()) if learned else 0.0,
                "aleatoric": float(sigma.mean()) if learned else 0.0,
            },
            arrays={
                "poses": poses,
                "angles": [float(x) for x in s[:, 0]],
                "predicted": [float(x) for x in predicted.ravel()],
                "error": [float(x) for x in error],
            },
        )

        if not learned:
            continue
        base = len(inputs)
        inputs = np.concatenate([inputs, features(s[:-1], a)])
        targets = np.concatenate([targets, (s[1:] - s[:-1]) / DELTA_SCALE])
        for index in resampled:
            index += [base + rng.integer(len(a)) for _ in a]
        for net, opt, index in zip(nets, opts, resampled, strict=True):
            for _ in range(p.i("updates")):
                pick = [index[rng.integer(len(index))] for _ in range(p.i("batch"))]
                opt.step(nll(net, inputs[pick], targets[pick]))


def _open_loop(
    nets: list[MLP], exact: Dynamics, s: np.ndarray, a: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Angles predicted open loop from every OPEN_LOOP_STEPS-th state with the actions really taken.

    Returns angles of shape (starts, members, OPEN_LOOP_STEPS + 1) and the RMS angle error at each
    step ahead.
    """
    starts = range(0, len(a) - OPEN_LOOP_STEPS + 1, OPEN_LOOP_STEPS)
    predicted = np.zeros((len(starts), max(1, len(nets)), OPEN_LOOP_STEPS + 1))
    real = np.stack([s[t0 : t0 + OPEN_LOOP_STEPS + 1, 0] for t0 in starts])
    for i, t0 in enumerate(starts):
        for e in range(predicted.shape[1]):
            state = s[t0 : t0 + 1]
            predicted[i, e, 0] = state[0, 0]
            for k in range(OPEN_LOOP_STEPS):
                action = a[t0 + k : t0 + k + 1]
                state = predict(nets[e], state, action)[0] if nets else exact(state, action, k)
                predicted[i, e, k + 1] = state[0, 0]
    return predicted, np.sqrt(((predicted - real[:, None, :]) ** 2).mean(axis=(0, 1)))
