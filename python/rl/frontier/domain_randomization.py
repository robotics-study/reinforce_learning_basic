"""Domain randomization (Tobin et al., 2017; Peng et al., 2018) on a cart-pole.

Two policies are trained side by side with the same PPO. One always sees the nominal
physics, the other a new physical constant in every episode. Both are then tested over a
range of constants, which plays the part of the unknown real system.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence

import numpy as np

from rl.core.frame import Frame, RunContext
from rl.core.params import Params
from rl.core.returns import gae
from rl.core.rng import Rng
from rl.envs.variable_cartpole import Physics, VariableCartPole
from rl.frontier.common import log_softmax
from rl.nn.layers import MLP
from rl.nn.objectives import clipped_objective, standardized
from rl.nn.optim import Adam
from rl.nn.tensor import Tensor

# Test values of each constant. The nominal value is the default of Physics.
RANGES: dict[str, list[float]] = {
    "length": [0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0],
    "force": [2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 15.0, 20.0, 30.0, 40.0],
    "delay": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
}


def physics(axis: str, value: float) -> Physics:
    if axis == "length":
        return Physics(length=value)
    if axis == "force":
        return Physics(force=value)
    return Physics(delay=int(value))


def nominal(axis: str) -> float:
    return float(getattr(Physics(), axis))


def training_range(axis: str, width: float) -> tuple[float, float]:
    """The interval around the nominal value that covers a share `width` of the test range."""
    low, mid, high = RANGES[axis][0], nominal(axis), RANGES[axis][-1]
    return mid - width * (mid - low), mid + width * (high - mid)


def draw(axis: str, width: float, rng: Rng) -> float:
    low, high = training_range(axis, width)
    if axis == "delay":
        return low + rng.integer(int(high - low) + 1)
    # Uniform in the logarithm: halving a length matters as much as doubling it.
    return low * float(np.exp(rng.uniform() * np.log(high / low)))


def feature(axis: str, value: float) -> float:
    """The constant scaled to [-1, 1] for a privileged policy."""
    low, high = RANGES[axis][0], RANGES[axis][-1]
    if axis == "delay":
        return 2.0 * value / high - 1.0
    return 2.0 * float(np.log(value / low) / np.log(high / low)) - 1.0


class Learner:
    """PPO on one policy, with its own system and its own distribution of physics."""

    def __init__(self, p: Params, width: float, privileged: bool, rng: Rng) -> None:
        self.p, self.width, self.privileged, self.rng = p, width, privileged, rng
        self.axis = p.s("axis")
        self.system = VariableCartPole()
        n_in = self.system.obs_dim + (1 if privileged else 0)
        self.actor = MLP([n_in, p.i("hidden"), self.system.n_actions], rng, "tanh", 0.1)
        self.critic = MLP([n_in, p.i("hidden"), 1], rng, "tanh")
        self.opt = Adam(self.actor.params + self.critic.params, p.f("lr"), 0.5)
        self.value = 0.0
        self.obs = self._begin()

    def observe(self, state: Sequence[float], value: float) -> list[float]:
        return [*state, feature(self.axis, value)] if self.privileged else list(state)

    def _begin(self) -> list[float]:
        self.value = draw(self.axis, self.width, self.rng)
        state = self.system.reset(self.rng, physics(self.axis, self.value))
        return self.observe(state, self.value)

    def iterate(self) -> None:
        """Collect one batch and update the policy and the critic."""
        n, rng = self.p.i("horizon"), self.rng
        obs: list[list[float]] = []
        nxt: list[list[float]] = []
        acts: list[int] = []
        rew: list[float] = []
        terminated: list[bool] = []
        over: list[bool] = []
        for _ in range(n):
            probs = np.exp(log_softmax(self.actor.predict([self.obs])))[0]
            a = rng.categorical(probs.tolist())
            out = self.system.step(a)
            obs.append(self.obs)
            acts.append(a)
            rew.append(out.reward)
            nxt.append(self.observe(out.obs, self.value))
            terminated.append(out.terminated)
            over.append(out.over)
            self.obs = self._begin() if out.over else nxt[-1]

        x = np.array(obs)
        old = log_softmax(self.actor.predict(x))[np.arange(n), acts][:, None]
        v = self.critic.predict(x)[:, 0].tolist()
        v_next = self.critic.predict(nxt)[:, 0].tolist()
        adv = gae(rew, v, v_next, terminated, over, self.p.f("gamma"), self.p.f("lam"))
        target = np.array([[a + b] for a, b in zip(adv, v, strict=True)])
        scaled = standardized(adv)[:, None]
        size = self.p.i("minibatch")
        for _ in range(self.p.i("epochs")):
            order = rng.permutation(n)
            for start in range(0, n, size):
                idx = order[start : start + size]
                part = Tensor(x[idx])
                log_p = self.actor(part).log_softmax().gather([acts[i] for i in idx])
                gain = clipped_objective(log_p, old[idx], scaled[idx], self.p.f("clip")).mean()
                # Returns approach 100, so the critic's error is scaled down before it is added.
                fit = self.critic(part).sub(Tensor(target[idx])).square().mean().mul(0.001)
                self.opt.step(fit.sub(gain))

    def robustness(self, episodes: int, rng: Rng) -> list[float]:
        """Mean length of greedy episodes at every test value of the constant."""
        out = []
        for value in RANGES[self.axis]:
            total = 0
            for _ in range(episodes):
                system = VariableCartPole()
                state, over = system.reset(rng, physics(self.axis, value)), False
                while not over:
                    z = self.actor.predict([self.observe(state, value)])[0]
                    step = system.step(1 if z[1] > z[0] else 0)
                    state, over = step.obs, step.over
                    total += 1
            out.append(total / episodes)
        return out


def run(ctx: RunContext) -> Iterator[Frame]:
    p, rng = ctx.params, ctx.rng()
    axis = p.s("axis")
    fixed = Learner(p, 0.0, False, rng)
    randomized = Learner(p, p.f("width"), p.b("privileged"), rng)
    low, high = training_range(axis, p.f("width"))
    here = RANGES[axis].index(nominal(axis))
    for it in range(p.i("iters") + 1):
        if it % p.i("eval_every") == 0:
            a = fixed.robustness(p.i("eval_episodes"), rng)
            b = randomized.robustness(p.i("eval_episodes"), rng)
            yield Frame(
                t=it * p.i("horizon"),
                metrics={
                    "fixed_nominal": a[here],
                    "random_nominal": b[here],
                    "fixed_mean": sum(a) / len(a),
                    "random_mean": sum(b) / len(b),
                },
                arrays={
                    "values": list(RANGES[axis]),
                    "fixed": a,
                    "random": b,
                    "range": [low, high],
                },
            )
        fixed.iterate()
        randomized.iterate()
