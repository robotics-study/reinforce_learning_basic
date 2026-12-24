"""Four independent changes to DQN, each behind a switch, on cart-pole.

Double DQN (van Hasselt et al., 2016), dueling networks (Wang et al., 2016), prioritized
replay (Schaul et al., 2016), and n-step returns as used in Rainbow (Hessel et al., 2018).
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence

import numpy as np

from rl.core.frame import Frame, RunContext
from rl.core.replay import ReplayBuffer
from rl.core.rng import Rng
from rl.envs.control import CartPole
from rl.nn.layers import MLP, copy_params
from rl.nn.optim import Adam
from rl.nn.tensor import Tensor
from rl.value_based.common import huber, scaled

PRIORITY_FLOOR = 0.01  # keeps a transition with zero error reachable


class DuelingNet:
    """Q = V + A - mean(A) on top of one shared hidden layer."""

    def __init__(self, obs_dim: int, hidden: int, n_actions: int, rng: Rng) -> None:
        self.trunk = MLP([obs_dim, hidden], rng)
        # Two half-width streams keep the size close to that of the plain network.
        self.value = MLP([hidden, hidden // 2, 1], rng)
        self.advantage = MLP([hidden, hidden // 2, n_actions], rng)
        self.params = self.trunk.params + self.value.params + self.advantage.params

    def __call__(self, x: Tensor) -> Tensor:
        h = self.trunk(x).relu()
        a = self.advantage(h)
        return self.value(h).add(a.sub(a.mean(axis=1)))

    def predict(self, x: np.ndarray | Sequence[Sequence[float]]) -> np.ndarray:
        h = np.maximum(self.trunk.predict(x), 0.0)
        a = self.advantage.predict(h)
        q: np.ndarray = self.value.predict(h) + a - a.mean(axis=1, keepdims=True)
        return q


class SumTree:
    """Priorities in the leaves, sums in the inner nodes: O(log n) update and sampling."""

    def __init__(self, capacity: int) -> None:
        self.leaves = 1
        while self.leaves < capacity:
            self.leaves *= 2
        self.node = [0.0] * (2 * self.leaves)

    @property
    def total(self) -> float:
        return self.node[1]

    def get(self, i: int) -> float:
        return self.node[self.leaves + i]

    def set(self, i: int, value: float) -> None:
        k = self.leaves + i
        self.node[k] = value
        while k > 1:
            k //= 2
            self.node[k] = self.node[2 * k] + self.node[2 * k + 1]

    def find(self, mass: float) -> int:
        """Leaf whose interval of the running sum contains `mass`."""
        k = 1
        while k < self.leaves:
            k *= 2
            # Rounding can push mass past the sum; never walk into an empty subtree.
            if mass >= self.node[k] and self.node[k + 1] > 0.0:
                mass -= self.node[k]
                k += 1
        return k - self.leaves


def run(ctx: RunContext) -> Iterator[Frame]:
    p, rng = ctx.params, ctx.rng()
    env = CartPole()
    hidden, n_actions = p.i("hidden"), env.n_actions

    def network() -> MLP | DuelingNet:
        if p.b("dueling"):
            return DuelingNet(env.obs_dim, hidden, n_actions, rng)
        return MLP([env.obs_dim, hidden, hidden, n_actions], rng)

    q_net, target = network(), network()
    copy_params(target.params, q_net.params)
    opt = Adam(q_net.params, p.f("lr"), max_norm=10.0)
    # Second action column: the discount of the bootstrap, since n varies near an episode end.
    buffer = ReplayBuffer(p.i("buffer"), env.obs_dim, 2)
    batch_size, gamma, n_step = p.i("batch"), p.f("gamma"), p.i("n_step")
    prioritized, per_alpha, per_beta = p.b("prioritized"), p.f("per_alpha"), p.f("per_beta")
    tree, top_priority = SumTree(p.i("buffer")), 1.0

    obs = scaled(env.reset(rng))
    pending: list[tuple[list[float], int, float]] = []  # last n (state, action, reward)
    ret, updates, loss, mean_q, max_q = 0.0, 0, 0.0, 0.0, 0.0
    poses = env.pose()
    for step in range(1, p.i("steps") + 1):
        epsilon = max(p.f("eps_end"), 1.0 - (1.0 - p.f("eps_end")) * step / p.i("eps_decay"))
        if rng.uniform() < epsilon:
            action = rng.integer(n_actions)
        else:
            action = int(np.argmax(q_net.predict([obs])[0]))
        out = env.step([float(action)])
        # A fall costs 1 and nothing else counts, so no true value is above 0.
        pending.append((obs, action, -1.0 if out.terminated else 0.0))
        obs = scaled(out.obs)
        ret += out.reward
        poses += env.pose()
        # At the end of an episode the shorter sums are stored too, or its last states are lost.
        while len(pending) == n_step or (out.over and pending):
            g = 0.0
            for _, _, r in reversed(pending):
                g = r + gamma * g
            s0, a0, _ = pending.pop(0)
            discount = gamma ** (len(pending) + 1)
            slot = buffer.add(s0, [float(a0), discount], g, obs, out.terminated)
            tree.set(slot, top_priority)  # new transitions are replayed soon

        if step >= p.i("warmup") and step % p.i("train_every") == 0:
            if prioritized:
                part = tree.total / batch_size  # one draw per equal slice of the total mass
                index = [tree.find((k + rng.uniform()) * part) for k in range(batch_size)]
                batch = buffer.gather(index)
                beta = per_beta + (1.0 - per_beta) * step / p.i("steps")
                prob = np.array([[tree.get(i)] for i in index]) / tree.total
                weight = (buffer.size * prob) ** -beta
                weight = weight / weight.max()  # only ever shrinks an update
            else:
                batch = buffer.sample(batch_size, rng)
                weight = np.ones((batch_size, 1))

            next_target = target.predict(batch.next_obs)
            chooser = q_net.predict(batch.next_obs) if p.b("double") else next_target
            best = chooser.argmax(axis=1)[:, None]
            bootstrap = np.take_along_axis(next_target, best, axis=1)
            y = batch.rew + batch.act[:, 1:] * (1.0 - batch.done) * bootstrap
            q = q_net(Tensor(batch.obs)).gather([int(a) for a in batch.act[:, 0]])
            objective = huber(q.sub(Tensor(y)), weight)
            opt.lr = p.f("lr") * (1.0 - step / p.i("steps"))
            opt.step(objective)
            loss, mean_q = objective.item(), float(q.data.mean())
            max_q = float(np.max(q.data))
            if prioritized:
                for i, e in zip(batch.index, np.abs(q.data - y)[:, 0], strict=True):
                    priority = (float(e) + PRIORITY_FLOOR) ** per_alpha
                    top_priority = max(top_priority, priority)
                    tree.set(i, priority)
            updates += 1
            if updates % p.i("target_every") == 0:
                copy_params(target.params, q_net.params)

        if out.over:
            yield Frame(
                t=step,
                metrics={
                    "return": ret, "epsilon": epsilon, "loss": loss,
                    "mean_q": mean_q, "max_q": max_q,
                },
                arrays={"poses": poses},
            )
            obs, ret = scaled(env.reset(rng)), 0.0
            poses = env.pose()
