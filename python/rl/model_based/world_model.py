"""A small Dreamer: learn a latent model from images, then train a policy inside it.

The latent model is a recurrent state-space model with categorical variables (Hafner et
al., 2021, 2025), reduced to a size that trains on a 6 x 5 image in seconds.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from rl.core.frame import Frame, RunContext
from rl.core.params import Params
from rl.core.rng import Rng
from rl.envs.catch import Catch
from rl.nn.distributions import categorical_entropy
from rl.nn.layers import MLP
from rl.nn.optim import Adam
from rl.nn.tensor import Tensor, concat

UNIMIX = 0.01  # share of a uniform distribution in every latent, keeps the KL finite
CONTEXT = 2  # images shown before the open-loop prediction starts; two reveal the drift


@dataclass(frozen=True)
class Episode:
    obs: np.ndarray  # (T + 1, pixels)
    act: np.ndarray  # (T + 1, actions); one-hot action that led to each image, 0 at the start
    rew: np.ndarray  # (T + 1, 1); reward received on arriving at each image


class WorldModel:
    """h is the deterministic memory, z a sampled summary of what h could not predict."""

    def __init__(self, p: Params, obs_dim: int, n_actions: int, rng: Rng) -> None:
        self.deter, self.groups, self.classes = p.i("deter"), p.i("groups"), p.i("classes")
        self.stochastic, self.recurrent = p.b("stochastic"), p.b("recurrent")
        self.stoch = self.groups * self.classes
        self.feat_dim = self.deter + self.stoch
        hidden, x_dim = p.i("hidden"), self.stoch + n_actions + self.deter
        self.gates = MLP([x_dim, 2 * self.deter], rng)
        self.candidate = MLP([x_dim, self.deter], rng)
        self.prior = MLP([self.deter, hidden, self.stoch], rng)
        self.posterior = MLP([self.deter + obs_dim, hidden, self.stoch], rng)
        self.decoder = MLP([self.feat_dim, hidden, obs_dim], rng)
        self.reward = MLP([self.feat_dim, hidden, 1], rng)

    @property
    def params(self) -> list[Tensor]:
        parts = [self.gates, self.candidate, self.prior, self.posterior, self.decoder, self.reward]
        return [q for part in parts for q in part.params]

    def step(self, h: Tensor, z: Tensor, action: Tensor) -> Tensor:
        """GRU cell: h_t from h_{t-1}, z_{t-1} and a_{t-1}."""
        if not self.recurrent:  # ablation: no memory beyond the last z and action
            h = Tensor(np.zeros(h.shape))
        gates = self.gates(concat([z, action, h])).sigmoid()
        reset, update = gates.cols(0, self.deter), gates.cols(self.deter, 2 * self.deter)
        new = self.candidate(concat([z, action, reset.mul(h)])).tanh()
        return update.mul(new).add(update.neg().add(1.0).mul(h))

    def log_probs(self, logits: Tensor) -> Tensor:
        """(batch, stoch) logits -> (batch * groups, classes) log probabilities."""
        p = logits.reshape(logits.shape[0] * self.groups, self.classes).softmax()
        return p.mul(1.0 - UNIMIX).add(UNIMIX / self.classes).log()

    def sample(self, log_p: Tensor, rng: Rng) -> Tensor:
        """One-hot sample whose gradient is that of the probabilities (straight-through)."""
        p = log_p.exp()
        rows = log_p.shape[0] // self.groups
        if not self.stochastic:  # ablation: a deterministic latent
            return p.reshape(rows, self.stoch)
        hot = np.zeros(p.shape)
        for i, row in enumerate(p.data.tolist()):
            hot[i, rng.categorical(row)] = 1.0
        return Tensor(hot).add(p.sub(p.detach())).reshape(rows, self.stoch)

    def initial(self, rows: int) -> tuple[Tensor, Tensor]:
        return Tensor(np.zeros((rows, self.deter))), Tensor(np.zeros((rows, self.stoch)))

    def observe(
        self, h: Tensor, z: Tensor, action: Tensor, obs: Tensor, rng: Rng
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Advance with a real image. Returns h, z and the posterior log probabilities."""
        h = self.step(h, z, action)
        log_p = self.log_probs(self.posterior(concat([h, obs])))
        return h, self.sample(log_p, rng), log_p

    def imagine(self, h: Tensor, z: Tensor, action: Tensor, rng: Rng) -> tuple[Tensor, Tensor]:
        """Advance without an image: z comes from the prior."""
        h = self.step(h, z, action)
        return h, self.sample(self.log_probs(self.prior(h)), rng)


def kl(log_p: Tensor, log_q: Tensor, groups: int) -> Tensor:
    """KL(p || q) per state, summed over the categorical variables of the state."""
    each = log_p.exp().mul(log_p.sub(log_q)).sum(axis=1)
    return each.reshape(each.shape[0] // groups, groups).sum(axis=1)


def model_loss(
    model: WorldModel, batch: list[Episode], p: Params, rng: Rng
) -> tuple[Tensor, dict[str, float], np.ndarray]:
    """Loss averaged over the steps, its parts, and every posterior state (h, z) as a row."""
    h, z = model.initial(len(batch))
    free, steps = p.f("free_nats"), len(batch[0].obs)
    total = Tensor(0.0)
    parts, states = {"image_loss": 0.0, "kl": 0.0, "reward_loss": 0.0}, []
    for t in range(steps):
        obs = Tensor(np.stack([ep.obs[t] for ep in batch]))
        act = Tensor(np.stack([ep.act[t] for ep in batch]))
        rew = Tensor(np.stack([ep.rew[t] for ep in batch]))
        h, z, post = model.observe(h, z, act, obs, rng)
        prior = model.log_probs(model.prior(h))
        feat = concat([h, z])
        logits = model.decoder(feat)
        image = logits.softplus().sub(obs.mul(logits)).sum(axis=1).mean()  # Bernoulli NLL
        reward = model.reward(feat).sub(rew).square().mean()
        # The prior learns to predict the posterior quickly; the posterior moves toward the
        # prior slowly. Values below `free` give no gradient.
        dyn = kl(post.detach(), prior, model.groups)
        rep = kl(post, prior.detach(), model.groups)
        penalty = dyn.sub(free).relu().add(rep.sub(free).relu().mul(p.f("rep_scale"))).mean()
        total = total.add(image.add(reward).add(penalty))
        parts["image_loss"] += image.item() / steps
        parts["reward_loss"] += reward.item() / steps
        parts["kl"] += float(dyn.data.mean()) / steps
        states.append(feat.data)
    return total.mul(1.0 / steps), parts, np.concatenate(states)


def lambda_returns(
    rewards: np.ndarray, values: np.ndarray, gamma: float, lam: float
) -> np.ndarray:
    """R_t = r_{t+1} + gamma * ((1 - lam) * v_{t+1} + lam * R_{t+1}), bootstrapped at the end.

    `rewards` has shape (H, N) and holds r_1..r_H; `values` has shape (H + 1, N).
    """
    out = np.zeros_like(rewards)
    acc = values[-1]
    for t in range(len(rewards) - 1, -1, -1):
        acc = rewards[t] + gamma * ((1.0 - lam) * values[t + 1] + lam * acc)
        out[t] = acc
    return out


def one_hot(actions: list[int], n: int) -> np.ndarray:
    return np.eye(n)[actions]


def policy_probs(actor: MLP, feat: np.ndarray) -> np.ndarray:
    return Tensor(actor.predict(feat)).softmax().data


class Behaviour:
    """Actor and critic. They only ever see states produced by the world model."""

    def __init__(self, p: Params, feat_dim: int, n_actions: int, rng: Rng) -> None:
        self.p = p
        self.n_actions = n_actions
        self.actor = MLP([feat_dim, p.i("hidden"), n_actions], rng, out_scale=0.01)
        self.critic = MLP([feat_dim, p.i("hidden"), 1], rng, out_scale=0.01)
        self.actor_opt = Adam(self.actor.params, p.f("actor_lr"), max_norm=1.0)
        self.critic_opt = Adam(self.critic.params, p.f("actor_lr"), max_norm=1.0)
        self.spread = 0.0  # running range of the returns

    def act(self, feat: np.ndarray, rng: Rng) -> list[int]:
        return [rng.categorical(row) for row in policy_probs(self.actor, feat).tolist()]

    def train(self, model: WorldModel, starts: np.ndarray, rng: Rng) -> float:
        """Imagine from `starts`, update both networks, return the mean imagined return."""
        p, horizon = self.p, self.p.i("horizon")
        h, z = Tensor(starts[:, : model.deter]), Tensor(starts[:, model.deter :])
        feats, chosen = [starts], list[int]()
        for _ in range(horizon):
            actions = self.act(feats[-1], rng)
            chosen += actions
            h, z = model.imagine(h, z, Tensor(one_hot(actions, self.n_actions)), rng)
            h, z = h.detach(), z.detach()
            feats.append(np.concatenate([h.data, z.data], axis=1))

        rewards = np.stack([model.reward.predict(f)[:, 0] for f in feats[1:]])
        values = np.stack([self.critic.predict(f)[:, 0] for f in feats])
        returns = lambda_returns(rewards, values, p.f("gamma"), p.f("lam"))

        # Dividing by the range of returns, but never by less than 1, lets one entropy
        # coefficient suit both small and large rewards.
        ordered = np.sort(returns.ravel())
        last = len(ordered) - 1
        now = float(ordered[int(0.95 * last)] - ordered[int(0.05 * last)])
        self.spread = 0.99 * self.spread + 0.01 * now
        advantage = (returns - values[:-1]).reshape(-1, 1) / max(1.0, self.spread)

        x = Tensor(np.concatenate(feats[:-1]))
        logits = self.actor(x)
        gain = logits.log_softmax().gather(chosen).mul(Tensor(advantage))
        bonus = categorical_entropy(logits).mul(p.f("entropy"))
        self.actor_opt.step(gain.add(bonus).mean().neg())
        error = self.critic(x).sub(Tensor(returns.reshape(-1, 1)))
        self.critic_opt.step(error.square().mul(0.5).mean())
        return float(returns[0].mean())


def collect(model: WorldModel, behaviour: Behaviour, rng: Rng, explore: bool) -> Episode:
    """One real episode. The policy acts on the filtered latent state, never on pixels."""
    env = Catch()
    obs = env.reset(rng)
    h, z = model.initial(1)
    images, acts, rews = [obs], [[0.0] * env.n_actions], [[0.0]]
    over = False
    while not over:
        if explore:
            action = rng.integer(env.n_actions)
        else:
            h, z, _ = model.observe(h, z, Tensor([acts[-1]]), Tensor([obs]), rng)
            h, z = h.detach(), z.detach()
            action = behaviour.act(np.concatenate([h.data, z.data], axis=1), rng)[0]
        out = env.step([float(action)])
        obs, over = out.obs, out.over
        images.append(obs)
        acts.append(one_hot([action], env.n_actions)[0].tolist())
        rews.append([out.reward])
    return Episode(np.array(images), np.array(acts), np.array(rews))


def open_loop_prediction(model: WorldModel, episode: Episode, rng: Rng) -> np.ndarray:
    """Decoded images when the model sees CONTEXT images and afterwards only the actions."""
    h, z = model.initial(1)
    frames = []
    for t in range(len(episode.obs)):
        action = Tensor(episode.act[t : t + 1])
        if t < CONTEXT:
            h, z, _ = model.observe(h, z, action, Tensor(episode.obs[t : t + 1]), rng)
        else:
            h, z = model.imagine(h, z, action, rng)
        h, z = h.detach(), z.detach()
        frames.append(Tensor(model.decoder.predict(concat([h, z]).data)).sigmoid().data[0])
    return np.array(frames)


def window(episodes: list[Episode], length: int, rng: Rng) -> Episode:
    """A random stretch of a random episode."""
    ep = episodes[rng.integer(len(episodes))]
    at = rng.integer(len(ep.obs) - length + 1)
    return Episode(ep.obs[at : at + length], ep.act[at : at + length], ep.rew[at : at + length])


def run(ctx: RunContext) -> Iterator[Frame]:
    p, rng = ctx.params, ctx.rng()
    model = WorldModel(p, Catch.obs_dim, Catch.n_actions, rng)
    behaviour = Behaviour(p, model.feat_dim, Catch.n_actions, rng)
    model_opt = Adam(model.params, p.f("model_lr"), max_norm=10.0)
    episodes: list[Episode] = []

    for k in range(1, p.i("episodes") + 1):
        warming = k <= p.i("warmup")
        episode = collect(model, behaviour, rng, explore=warming)
        episodes.append(episode)
        predicted = open_loop_prediction(model, episode, rng)
        landed = Catch.ROWS  # images of the first ball, whose path two images determine
        error = np.abs(predicted[CONTEXT:landed] - episode.obs[CONTEXT:landed]).sum(axis=1)
        caught = float((episode.rew > 0.0).sum())
        metrics = {
            "caught": caught / (caught + float((episode.rew < 0.0).sum())),
            "open_loop_error": float(error.mean()),
        }

        if not warming:
            value, sums = 0.0, dict[str, float]()
            for _ in range(p.i("train_steps")):
                batch = [window(episodes, p.i("seq"), rng) for _ in range(p.i("batch"))]
                loss, parts, states = model_loss(model, batch, p, rng)
                model_opt.step(loss)
                pick = [rng.integer(len(states)) for _ in range(p.i("starts"))]
                value += behaviour.train(model, states[pick], rng) / p.i("train_steps")
                for name, x in parts.items():
                    sums[name] = sums.get(name, 0.0) + x / p.i("train_steps")
            metrics |= {**sums, "imagined_return": value}
        yield Frame(
            t=k,
            metrics=metrics,
            arrays={
                "real": [float(x) for x in episode.obs.ravel()],
                "predicted": [float(x) for x in predicted.ravel()],
                "reward": [float(x) for x in episode.rew.ravel()],
            },
        )
