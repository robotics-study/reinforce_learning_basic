"""RLHF (Christiano et al., 2017; Ziegler et al., 2019; Ouyang et al., 2022) on a toy language.

A reference model is fitted to a corpus, a reward model is fitted to pairwise comparisons
of its samples, and PPO then maximizes the learned reward minus a KL penalty.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence

import numpy as np

from rl.core.frame import Frame, RunContext
from rl.core.returns import gae
from rl.core.rng import Rng
from rl.frontier.common import (
    WORDS,
    TinyLM,
    TokenBatch,
    Tokens,
    clone,
    corpus_sentence,
    fit_corpus,
    generate,
    gold_score,
    padded,
    preference_pairs,
)
from rl.nn.layers import MLP
from rl.nn.objectives import clipped_objective, standardized
from rl.nn.optim import Adam
from rl.nn.tensor import Tensor

SHOWN = 8  # strings sent to the scene


def word_counts(strings: Sequence[Tokens]) -> np.ndarray:
    out = np.zeros((len(strings), len(WORDS)))
    for i, s in enumerate(strings):
        for tok in s:
            out[i, tok] += 1.0
    return out


class RewardModel:
    """Scalar score of a string, computed from its word counts.

    It cannot see word order and has only met strings of the reference model, so it is an
    imperfect proxy in the same way that a real reward model is.
    """

    def __init__(self, hidden: int, rng: Rng) -> None:
        self.net = MLP([len(WORDS), hidden, 1], rng)
        self.mean, self.std = 0.0, 1.0

    def fit(self, pairs: Sequence[tuple[Tokens, Tokens]], steps: int, lr: float) -> float:
        """Minimize -log sigmoid(r(preferred) - r(dispreferred)); return the training accuracy."""
        good = Tensor(word_counts([w for w, _ in pairs]))
        bad = Tensor(word_counts([lose for _, lose in pairs]))
        opt = Adam(self.net.params, lr)
        for _ in range(steps):
            opt.step(self.net(bad).sub(self.net(good)).softplus().mean())
        margin = self.net.predict(good.data) - self.net.predict(bad.data)
        # Comparisons fix the reward only up to a constant. Centering it keeps the critic small.
        self.mean = float(np.concatenate([self.net.predict(good.data),
                                          self.net.predict(bad.data)]).mean())
        return float((margin > 0.0).mean())

    def score(self, strings: Sequence[Tokens]) -> list[float]:
        return [float(v) - self.mean for v in self.net.predict(word_counts(strings))[:, 0]]


def run(ctx: RunContext) -> Iterator[Frame]:
    p, rng = ctx.params, ctx.rng()
    size = (p.i("window"), p.i("embed"), p.i("hidden"))
    n, max_new, beta = p.i("batch"), p.i("max_new"), p.f("beta")
    prompts: list[Tokens] = [[] for _ in range(n)]

    reference = TinyLM(len(WORDS), len(WORDS), *size, rng)
    fit_corpus(reference, lambda: ([], corpus_sentence(rng)), p.i("pretrain_steps"), 32, 0.01)
    model = RewardModel(p.i("rm_hidden"), rng)
    pairs = preference_pairs(reference, p.i("pairs"), max_new, rng)
    accuracy = model.fit(pairs, p.i("rm_steps"), p.f("rm_lr"))

    policy = clone(reference, rng)
    critic = TinyLM(len(WORDS), 1, *size, rng)
    opt, critic_opt = Adam(policy.params, p.f("lr"), 1.0), Adam(critic.params, p.f("lr"), 1.0)
    for it in range(p.i("iters") + 1):
        outs = generate(policy, prompts, max_new, rng)
        data = TokenBatch(policy, prompts, outs)
        old, ref = data.log_probs_fixed(policy), data.log_probs_fixed(reference)
        scores = model.score(outs)
        log_ratio = (old - ref)[:, 0]
        yield Frame(
            t=it,
            metrics={
                "proxy": sum(scores) / n,
                "gold": sum(gold_score(s) for s in outs) / n,
                "kl": float(log_ratio.sum()) / n,
                "rm_accuracy": accuracy,
            },
            arrays={
                "strings": padded(outs[:SHOWN], max_new),
                "proxy_scores": scores[:SHOWN],
                "gold_scores": [gold_score(s) for s in outs[:SHOWN]],
            },
        )

        # The reward model gives one score, at the last token. The KL penalty is per token.
        rewards = [
            -beta * float(lr_t) + (scores[i] if last else 0.0)
            for lr_t, i, last in zip(log_ratio, data.owner, data.last, strict=True)
        ]
        values = [float(v) for v in critic.predict(data.contexts)[:, 0]]
        following = [0.0 if last else values[k + 1] for k, last in enumerate(data.last)]
        adv = gae(rewards, values, following, data.last, data.last, 1.0, p.f("lam"))
        targets = Tensor(np.array([[a + v] for a, v in zip(adv, values, strict=True)]))
        scaled = standardized(adv)[:, None]
        for _ in range(p.i("epochs")):
            gain = clipped_objective(data.log_probs(policy), old, scaled, p.f("clip"))
            opt.step(gain.mean().neg())
            critic_opt.step(critic(data.contexts).sub(targets).square().mean())
