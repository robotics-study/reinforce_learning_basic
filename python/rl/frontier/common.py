"""A toy language model and the clipped policy loss shared by the pages of this section.

The model is a toy: a vocabulary of about a dozen tokens, a window of a few tokens, one
hidden layer. It samples, scores, and fine-tunes strings through the same operations as a
large model, so the algorithms can be read and watched in full.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from rl.core.rng import Rng
from rl.nn.layers import MLP, copy_params, uniform_param
from rl.nn.optim import Adam
from rl.nn.tensor import Tensor

Tokens = list[int]
END = 0


class TinyLM:
    """Next-token network over the last `window` tokens (the design of Bengio et al., 2003).

    With `n_out` = 1 the same network serves as a critic over partial strings.
    """

    def __init__(
        self, n_tokens: int, n_out: int, window: int, embed: int, hidden: int, rng: Rng
    ) -> None:
        self.n_tokens = n_tokens
        self.window = window
        self.embed = embed
        # The extra row embeds the padding that stands before the first token.
        self.table = uniform_param(n_tokens + 1, embed, 0.5, rng)
        self.net = MLP([window * embed, hidden, n_out], rng, "tanh", 0.1)

    @property
    def params(self) -> list[Tensor]:
        return [self.table, *self.net.params]

    def context(self, tokens: Tokens) -> Tokens:
        tail = tokens[-self.window :]
        return [self.n_tokens] * (self.window - len(tail)) + tail

    def __call__(self, contexts: Sequence[Tokens]) -> Tensor:
        flat = [tok for c in contexts for tok in c]
        return self.net(self.table.rows(flat).reshape(len(contexts), self.window * self.embed))

    def predict(self, contexts: Sequence[Tokens]) -> np.ndarray:
        rows = self.table.data[np.asarray(contexts, dtype=np.int64)]
        return self.net.predict(rows.reshape(len(contexts), self.window * self.embed))


def log_softmax(x: np.ndarray) -> np.ndarray:
    z = x - x.max(axis=1, keepdims=True)
    out: np.ndarray = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    return out


def generate(lm: TinyLM, prompts: Sequence[Tokens], max_new: int, rng: Rng) -> list[Tokens]:
    """One sampled continuation per prompt. Each ends with END or at `max_new` tokens."""
    outs: list[Tokens] = [[] for _ in prompts]
    active = list(range(len(prompts)))
    for _ in range(max_new):
        contexts = [lm.context(prompts[i] + outs[i]) for i in active]
        probs = np.exp(log_softmax(lm.predict(contexts)))
        for i, row in zip(active, probs, strict=True):
            outs[i].append(rng.categorical(row.tolist()))
        active = [i for i in active if outs[i][-1] != END]
        if not active:
            break
    return outs


class TokenBatch:
    """Every generated token of a batch as one row: its context, itself, and its string."""

    def __init__(self, lm: TinyLM, prompts: Sequence[Tokens], outs: Sequence[Tokens]) -> None:
        self.contexts: list[Tokens] = []
        self.targets: list[int] = []
        self.owner: list[int] = []
        self.last: list[bool] = []
        for i, (prompt, out) in enumerate(zip(prompts, outs, strict=True)):
            for k, tok in enumerate(out):
                self.contexts.append(lm.context(prompt + out[:k]))
                self.targets.append(tok)
                self.owner.append(i)
                self.last.append(k == len(out) - 1)
        self.n_strings = len(outs)

    def log_probs(self, lm: TinyLM) -> Tensor:
        """Differentiable log-probability of each token, one per row."""
        return lm(self.contexts).log_softmax().gather(self.targets)

    def log_probs_fixed(self, lm: TinyLM) -> np.ndarray:
        """The same numbers without a graph."""
        table = log_softmax(lm.predict(self.contexts))
        out: np.ndarray = table[np.arange(len(self.targets)), self.targets][:, None]
        return out

    def per_string(self, weights: Sequence[float] | None = None) -> Tensor:
        """Matrix that adds token rows up into strings, each string scaled by its weight."""
        m = np.zeros((self.n_strings, len(self.owner)))
        for row, i in enumerate(self.owner):
            m[i, row] = 1.0 if weights is None else weights[i]
        return Tensor(m)


def fit_corpus(
    lm: TinyLM, draw: Callable[[], tuple[Tokens, Tokens]], steps: int, batch: int, lr: float
) -> None:
    """Supervised training on (prompt, continuation) pairs: maximum likelihood."""
    opt = Adam(lm.params, lr)
    for _ in range(steps):
        pairs = [draw() for _ in range(batch)]
        data = TokenBatch(lm, [p for p, _ in pairs], [o for _, o in pairs])
        opt.step(data.log_probs(lm).mean().neg())


def clone(lm: TinyLM, rng: Rng) -> TinyLM:
    """A second network with the same weights."""
    hidden, n_out = lm.net.weights[0].shape[1], lm.net.weights[1].shape[1]
    out = TinyLM(lm.n_tokens, n_out, lm.window, lm.embed, hidden, rng)
    copy_params(out.params, lm.params)
    return out


def clipped_objective(log_p: Tensor, old: np.ndarray, adv: np.ndarray, clip: float) -> Tensor:
    """PPO's per-sample objective min(ratio * A, clip(ratio) * A), to be maximized."""
    ratio = log_p.sub(Tensor(old)).exp()
    a = Tensor(adv)
    return ratio.mul(a).minimum(ratio.clip(1.0 - clip, 1.0 + clip).mul(a))


def standardized(x: Sequence[float]) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    out: np.ndarray = (a - a.mean()) / (a.std() + 1e-8)
    return out


# --- the toy language of the preference pages (rlhf, dpo) ---------------------------------
WORDS = ["<end>", "the", "robot", "arm", "moves", "stops", "now", "fast", "slowly", "safely",
         "please"]
THE, FAST, SAFELY, PLEASE = 1, 7, 9, 10
NOUNS, VERBS, ADVERBS = (2, 3), (4, 5), (6, 7, 8, 9)


def corpus_sentence(rng: Rng) -> Tokens:
    """[please] the noun verb [adverb] [adverb] <end>, with two different adverbs."""
    s = [PLEASE] if rng.uniform() < 0.3 else []
    s += [THE, NOUNS[rng.integer(2)], VERBS[rng.integer(2)]]
    order = rng.permutation(len(ADVERBS))
    s += [ADVERBS[k] for k in order[: rng.integer(3)]]
    return [*s, END]


def is_grammatical(s: Tokens) -> bool:
    body = s[1:] if s and s[0] == PLEASE else s
    return (
        len(body) >= 4 and body[-1] == END and body[0] == THE
        and body[1] in NOUNS and body[2] in VERBS and all(t in ADVERBS for t in body[3:-1])
    )


def true_score(s: Tokens) -> float:
    """What the simulated annotator really wants. The learner never reads this function."""
    words = [t for t in s if t != END]
    score = 1.5 * (SAFELY in words) + 1.0 * (s[0] == PLEASE) - 1.5 * (FAST in words)
    score -= 1.0 * (len(words) - len(set(words)))
    return score - (0.0 if is_grammatical(s) else 2.0)


def annotate(a: Tokens, b: Tokens, rng: Rng) -> tuple[Tokens, Tokens]:
    """(preferred, rejected), drawn from the Bradley-Terry model on the true scores."""
    p = 1.0 / (1.0 + float(np.exp(true_score(b) - true_score(a))))
    return (a, b) if rng.uniform() < p else (b, a)


def preference_pairs(lm: TinyLM, n: int, max_new: int, rng: Rng) -> list[tuple[Tokens, Tokens]]:
    """Two samples of the reference model per comparison, labelled by the annotator."""
    outs = generate(lm, [[] for _ in range(2 * n)], max_new, rng)
    return [annotate(outs[2 * k], outs[2 * k + 1], rng) for k in range(n)]


def padded(outs: Sequence[Tokens], width: int) -> list[float]:
    """Strings as one flat array for the scene, -1 after the last token."""
    return [float(t) for s in outs for t in s + [-1] * (width - len(s))]
