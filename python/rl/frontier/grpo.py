"""Group Relative Policy Optimization (Shao et al., 2024) on one-digit addition.

A toy model is first fitted to addition examples whose answers are mostly wrong. GRPO then
improves it with a verifier that only says whether a sampled answer is right.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence

import numpy as np

from rl.core.frame import Frame, RunContext
from rl.core.params import Params
from rl.core.rng import Rng
from rl.frontier.common import (
    END,
    TinyLM,
    TokenBatch,
    Tokens,
    clipped_objective,
    clone,
    fit_corpus,
    generate,
    padded,
)
from rl.nn.optim import Adam
from rl.nn.tensor import Tensor

# Token 0 ends a string, tokens 1 to 10 are the digits 0 to 9.
PLUS, EQUALS, N_TOKENS = 11, 12, 13
QUESTIONS = 100  # question 10 * a + b asks for a + b
MAX_NEW = 4
SHOWN = 8


def question(index: int) -> Tokens:
    return [index // 10 + 1, PLUS, index % 10 + 1, EQUALS]


def answer(value: int) -> Tokens:
    digits = [value] if value < 10 else [value // 10, value % 10]
    return [d + 1 for d in digits] + [END]


def right_answer(index: int) -> Tokens:
    return answer(index // 10 + index % 10)


def verify(index: int, output: Tokens) -> float:
    """1 if the whole output is the right answer, otherwise 0."""
    return 1.0 if output == right_answer(index) else 0.0


def noisy_example(p: Params, rng: Rng) -> tuple[Tokens, Tokens]:
    """A question with the right answer at a fixed rate, otherwise a random number."""
    index = rng.integer(QUESTIONS)
    easy = index // 10 + index % 10 < 10
    if rng.uniform() < p.f("easy_rate" if easy else "hard_rate"):
        return question(index), right_answer(index)
    return question(index), answer(rng.integer(19))


def advantages(rewards: Sequence[float], group: int, baseline: str, scale: bool) -> list[float]:
    """Reward minus baseline, optionally divided by the spread of the same set of rewards."""
    if baseline == "none":
        return list(rewards)
    size = group if baseline == "group" else len(rewards)
    out: list[float] = []
    for start in range(0, len(rewards), size):
        part = np.asarray(rewards[start : start + size])
        centered = part - part.mean()
        out += (centered / (part.std() + 1e-6) if scale else centered).tolist()
    return out


def success_rates(lm: TinyLM) -> np.ndarray:
    """Exact probability of the right answer for every question, without sampling."""
    data = TokenBatch(
        lm, [question(k) for k in range(QUESTIONS)], [right_answer(k) for k in range(QUESTIONS)]
    )
    out: np.ndarray = np.exp((data.per_string().data @ data.log_probs_fixed(lm))[:, 0])
    return out


def run(ctx: RunContext) -> Iterator[Frame]:
    p, rng = ctx.params, ctx.rng()
    group, n_questions, beta = p.i("group"), p.i("questions"), p.f("beta")

    base = TinyLM(N_TOKENS, N_TOKENS, 4 + MAX_NEW, p.i("embed"), p.i("hidden"), rng)
    fit_corpus(base, lambda: noisy_example(p, rng), p.i("pretrain_steps"), 64, 0.005)
    policy = clone(base, rng)
    opt = Adam(policy.params, p.f("lr"), 1.0)

    order = rng.permutation(QUESTIONS)
    held_out, train = order[: p.i("held_out")], order[p.i("held_out") :]
    is_held_out = [1.0 if k in held_out else 0.0 for k in range(QUESTIONS)]
    for it in range(p.i("iters") + 1):
        asked = [train[rng.integer(len(train))] for _ in range(n_questions)]
        index = [q for q in asked for _ in range(group)]
        prompts = [question(q) for q in index]
        outs = generate(policy, prompts, MAX_NEW, rng)
        rewards = [verify(q, o) for q, o in zip(index, outs, strict=True)]
        wins = [sum(rewards[g : g + group]) for g in range(0, len(rewards), group)]
        data = TokenBatch(policy, prompts, outs)
        old, ref = data.log_probs_fixed(policy), data.log_probs_fixed(base)
        rate = success_rates(policy)
        shown = [k * group for k in range(min(SHOWN, n_questions))]
        yield Frame(
            t=it,
            metrics={
                "train": float(rate[train].mean()),
                "held_out": float(rate[held_out].mean()) if held_out else 0.0,
                "informative": sum(0 < w < group for w in wins) / n_questions,
                "kl": float((old - ref).sum()) / len(outs),
            },
            arrays={
                "rate": rate.tolist(),
                "held_out": is_held_out,
                "questions": [float(index[k]) for k in shown],
                "strings": padded([outs[k] for k in shown], MAX_NEW),
                "rewards": [rewards[k] for k in shown],
            },
        )

        adv = advantages(rewards, group, p.s("baseline"), p.b("scale_std"))
        per_token = np.array([[adv[i]] for i in data.owner])
        # Mean over the tokens of an answer, then over the answers.
        weigh = data.per_string([1.0 / len(o) for o in outs])
        for _ in range(p.i("epochs")):
            log_p = data.log_probs(policy)
            log_ratio = Tensor(ref).sub(log_p)
            # Schulman's estimator of KL(policy || base): nonnegative for every token.
            kl = log_ratio.exp().sub(log_ratio).sub(1.0)
            gain = clipped_objective(log_p, old, per_token, p.f("clip"))
            opt.step(weigh.matmul(gain.sub(kl.mul(beta))).mean().neg())
