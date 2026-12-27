"""Direct Preference Optimization (Rafailov et al., 2023) on the toy language of rlhf.py.

The reference model and the comparisons are built as in RLHF. No reward model is trained
and no string is sampled for learning: the policy is fitted to the comparisons directly.
"""

from __future__ import annotations

from collections.abc import Iterator

from rl.core.frame import Frame, RunContext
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
from rl.nn.optim import Adam
from rl.nn.tensor import Tensor

SHOWN = 8  # strings sent to the scene


def preference_loss(kind: str, good: Tensor, bad: Tensor, beta: float, margin: float) -> Tensor:
    """Mean loss over comparisons, one row each.

    For dpo and ipo the inputs are log pi(y) - log pi_ref(y). For simpo they are the mean
    log-probability per token under the policy alone.
    """
    gap = good.sub(bad)
    if kind == "dpo":  # -log sigmoid(beta * gap)
        return gap.mul(-beta).softplus().mean()
    if kind == "ipo":  # regression of the gap to 1 / (2 beta) (Azar et al., 2023)
        return gap.sub(1.0 / (2.0 * beta)).square().mean()
    # simpo: -log sigmoid(gap / beta - margin) (Meng et al., 2024)
    return gap.mul(-1.0 / beta).add(margin).softplus().mean()


def string_scores(
    kind: str, policy: TinyLM, reference: TinyLM, strings: list[Tokens]
) -> Tensor:
    """The implicit reward of each string, up to the factor beta."""
    data = TokenBatch(policy, [[] for _ in strings], strings)
    if kind == "simpo":
        return data.per_string([1.0 / len(s) for s in strings]).matmul(data.log_probs(policy))
    ratio = data.log_probs(policy).sub(Tensor(data.log_probs_fixed(reference)))
    return data.per_string().matmul(ratio)


def mean_log_ratio(policy: TinyLM, reference: TinyLM, strings: list[Tokens]) -> float:
    data = TokenBatch(policy, [[] for _ in strings], strings)
    gap = data.log_probs_fixed(policy) - data.log_probs_fixed(reference)
    return float(gap.sum()) / len(strings)


def run(ctx: RunContext) -> Iterator[Frame]:
    p, rng = ctx.params, ctx.rng()
    size = (p.i("window"), p.i("embed"), p.i("hidden"))
    kind, beta, max_new = p.s("loss"), p.f("beta"), p.i("max_new")
    n_eval = p.i("eval_strings")

    reference = TinyLM(len(WORDS), len(WORDS), *size, rng)
    fit_corpus(reference, lambda: ([], corpus_sentence(rng)), p.i("pretrain_steps"), 32, 0.01)
    pairs = preference_pairs(reference, p.i("pairs"), max_new, rng)
    policy = clone(reference, rng)
    opt = Adam(policy.params, p.f("lr"), 1.0)

    # A fixed subset is enough to follow how likely the data itself becomes.
    preferred_probe = [w for w, _ in pairs[:n_eval]]
    dispreferred_probe = [lose for _, lose in pairs[:n_eval]]
    for step in range(p.i("steps") + 1):
        if step % p.i("report_every") == 0:
            outs = generate(policy, [[] for _ in range(n_eval)], max_new, rng)
            yield Frame(
                t=step,
                metrics={
                    "gold": sum(gold_score(s) for s in outs) / n_eval,
                    "kl": mean_log_ratio(policy, reference, outs),
                    "preferred": mean_log_ratio(policy, reference, preferred_probe),
                    "dispreferred": mean_log_ratio(policy, reference, dispreferred_probe),
                },
                arrays={
                    "strings": padded(outs[:SHOWN], max_new),
                    "gold_scores": [gold_score(s) for s in outs[:SHOWN]],
                },
            )
        batch = [pairs[rng.integer(len(pairs))] for _ in range(p.i("batch"))]
        good = string_scores(kind, policy, reference, [w for w, _ in batch])
        bad = string_scores(kind, policy, reference, [lose for _, lose in batch])
        opt.step(preference_loss(kind, good, bad, beta, p.f("margin")))
