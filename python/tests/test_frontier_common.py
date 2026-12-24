from __future__ import annotations

import numpy as np

from rl.core.rng import Rng
from rl.frontier.common import (
    END,
    TinyLM,
    TokenBatch,
    annotate,
    clone,
    corpus_sentence,
    fit_corpus,
    generate,
    is_grammatical,
    log_softmax,
    padded,
    true_score,
)
from rl.nn.objectives import clipped_objective, standardized
from rl.nn.tensor import Tensor

THE, ROBOT, MOVES, FAST, SAFELY, PLEASE = 1, 2, 4, 7, 9, 10


def test_context_pads_on_the_left() -> None:
    lm = TinyLM(5, 5, 3, 2, 4, Rng(0))
    assert lm.context([]) == [5, 5, 5]
    assert lm.context([1, 2, 3, 4]) == [2, 3, 4]


def test_token_log_probs_match_the_chain_rule() -> None:
    lm = TinyLM(4, 4, 3, 2, 6, Rng(1))
    data = TokenBatch(lm, [[3], []], [[1, 2, END], [2, END]])
    assert data.owner == [0, 0, 0, 1, 1]
    assert data.last == [False, False, True, False, True]
    by_hand = []
    for context, tok in [([3], 1), ([3, 1], 2), ([3, 1, 2], END), ([], 2), ([2], END)]:
        by_hand.append(log_softmax(lm.predict([lm.context(context)]))[0, tok])
    np.testing.assert_allclose(data.log_probs(lm).data[:, 0], by_hand)
    np.testing.assert_allclose(data.log_probs_fixed(lm)[:, 0], by_hand)
    total = data.per_string().matmul(data.log_probs(lm)).data[:, 0]
    np.testing.assert_allclose(total, [sum(by_hand[:3]), sum(by_hand[3:])])
    mean = data.per_string([1 / 3, 1 / 2]).data @ data.log_probs_fixed(lm)
    np.testing.assert_allclose(mean[:, 0], [np.mean(by_hand[:3]), np.mean(by_hand[3:])])


def test_generation_stops_at_the_end_token_or_the_limit() -> None:
    outs = generate(TinyLM(4, 4, 3, 2, 6, Rng(1)), [[] for _ in range(50)], 5, Rng(2))
    for s in outs:
        assert END not in s[:-1]
        assert s[-1] == END or len(s) == 5
    assert generate(TinyLM(4, 4, 3, 2, 6, Rng(1)), [], 5, Rng(2)) == []


def test_pretraining_teaches_the_grammar() -> None:
    rng = Rng(0)
    assert all(is_grammatical(corpus_sentence(rng)) for _ in range(200))
    lm = TinyLM(11, 11, 5, 8, 32, rng)
    before = generate(lm, [[] for _ in range(200)], 10, rng)
    fit_corpus(lm, lambda: ([], corpus_sentence(rng)), 300, 32, 0.01)
    after = generate(lm, [[] for _ in range(200)], 10, rng)
    assert np.mean([is_grammatical(s) for s in before]) < 0.05
    assert np.mean([is_grammatical(s) for s in after]) > 0.8


def test_clone_is_equal_and_independent() -> None:
    lm = TinyLM(4, 4, 3, 2, 6, Rng(1))
    twin = clone(lm, Rng(9))
    np.testing.assert_array_equal(lm.predict([[1, 2, 3]]), twin.predict([[1, 2, 3]]))
    twin.params[0].data = twin.params[0].data + 1.0
    assert not np.allclose(lm.predict([[1, 2, 3]]), twin.predict([[1, 2, 3]]))


def test_true_score_by_hand() -> None:
    assert true_score([THE, ROBOT, MOVES, END]) == 0.0
    assert true_score([PLEASE, THE, ROBOT, MOVES, SAFELY, END]) == 2.5
    assert true_score([THE, ROBOT, MOVES, FAST, END]) == -1.5
    assert true_score([THE, ROBOT, MOVES, SAFELY, SAFELY, END]) == 0.5
    assert true_score([SAFELY, END]) == -0.5  # not a sentence


def test_annotator_follows_bradley_terry() -> None:
    good, bad = [THE, ROBOT, MOVES, SAFELY, END], [THE, ROBOT, MOVES, END]
    rng = Rng(0)
    share = np.mean([annotate(good, bad, rng)[0] == good for _ in range(4000)])
    assert abs(share - 1 / (1 + np.exp(-1.5))) < 0.02


def test_clipped_objective_by_hand() -> None:
    log_p = Tensor(np.log([[2.0], [2.0], [0.5]]), requires_grad=True)
    out = clipped_objective(log_p, np.zeros((3, 1)), np.array([[1.0], [-1.0], [1.0]]), 0.2)
    np.testing.assert_allclose(out.data[:, 0], [1.2, -2.0, 0.5])
    out.sum().backward()
    assert log_p.grad is not None
    np.testing.assert_allclose(log_p.grad[:, 0], [0.0, -2.0, 0.5])  # no gain beyond the clip


def test_small_helpers() -> None:
    z = standardized([1.0, 2.0, 3.0])
    assert abs(z.mean()) < 1e-12 and abs(z.std() - 1.0) < 1e-6
    assert padded([[1, 0], [2]], 3) == [1.0, 0.0, -1.0, 2.0, -1.0, -1.0]
