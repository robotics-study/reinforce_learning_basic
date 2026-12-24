from __future__ import annotations

import numpy as np
import pytest
from conftest import Train

from rl.core.rng import Rng
from rl.frontier.common import TinyLM, generate
from rl.frontier.grpo import (
    N_TOKENS,
    advantages,
    question,
    right_answer,
    success_rates,
    verify,
)


def test_questions_and_verifier() -> None:
    assert question(47) == [5, 11, 8, 12]  # 4 + 7 =
    assert right_answer(47) == [2, 2, 0]  # 11
    assert right_answer(23) == [6, 0]  # 5
    assert verify(47, [2, 2, 0]) == 1.0
    assert verify(47, [2, 2]) == 0.0  # never finished
    assert verify(47, [2, 3, 0]) == 0.0


def test_advantages_by_hand() -> None:
    r = [1.0, 0.0, 0.0, 0.0]
    np.testing.assert_allclose(advantages(r, 2, "group", False), [0.5, -0.5, 0.0, 0.0])
    np.testing.assert_allclose(advantages(r, 2, "group", True), [1.0, -1.0, 0.0, 0.0], atol=1e-5)
    np.testing.assert_allclose(advantages(r, 2, "batch", False), [0.75, -0.25, -0.25, -0.25])
    assert advantages(r, 2, "none", True) == r


def test_exact_success_rate_matches_sampling() -> None:
    lm = TinyLM(N_TOKENS, N_TOKENS, 8, 4, 8, Rng(0))
    # Make the answer to 0 + 1 likely enough to be counted.
    lm.net.biases[1].data[0, [0, 2]] = 3.0
    outs = generate(lm, [question(1)] * 4000, 4, Rng(1))
    share = np.mean([verify(1, o) for o in outs])
    assert share > 0.1
    assert abs(success_rates(lm)[1] - share) < 0.03


def test_verifier_feedback_raises_the_success_rate(train: Train) -> None:
    frames = train("grpo", iters=150)
    first, last = frames[0].metrics, frames[-1].metrics
    assert first["train"] < 0.35
    assert last["train"] > 0.55
    assert abs(last["held_out"] - first["held_out"]) < 0.2
    assert sum(frames[0].arrays["held_out"]) == 20.0


@pytest.mark.parametrize("baseline", ["batch", "none"])
def test_other_baselines_run(train: Train, baseline: str) -> None:
    frames = train("grpo", iters=5, pretrain_steps=50, baseline=baseline, held_out=0)
    assert frames[-1].metrics["held_out"] == 0.0
