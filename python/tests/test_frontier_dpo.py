from __future__ import annotations

import numpy as np
from conftest import Train

from rl.core.rng import Rng
from rl.frontier.common import TinyLM, clone, log_softmax
from rl.frontier.dpo import preference_loss, string_scores
from rl.nn.optim import Adam
from rl.nn.tensor import Tensor


def test_losses_by_hand() -> None:
    good, bad = Tensor([[1.0]]), Tensor([[-1.0]])
    assert np.isclose(preference_loss("dpo", good, bad, 0.5, 0.0).item(), np.log(1 + np.exp(-1.0)))
    assert np.isclose(preference_loss("ipo", good, bad, 0.5, 0.0).item(), 1.0)
    simpo = preference_loss("simpo", good, bad, 0.5, 1.0).item()
    assert np.isclose(simpo, np.log(1 + np.exp(-(2.0 / 0.5 - 1.0))))


def test_minimum_is_the_closed_form_optimum() -> None:
    """pi*(y) is proportional to pi_ref(y) * exp(r(y) / beta)."""
    rng = Rng(0)
    reference = TinyLM(3, 3, 1, 4, 16, rng)
    policy = clone(reference, rng)
    strings = [[0], [1], [2]]  # one-token strings, so everything can be enumerated
    reward, beta = np.log([1.0, 3.0, 9.0]), 0.7
    # Odds of 3 and 9 between the rewards give exact Bradley-Terry counts out of 4 and 10.
    pairs = []
    for i, j, wins, losses in [(1, 0, 15, 5), (2, 1, 15, 5), (2, 0, 18, 2)]:
        pairs += [(strings[i], strings[j])] * wins + [(strings[j], strings[i])] * losses
    opt = Adam(policy.params, 0.01)
    for _ in range(1500):
        good = string_scores("dpo", policy, reference, [w for w, _ in pairs])
        bad = string_scores("dpo", policy, reference, [lose for _, lose in pairs])
        opt.step(preference_loss("dpo", good, bad, beta, 0.0))
    ref = np.exp(log_softmax(reference.predict([[3]])))[0]
    want = ref * np.exp(reward / beta)
    got = np.exp(log_softmax(policy.predict([[3]])))[0]
    np.testing.assert_allclose(got, want / want.sum(), atol=0.005)


def test_learns_the_preference_while_the_data_becomes_less_likely(train: Train) -> None:
    frames = train("dpo", steps=600, report_every=50)
    first, last = frames[0].metrics, frames[-1].metrics
    assert last["gold"] > first["gold"] + 0.8
    assert last["dispreferred"] < last["preferred"] < 0.0


def test_other_losses_run(train: Train) -> None:
    for loss in ("ipo", "simpo"):
        frames = train("dpo", steps=100, report_every=100, loss=loss, beta=0.2)
        assert frames[-1].metrics["gold"] > frames[0].metrics["gold"]
