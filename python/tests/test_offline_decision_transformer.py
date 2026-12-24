from __future__ import annotations

import numpy as np
from conftest import Train

from rl.core.rng import Rng
from rl.offline.common import Walk
from rl.offline.decision_transformer import DecisionTransformer, Window, returns_to_go


def test_returns_to_go() -> None:
    assert returns_to_go(Walk([0, 1, 2, 3], [0, 0, 0], True)) == [-3, -2, -1]
    assert returns_to_go(Walk([0, 1, 2], [0, 0], False)) == [-32, -31]


def model() -> DecisionTransformer:
    return DecisionTransformer(5, 8, 2, Rng(0))


def test_a_state_token_sees_neither_its_action_nor_the_future() -> None:
    net = model()
    a, _ = net([Window([-3, -2, -1], [0, 1, 2], [0, 1, 2], 0)])
    b, _ = net([Window([-3, -2, -9], [0, 1, 4], [0, 3, 0], 0)])
    np.testing.assert_allclose(a.data[:2], b.data[:2])
    assert np.abs(a.data[2] - b.data[2]).max() > 1e-6


def test_windows_in_a_batch_do_not_mix_and_the_last_action_is_optional() -> None:
    net = model()
    one, two = Window([-2, -1], [0, 1], [2, 3], 4), Window([-3], [3], [], 0)
    both, _ = net([one, two])
    alone, weights = net([two])
    np.testing.assert_allclose(both.data[2], alone.data[0])
    acting, _ = net([Window([-2, -1], [0, 1], [2], 4)])
    np.testing.assert_allclose(both.data[:2], acting.data)
    # Return and state only, and the return token cannot look ahead.
    assert weights.shape == (2, 2) and weights[0, 1] == 0.0
    np.testing.assert_allclose(weights.sum(axis=1), 1.0)


def test_the_requested_return_selects_the_route(train: Train) -> None:
    last = train("decision_transformer", seed=1, updates=400, eval_every=400)[-1]
    assert last.metrics["return_short"] == -13
    assert last.metrics["return_dead"] < -30
    assert last.arrays["path_short"][-1] == 7
    assert last.arrays["path_dead"][-1] == 41
    np.testing.assert_allclose(sum(last.arrays["attention_short"]), 1.0)


def test_without_the_return_every_request_gives_the_same_walk(train: Train) -> None:
    frames = train(
        "decision_transformer", condition=False, shortcut=False, updates=40, eval_every=20, batch=4
    )
    for f in frames:
        assert f.arrays["path_short"] == f.arrays["path_long"] == f.arrays["path_dead"]
    assert frames[-1].metrics["loss"] < np.log(4)
