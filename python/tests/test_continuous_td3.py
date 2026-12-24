from __future__ import annotations

import numpy as np
from conftest import Train


def test_learns_the_swing_up(train: Train) -> None:
    returns = [f.metrics["return"] for f in train("td3", seed=2, steps=5200, eval_every=400)]
    assert returns[0] < -100
    assert np.mean(returns[-2:]) > -30


def test_bias_is_prediction_minus_observation(train: Train) -> None:
    for f in train("td3", steps=400, warmup=100, eval_every=100):
        m = f.metrics
        assert np.isclose(m["bias"], m["predicted"] - m["observed"])


def test_delay_postpones_the_first_actor_update(train: Train) -> None:
    kw = {"steps": 104, "warmup": 100, "eval_every": 1}
    before, *rest = train("td3", policy_delay=3, **kw)[100:]
    maps = [f.arrays["policy"] for f in rest]
    assert maps[0] == before.arrays["policy"] and maps[1] == before.arrays["policy"]
    assert maps[2] != before.arrays["policy"]


def test_every_switch_changes_the_run(train: Train) -> None:
    kw = {"steps": 200, "warmup": 60, "eval_every": 200}
    base = train("td3", **kw)[-1].metrics["predicted"]
    for change in ({"twin_critics": False}, {"target_noise": 0.0}, {"policy_delay": 1}):
        assert train("td3", **kw, **change)[-1].metrics["predicted"] != base
