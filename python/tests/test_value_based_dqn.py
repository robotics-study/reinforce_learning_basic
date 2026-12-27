from __future__ import annotations

import numpy as np
from conftest import Train

from rl.nn.tensor import Tensor
from rl.value_based.common import huber


def test_huber_loss_and_gradient() -> None:
    e = Tensor([[0.5], [3.0], [-2.0]], requires_grad=True)
    loss = huber(e)
    assert np.isclose(loss.item(), (0.125 + 2.5 + 1.5) / 3)
    loss.backward()
    assert e.grad is not None
    np.testing.assert_allclose(e.grad[:, 0] * 3, [0.5, 1.0, -1.0])


def test_learns_to_balance(train: Train) -> None:
    frames = train("dqn", steps=12000)
    returns = [f.metrics["return"] for f in frames]
    assert np.mean(returns[:20]) < 40
    # The end of the run counts, not the best moment of it.
    assert np.mean(returns[-10:]) > 170
    assert abs(frames[-1].metrics["mean_q"]) < 1.0  # a policy that never falls is worth 0


def test_ablation_switches_run(train: Train) -> None:
    assert train("dqn", steps=800, use_replay=False, use_target=False, lr_decay=False)


def test_reward_choice_sets_the_reference_value(train: Train) -> None:
    assert train("dqn", frames=1)[0].metrics["no_failure_value"] == 0.0
    assert np.isclose(train("dqn", frames=1, reward="step")[0].metrics["no_failure_value"], 100.0)
