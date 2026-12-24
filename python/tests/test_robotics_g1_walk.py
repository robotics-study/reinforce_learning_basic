import pytest

from rl.core.frame import Frame, RunContext
from rl.core.params import ParamValue, load_config, resolve
from rl.robotics.g1_walk import WalkPolicy, run


def frames(**overrides: ParamValue) -> list[Frame]:
    return list(run(RunContext(resolve(load_config("robotics", "g1_walk"), overrides), 0)))


def test_walks_at_the_requested_speed_and_survives_a_push() -> None:
    out = frames()
    assert out[-1].t == 500
    assert not any(f.metrics["fell"] for f in out)
    assert out[-1].metrics["speed"] == pytest.approx(0.6, abs=0.15)


def test_stays_upright_and_slow_when_asked_to_stand() -> None:
    out = frames(forward=0.0, push_at=0)
    assert not any(f.metrics["fell"] for f in out)
    assert abs(out[-1].metrics["speed"]) < 0.25


def test_hard_push_ends_the_run() -> None:
    out = frames(push=3.0, push_at=50)
    assert out[-1].metrics["fell"] == 1.0
    assert out[-1].t < 500


def test_poses_cover_every_step() -> None:
    out = frames(steps=70)
    assert [f.t for f in out] == [50, 70]
    assert sum(len(f.arrays["poses"]) for f in out) == (70 + 1) * 30 * 7


def test_snapshots_get_longer_training() -> None:
    steps = [WalkPolicy(k).steps for k in range(4)]
    assert steps == sorted(steps)
    assert WalkPolicy(-1).steps == steps[-1]
