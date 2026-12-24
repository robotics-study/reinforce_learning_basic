import numpy as np
import pytest

from rl.core.frame import Frame, RunContext
from rl.core.params import ParamValue, load_config, resolve
from rl.robotics.go2_walk import Normalizer, run


def frames(seed: int = 1, **overrides: ParamValue) -> list[Frame]:
    return list(run(RunContext(resolve(load_config("robotics", "go2_walk"), overrides), seed)))


def test_normalizer_matches_numpy() -> None:
    data = np.random.default_rng(0).normal(3.0, 2.0, (200, 4))
    stats = Normalizer(4)
    for row in data:
        stats.add(row)
    mean, scale = stats.snapshot()
    assert mean[:3] == pytest.approx(data.mean(0)[:3])
    assert scale[:3] == pytest.approx(data.std(0)[:3])
    assert (mean[3], scale[3]) == (0.0, 1.0)


def test_robot_learns_to_walk_forward() -> None:
    out = frames(steps=70000, horizon=120)
    first, last = out[0].metrics, out[-1].metrics
    assert abs(first["distance"]) < 0.3
    assert last["distance"] > 0.5 * last["goal"]
    assert last["return"] > first["return"]


def test_same_seed_repeats_the_run() -> None:
    small: dict[str, ParamValue] = {"steps": 200, "horizon": 10, "directions": 2, "elite": 1}
    a, b = frames(3, **small), frames(3, **small)
    assert [f.metrics for f in a] == [f.metrics for f in b]
    assert a[-1].arrays["poses"] == b[-1].arrays["poses"]


def test_switches_run() -> None:
    for extra in ({"gait": False}, {"joints": True}, {"reward": "exp"}):
        out = frames(steps=100, horizon=10, directions=2, elite=2, **extra)
        assert len(out[0].arrays["poses"]) == 10 * 13 * 7


def test_fallen_robot_stops_early() -> None:
    # Huge weights throw the robot over within a rollout.
    out = frames(steps=2000, horizon=100, directions=4, elite=4, sigma=1.0, lr=1.0)
    assert min(f.metrics["seconds"] for f in out) < 2.0
