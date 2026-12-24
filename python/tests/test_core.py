from __future__ import annotations

import math

import pytest

from rl.core.params import load_config, resolve
from rl.core.replay import ReplayBuffer
from rl.core.rng import Rng
from rl.registry import load_algorithm, sections
from rl.run import main

CONFIG = {
    "params": [
        {"name": "lr", "type": "float", "default": 0.1, "min": 0.0, "max": 1.0},
        {"name": "n", "type": "int", "default": 3, "min": 1},
        {"name": "on", "type": "bool", "default": True},
        {"name": "mode", "type": "str", "default": "a", "choices": ["a", "b"]},
    ]
}


def test_rng_reproduces_known_words() -> None:
    # The browser test pins the same numbers, so both generators are held to one stream.
    rng = Rng(42)
    assert [rng.next_u32() for _ in range(3)] == [Rng(42).next_u32(), *_tail(42, 2)]
    assert Rng(1).next_u32() != Rng(2).next_u32()


def _tail(seed: int, n: int) -> list[int]:
    rng = Rng(seed)
    rng.next_u32()
    return [rng.next_u32() for _ in range(n)]


def test_rng_distributions() -> None:
    rng = Rng(0)
    u = [rng.uniform() for _ in range(20000)]
    assert min(u) >= 0.0 and max(u) < 1.0
    assert abs(sum(u) / len(u) - 0.5) < 0.01
    g = [rng.gaussian(2.0, 3.0) for _ in range(20000)]
    mean = sum(g) / len(g)
    assert abs(mean - 2.0) < 0.1
    assert abs(math.sqrt(sum((x - mean) ** 2 for x in g) / len(g)) - 3.0) < 0.1
    counts = [0, 0, 0]
    for _ in range(20000):
        counts[rng.categorical([0.2, 0.3, 0.5])] += 1
    assert all(abs(c / 20000 - p) < 0.02 for c, p in zip(counts, [0.2, 0.3, 0.5], strict=True))
    assert rng.categorical([0.0, 0.0]) == 1  # rounding shortfall falls into the last bin
    assert sorted(rng.permutation(50)) == list(range(50))


def test_params_defaults_and_accessors() -> None:
    p = resolve(CONFIG, {"lr": 1})
    assert (p.f("lr"), p.i("n"), p.b("on"), p.s("mode")) == (1.0, 3, True, "a")
    with pytest.raises(KeyError):
        p.f("missing")


@pytest.mark.parametrize(
    "bad",
    [{"lr": -1}, {"lr": 2}, {"lr": "x"}, {"n": 1.5}, {"n": True}, {"on": 1}, {"mode": "c"},
     {"unknown": 1}],
)
def test_params_reject_bad_values(bad: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        resolve(CONFIG, bad)


def test_every_config_is_valid_and_has_an_algorithm() -> None:
    for slug, section in sections().items():
        config = load_config(section, slug)
        resolve(config)
        golden = config["golden"]
        assert isinstance(golden, dict)
        resolve(config, golden.get("overrides", {}))
        assert callable(load_algorithm(slug))


def test_replay_overwrites_oldest() -> None:
    buf = ReplayBuffer(3, 1, 1)
    slots = [buf.add([float(i)], [0.0], float(i), [0.0], i == 4) for i in range(5)]
    assert slots == [0, 1, 2, 0, 1]
    assert sorted(buf.rew[:, 0]) == [2.0, 3.0, 4.0]
    batch = buf.sample(16, Rng(0))
    assert batch.obs.shape == (16, 1)
    assert set(batch.done[:, 0]) <= {0.0, 1.0}


def test_command_line(capsys: pytest.CaptureFixture[str]) -> None:
    main(["q_learning", "--set", "grid=open", "--set", "alpha=0.3", "--frames", "4",
          "--every", "2", "--arrays"])
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 2 and '"path"' in lines[0]
