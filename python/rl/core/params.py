"""Hyperparameters declared in configs/<section>/<slug>.json.

The browser imports the same JSON files, so a default or a range is written only once.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

ParamValue = float | int | bool | str
CONFIG_DIR = Path(__file__).resolve().parents[3] / "configs"


@dataclass(frozen=True)
class Params:
    values: Mapping[str, ParamValue]

    def _get(self, name: str) -> ParamValue:
        if name not in self.values:
            raise KeyError(f"parameter '{name}' is not declared")
        return self.values[name]

    def f(self, name: str) -> float:
        return float(self._get(name))

    def i(self, name: str) -> int:
        return int(self._get(name))

    def b(self, name: str) -> bool:
        return bool(self._get(name))

    def s(self, name: str) -> str:
        return str(self._get(name))


def _check(spec: Mapping[str, object], value: object) -> ParamValue:
    name, kind = spec["name"], spec["type"]
    if kind == "bool":
        if not isinstance(value, bool):
            raise ValueError(f"{name}: expected a bool, got {value!r}")
        return value
    if kind == "str":
        choices = spec.get("choices")
        if not isinstance(value, str) or (isinstance(choices, list) and value not in choices):
            raise ValueError(f"{name}: {value!r} is not one of {choices}")
        return value
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name}: expected a number, got {value!r}")
    if kind == "int" and value != int(value):
        raise ValueError(f"{name}: expected an integer, got {value!r}")
    low, high = spec.get("min"), spec.get("max")
    if isinstance(low, (int, float)) and value < low:
        raise ValueError(f"{name}: {value} is below the minimum {low}")
    if isinstance(high, (int, float)) and value > high:
        raise ValueError(f"{name}: {value} is above the maximum {high}")
    return int(value) if kind == "int" else float(value)


def resolve(config: Mapping[str, object], overrides: Mapping[str, object] | None = None) -> Params:
    """Defaults from a config document with overrides applied, all range-checked."""
    specs = config["params"]
    assert isinstance(specs, list)
    extra = dict(overrides or {})
    values = {s["name"]: _check(s, extra.pop(s["name"], s["default"])) for s in specs}
    if extra:
        raise ValueError(f"unknown parameters: {sorted(extra)}")
    return Params(values)


def load_config(section: str, slug: str) -> dict[str, object]:
    doc: dict[str, object] = json.loads((CONFIG_DIR / section / f"{slug}.json").read_text())
    return doc
