"""Write the first frames of every algorithm for the browser parity check.

Each config names a short run under "golden". document/scripts/check-parity.mjs replays
the same run with the TypeScript engine and compares every number.

    PYTHONPATH=python python tools/export_golden.py [slug ...]
"""

from __future__ import annotations

import json
import sys
from itertools import islice
from pathlib import Path

from rl.core.frame import RunContext
from rl.core.params import load_config, resolve
from rl.registry import load_algorithm, sections

OUT = Path(__file__).resolve().parents[1] / "document" / "scripts" / "golden"


def export(slug: str, section: str) -> None:
    config = load_config(section, slug)
    golden = config["golden"]
    assert isinstance(golden, dict)
    seed = int(golden.get("seed", 1))
    ctx = RunContext(resolve(config, golden.get("overrides", {})), seed)
    frames = [
        {"t": f.t, "metrics": f.metrics, "arrays": f.arrays}
        for f in islice(load_algorithm(slug)(ctx), int(golden["frames"]))
    ]
    overrides = golden.get("overrides", {})
    doc = {"section": section, "seed": seed, "overrides": overrides, "frames": frames}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{slug}.json").write_text(json.dumps(doc) + "\n")
    print(f"{slug}: {len(frames)} frames")


if __name__ == "__main__":
    known = sections()
    for name in sys.argv[1:] or sorted(known):
        export(name, known[name])
