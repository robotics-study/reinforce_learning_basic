"""Train one algorithm from the command line.

    python -m rl.run q_learning --set alpha=0.2 --seed 3 --frames 200
"""

from __future__ import annotations

import argparse
import json
from itertools import islice

from rl.core.frame import RunContext
from rl.core.params import load_config, resolve
from rl.registry import load_algorithm, sections


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("slug", choices=sorted(sections()))
    ap.add_argument("--set", action="append", default=[], metavar="NAME=VALUE")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--frames", type=int, default=None, help="stop after this many frames")
    ap.add_argument("--every", type=int, default=1, help="print every Nth frame")
    ap.add_argument("--arrays", action="store_true", help="print the scene arrays too")
    args = ap.parse_args(argv)

    overrides: dict[str, object] = {}
    for item in args.set:
        name, _, raw = item.partition("=")
        try:
            overrides[name] = json.loads(raw)
        except json.JSONDecodeError:
            overrides[name] = raw  # a bare word is a string choice
    params = resolve(load_config(sections()[args.slug], args.slug), overrides)
    frames = load_algorithm(args.slug)(RunContext(params, args.seed))
    for k, frame in enumerate(islice(frames, args.frames)):
        if k % args.every == 0:
            row: dict[str, object] = {"t": frame.t, **frame.metrics}
            if args.arrays:
                row.update(frame.arrays)
            print(json.dumps(row))


if __name__ == "__main__":
    main()
