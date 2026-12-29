#!/usr/bin/env python3
"""Turn a clue audit into evidence: how much more each kind of region expects each clue.

Reads logged runs (never the held-out worlds) and writes clue_weights.json.
  python learn_clues.py runs_weights
"""

import collections
import glob
import json
import sys

import numpy as np

KINDS = ("object", "shadow", "reflection", "residual")


def kind_of(q: dict) -> str:
    g = q["ghost_err_deg"]
    if q["bearing_err_deg"] < 5:
        return "object"
    return "shadow" if g.get("shadow", 99) < 2.5 else "reflection" if g.get("mirror", 99) < 2.5 else "residual"


def main() -> None:
    counts = collections.defaultdict(collections.Counter)
    frames = collections.Counter()
    for path in glob.glob(f"{sys.argv[1]}/*.jsonl"):
        for line in open(path):
            q = json.loads(line)
            if q["state"] != "track" or q["bearing_err_deg"] is None:
                continue
            kind = kind_of(q)
            frames[kind] += 1
            for clue, value in {tuple(x) for x in q["clues"]}:
                counts[(clue, value)][kind] += 1
    print(dict(frames))
    weights = {}
    for (clue, value), seen in sorted(counts.items()):
        rate = np.array([(seen[k] + 3.0) / (frames[k] + 6.0) for k in KINDS])  # few samples: stay near even
        weights[f"{clue}|{value}"] = np.round(np.clip(np.log(rate / rate.mean()), -2.0, 2.0), 2).tolist()
    json.dump(weights, open("clue_weights.json", "w"), indent=1)
    for key, value in weights.items():
        print(key.ljust(44), value)


if __name__ == "__main__":
    main()
