"""compare.py TAG [REF_TAGS...]: lock / outline / not-object / wrong-dir per run and set means, against baseline 039
(seq039bTF, held039bTF, spd_realU) or the given reference folders' tags; scores as track_sim.summarise."""
import json, sys, numpy as np
from pathlib import Path
D = Path(__file__).resolve().parents[3] / "data"
tag = sys.argv[1]
REF = {"seq": "seq039bTF", "held": "held039bTF", "real": "spd_realU"}


def score(p):
    R = [json.loads(l) for l in open(p)]
    tr = [r for r in R if r["u"] is not None and r["state"] == "track"]
    n = len(R)
    return dict(lock=100 * sum(r["bearing_err_deg"] < 3 for r in tr) / n,
                outl=100 * sum(r["mask_extra"] is not None and r["mask_extra"] <= 0.25 and r["mask_cover"] >= 0.6 for r in R) / n,
                notobj=sum(r["mask_extra"] is not None and r["mask_extra"] > 0.35 for r in R),
                wrong=sum(r["bearing_err_deg"] > 5 for r in tr), ms=float(np.median([r["tracker_ms"] for r in R])))


for k, ref in REF.items():
    rows = []
    for p in sorted((D / f"{tag}_{k}").glob("*.jsonl")):
        q = D / ref / p.name
        if q.exists():
            rows.append((p.stem, score(q), score(p)))
    if not rows:
        continue
    print(f"== {k} ({len(rows)})  baseline 039 | {tag}   lock / outline / not-object / wrong-dir / ms")
    for name, a, b in rows:
        print(f"{name:32s} {a['lock']:5.1f} {a['outl']:5.1f} {a['notobj']:4d} {a['wrong']:4d} {a['ms']:6.0f} | {b['lock']:5.1f} {b['outl']:5.1f} {b['notobj']:4d} {b['wrong']:4d} {b['ms']:6.1f}")
    m = lambda i, f: np.mean([r[i][f] for r in rows]) if f in ("lock", "outl", "ms") else sum(r[i][f] for r in rows)
    print(f"{'MEAN/SUM':32s} {m(1,'lock'):5.1f} {m(1,'outl'):5.1f} {m(1,'notobj'):4d} {m(1,'wrong'):4d} {m(1,'ms'):6.0f} | {m(2,'lock'):5.1f} {m(2,'outl'):5.1f} {m(2,'notobj'):4d} {m(2,'wrong'):4d} {m(2,'ms'):6.1f}")
