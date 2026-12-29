"""t3/check/losses.py RUN.jsonl ...: each in-view -> out-of-view transition inside follow goals: cause at the moment
(blocked / out of view), act, truth distance, held, and the following time until in view again."""
import sys, json, math
from collections import Counter
import numpy as np
for run in sys.argv[1:]:
    R = [json.loads(l) for l in open(run) if l.startswith('{"')]
    W = [f for f in R if f.get("follow") and f["follow"].get("kind") == "follow" and f["follow"].get("act")]
    out = []
    for k in range(1, len(W)):
        a, b = W[k - 1]["follow"], W[k]["follow"]
        if a["in_view"] and not b["in_view"] and W[k]["sim_t"] - W[k - 1]["sim_t"] < 0.5:
            j = k
            while j < len(W) and not W[j]["follow"]["in_view"]: j += 1
            dur = (W[j]["sim_t"] if j < len(W) else W[-1]["sim_t"]) - W[k]["sim_t"]
            cause = "blocked" if abs(b["brg_t"]) <= math.radians(13.1) else ("close<0.6" if b["dist_t"] < 0.6 else "fov")
            out.append((cause, b["act"], a["act"], b["dist_t"], bool((b.get("est") or {}).get("hold")), dur))
    long = [o for o in out if o[5] > 10]
    print(f"{run}: losses in follow {len(out)}; >10 s {len(long)}; causes all {dict(Counter(o[0] for o in out))}; >10 s causes {dict(Counter(o[0] for o in long))}; >10 s prev act {dict(Counter(o[2] for o in long))}; held at loss {sum(o[4] for o in long)}")
