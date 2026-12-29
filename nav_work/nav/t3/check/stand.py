"""t3/check/stand.py RUN.jsonl ...: why the robot stands / walks inside follow goals."""
import sys, json, math
from collections import Counter
import numpy as np
for run in sys.argv[1:]:
    R = [json.loads(l) for l in open(run) if l.startswith('{"')]
    F = [f for f in R if f.get("follow") and f["follow"].get("kind") == "follow" and f["follow"].get("act")]
    st = [f["follow"] for f in F if f["follow"]["act"] == "Stand"]
    c = Counter()
    for fo in st:
        e = fo.get("est") or {}
        u = fo.get("unseen", -1)
        if fo["in_view"]: c["in_view"] += 1
        elif u < 2: c["unseen<2s"] += 1
        elif e.get("hold"): c["hold"] += 1
        else: c["unseen>=2s"] += 1
    n = len(st)
    print(run, "Stand frames", n, ", ".join(f"{k} {v/n:.0%}" for k, v in c.most_common()))
    wk = [f for f in F if f["follow"]["act"] == "Walk"]
    nopl = sum(1 for f in wk if not (f.get("nav") or {}).get("planned"))
    print(f"   Walk frames {len(wk)}, with no route (planner stands) {nopl} ({nopl/max(1,len(wk)):.0%}); Walk frames with target truth dist < 2 m {np.mean([0 < f['follow']['dist_t'] < 2 for f in wk]):.0%}")
    sp = [ (f["follow"].get("est") or {}).get("spread", np.nan) for f in F if not f["follow"]["in_view"]]
    sp = np.array(sp, float)
    print(f"   estimate spread when not in view: median {np.nanmedian(sp):.2f} m p90 {np.nanpercentile(sp, 90):.2f}")
    # following episodes: in view vs time since acquisition
    on = [f["follow"] for f in R if f.get("follow")]
    # truth: lateral angular rate of mover seen from robot when in view and dist<1.5
    rates = []
    for a, b in zip(F[:-1], F[1:]):
        if a["follow"]["in_view"] and 0 < a["follow"]["dist_t"] < 1.5 and b["sim_t"] > a["sim_t"]:
            ma, mb, ta, tb = a["follow"]["mover_w"], b["follow"]["mover_w"], a["truth"], b["truth"]
            ba = math.atan2(ma[1]-ta[1], ma[0]-ta[0]); bb = math.atan2(mb[1]-tb[1], mb[0]-tb[0])
            rates.append(abs((bb - ba + math.pi) % (2*math.pi) - math.pi) / (b["sim_t"] - a["sim_t"]))
    if rates:
        r = np.array(rates); print(f"   world bearing rate of mover when in view & < 1.5 m: median {np.median(r):.2f} rad/s, > 0.6 rad/s {np.mean(r > 0.6):.0%}")
