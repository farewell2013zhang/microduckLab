"""t4/retention_d.py GROUP_GLOB...: pooled 'still in view 3 s later' by truth distance band (<1, 1-2.5, >2.5 m),
for follow-goal frames in view, one line per argument (a shell glob of runs)."""
import sys, json, glob, numpy as np
for g in sys.argv[1:]:
    acc = {}
    for run in sorted(glob.glob(g)):
        R = [json.loads(l) for l in open(run) if '"follow"' in l]
        R = [f for f in R if f.get("follow") and "in_view" in f["follow"]]
        if not R: continue
        t = np.array([f["sim_t"] for f in R]); iv = np.array([bool(f["follow"]["in_view"]) for f in R])
        d = np.array([f["follow"].get("dist_t", -1) for f in R]); fol = np.array([f["follow"].get("kind") == "follow" for f in R])
        k = np.searchsorted(t, t + 3.0).clip(0, len(t) - 1)
        for name, m in (("<1m", d < 1), ("1-2.5m", (d >= 1) & (d < 2.5)), (">2.5m", d >= 2.5)):
            mm = iv & fol & m & (t + 3 <= t[-1])
            a = acc.setdefault(name, [0, 0]); a[0] += int(iv[k][mm].sum()); a[1] += int(mm.sum())
    print(g.split("/")[-1], "  ".join(f"{n} {v[0] / max(v[1], 1):.0%} (n{v[1]})" for n, v in acc.items()))
