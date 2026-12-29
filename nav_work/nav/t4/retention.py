"""t4/retention.py RUN.jsonl ...: how well the view is kept once the mover is in view (independent of finding it
again): over follow-goal frames in view at t, the share still in view at t + 1 s / 3 s / 10 s, and the median
length of in-view spells (closing gaps < 0.3 s)."""
import sys, json, numpy as np, bisect
for run in sys.argv[1:]:
    R = [json.loads(l) for l in open(run) if '"follow"' in l]
    R = [f for f in R if f.get("follow") and "in_view" in f["follow"]]
    if not R: print(run, "no follow frames"); continue
    t = np.array([f["sim_t"] for f in R]); iv = np.array([bool(f["follow"]["in_view"]) for f in R])
    fol = np.array([f["follow"].get("kind") == "follow" for f in R])
    out = []
    for h in (1.0, 3.0, 10.0):
        k = np.searchsorted(t, t + h).clip(0, len(t) - 1)
        m = iv & fol & (t + h <= t[-1])
        out.append(iv[k][m].mean() if m.any() else float("nan"))
    sp = []; s0 = None; last = None
    for ti, v, fo in zip(t, iv, fol):
        if v and fo:
            if s0 is None or ti - last > 0.3: 
                if s0 is not None: sp.append(last - s0)
                s0 = ti
            last = ti
    if s0 is not None: sp.append(last - s0)
    print(f"{run.split('/')[-1][:-6]:12s} kept 1 s {out[0]:.0%}  3 s {out[1]:.0%}  10 s {out[2]:.0%}  spells {len(sp)} median {np.median(sp) if sp else 0:.1f} s  p90 {np.percentile(sp, 90) if sp else 0:.1f} s")
