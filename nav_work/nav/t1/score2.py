"""t1/score2.py SUFFIX - all six scenarios: estimate (EST SUFFIX) vs naive "last seen" by state.
mode err = main-mode error; naive err = error of the last right sighting's true position (generous baseline);
m05 = particle weight within 0.5 m of the truth (search value); naive m05 = a uniform disk of radius max(0.5, 0.75 dt)
around the last sighting (0 if the truth is outside it)."""
import sys, json, math, numpy as np
suf = sys.argv[1]; pre = sys.argv[2] if len(sys.argv) > 2 else "x3"
res = {}
for s in range(8, 14):
    G = [json.loads(l) for l in open(f"t1/x3_s{s}_t{s}.jsonl" if pre == "x3" else f"t1/f_s{s}.jsonl")]
    E = [json.loads(l) for l in open(f"t1/x3_s{s}_t{s}.{suf}.jsonl" if pre == "x3" else f"t1/f_s{s}.{suf}.jsonl")]
    last = lastt = None
    for g, e in zip(G, E):
        tr = g["truth_tgt"]
        if g["obs"] and not g["obs"].get("wrong"):
            last, lastt = tr, g["t"]
        if not e["active"]:
            continue
        em = math.hypot(e["mode"][0] - tr[0], e["mode"][1] - tr[1])
        if g["obs"]:
            k = "wrong lock" if g["obs"].get("wrong") else "seen"
            res.setdefault(k, []).append((em, np.nan, e["m05"], np.nan)); continue
        if last is None:
            continue
        dt = g["t"] - lastt
        b = "<5s" if dt < 5 else "5-15s" if dt < 15 else "15-60s" if dt < 60 else ">60s"
        k = ("hold " if e["hold"] else "lost ") + b
        en = math.hypot(last[0] - tr[0], last[1] - tr[1])
        rr = max(0.5, 0.75 * dt)
        nm = min(1.0, 0.25 / rr ** 2) if en < rr else 0.0
        res.setdefault(k, []).append((em, en, e["m05"], nm))
print(f"{'state':14s} {'frames':>7s} {'mode err':>9s} {'naive err':>9s} {'m05':>6s} {'naive m05':>9s}")
for k in ["seen", "wrong lock"] + [f"{a} {b}" for a in ("hold", "lost") for b in ("<5s", "5-15s", "15-60s", ">60s")]:
    if k not in res: continue
    a = np.array(res[k])
    print(f"{k:14s} {len(a):7d} {np.median(a[:,0]):9.2f} {np.nanmedian(a[:,1]) if k not in ('seen','wrong lock') else float('nan'):9.2f} {np.mean(a[:,2]):6.2f} {np.nanmean(a[:,3]) if k not in ('seen','wrong lock') else float('nan'):9.2f}")
