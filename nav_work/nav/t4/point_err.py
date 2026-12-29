"""t4/point_err.py RUN.jsonl ...: camera pointing error |truth bearing - camera axis| (camera = body + measured head;
head fixed runs: body) in follow goals, for frames seen within 0.3 s / unseen 0.3-2 s, by truth distance band."""
import sys, json, math, numpy as np
w = lambda a: (a + math.pi) % (2 * math.pi) - math.pi
for run in sys.argv[1:]:
    R = [json.loads(l) for l in open(run) if '"follow"' in l]
    out = {}
    for f in R:
        fo = f.get("follow") or {}
        if fo.get("kind") != "follow" or "brg_t" not in fo: continue
        u = fo.get("unseen", -1)
        if u < 0: continue
        cam = (fo.get("head") or {}).get("j", 0.0)
        e = abs(w(fo["brg_t"] - cam)); d = fo["dist_t"]
        k = ("seen" if u < 0.3 else "u0.3-2" if u < 2 else None)
        if k is None: continue
        b = "<1m" if d < 1 else "1-2.5m" if d < 2.5 else ">2.5m"
        out.setdefault((k, b), []).append(e)
    s = "  ".join(f"{k[0]} {k[1]} n{len(v)} med {np.degrees(np.median(v)):.0f} in13 {np.mean(np.array(v) < math.radians(13.1)):.0%}" for k, v in sorted(out.items()))
    print(run.split("/")[-1][:-6], s)
