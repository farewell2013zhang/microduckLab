"""t4/why_out.py RUN.jsonl: for follow-goal frames, why the mover is not in view: blocked (truth view blockers, the
in_view false although |bearing - head| < half view), off the camera axis (|truth bearing - measured head| > half view)
split by whether the head command is at its limit, by act, and by seen recently."""
import sys, json, math, numpy as np
H = 13.1 * math.pi / 180
w = lambda a: (a + math.pi) % (2 * math.pi) - math.pi
R = [json.loads(l) for l in open(sys.argv[1]) if '"follow"' in l]
R = [f for f in R if f.get("follow") and f["follow"].get("kind") == "follow" and f["follow"].get("head")]
c = {}
off = []
for f in R:
    fo = f["follow"]; hd = fo["head"]
    if fo["in_view"]: k = "in_view"
    else:
        e = w(fo["brg_t"] - hd["j"])
        if abs(e) <= H: k = "blocked"
        else:
            k = "off_axis" + ("_atlim" if abs(hd["cmd"]) >= 1.39 else "") + ("_seen<2s" if 0 <= fo.get("unseen", 99) < 2 else "_unseen")
            off.append(abs(e))
    a = fo.get("act")
    c.setdefault(k, {}); c[k][a] = c[k].get(a, 0) + 1
n = len(R)
for k, v in sorted(c.items()):
    print(f"{k:28s} {sum(v.values())/n:6.1%}  " + ", ".join(f"{a} {m}" for a, m in sorted(v.items(), key=lambda x: -x[1])))
if off: print("off-axis |error| p25/50/75 deg", np.percentile(np.degrees(off), [25, 50, 75]).round(0))
