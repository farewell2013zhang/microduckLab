"""t4/loss_onset.py RUN.jsonl: each loss (in view -> out) in follow goals: why at onset (blocked by view blockers /
off the camera axis: head at limit, head lagging the target (|cmd - j| > half view), aim wrong (|truth bearing -
cmd| > half view)), its duration, the truth distance and mover speed at onset, and the act."""
import sys, json, math, numpy as np
H = 13.1 * math.pi / 180
w = lambda a: (a + math.pi) % (2 * math.pi) - math.pi
R = [json.loads(l) for l in open(sys.argv[1]) if '"follow"' in l]
R = [f for f in R if f.get("follow")]
rows = []
for k in range(1, len(R)):
    a, b = R[k - 1]["follow"], R[k]["follow"]
    if not (a.get("in_view") and not b.get("in_view")) or b.get("kind") != "follow" or not b.get("head"):
        continue
    j = k
    while j < len(R) and not R[j]["follow"].get("in_view"): j += 1
    du = R[min(j, len(R) - 1)]["sim_t"] - R[k]["sim_t"]
    hd = b["head"]; e = w(b["brg_t"] - hd["j"])
    if abs(e) <= H: why = "blocked"
    elif abs(hd["cmd"]) >= 1.39 and abs(w(b["brg_t"] - hd["cmd"])) > H: why = "head_limit"
    elif abs(w(b["brg_t"] - hd["cmd"])) <= H: why = "head_lag"
    else: why = "aim_wrong"
    rows.append((why, du, b["dist_t"], b["spd_t"], b.get("act")))
cats = {}
for r in rows: cats.setdefault(r[0], []).append(r)
for c, v in sorted(cats.items()):
    d = [x[1] for x in v]
    print(f"{c:11s} n {len(v):3d}  >10 s {sum(1 for x in d if x > 10):2d}  dur median {np.median(d):5.1f}  dist median {np.median([x[2] for x in v]):.2f}  speed median {np.median([x[3] for x in v]):.2f}  acts {dict((a, sum(1 for x in v if x[4] == a)) for a in set(x[4] for x in v))}")
