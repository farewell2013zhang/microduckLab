"""rep_sum.py RUN K0 K1: from check19/RUN_rep_corner.txt / _rep_pose.txt: per frame the replayed local-map cell at the
true corner, the nearest obstacle cell (centre distance) to the true corner, and plan::nearest-style cell-edge distance
from the odom pose (obstacle cells only; drops not replayed separately)."""
import sys, math, json
run, k0, k1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
D = "/Users/samsung-pc/MicroduckLab/nav_work/nav/g/check19/fp0/"
def load(f):
    S, Q = {}, {}
    for l in open(D + f):
        v = l.split()
        if v[0] == "S": S.setdefault(int(v[1]), []).append((float(v[2]), float(v[3])))
        else: Q[int(v[0])] = (float(v[1]), float(v[2]), v[3])
    return S, Q
Sc, Qc = load(f"{run}_rep_corner.txt"); Sp, Qp = load(f"{run}_rep_pose.txt")
L = open(f"/Users/samsung-pc/MicroduckLab/nav_work/nav/g/x3_{run}L3.jsonl").readlines()
for k in sorted(Qc):
    if not k0 <= k <= k1: continue
    qx, qy, c = Qc[k]; px, py, _ = Qp[k]
    dc = min((math.hypot(x - qx, y - qy) for x, y in Sc.get(k, [])), default=None)
    de = min((math.hypot(max(abs(x - px) - .025, 0), max(abs(y - py) - .025, 0)) for x, y in Sp.get(k, [])), default=None)
    d = json.loads(L[k])
    print(k, f"{d['t']:.2f}", d["mode"][:10], f"corner cell {c}", "nearest obst cell centre to true corner", "none<20cm" if dc is None else f"{100*dc:.1f} cm",
          "| plan::nearest edge from odom pose", "none<20cm" if de is None else f"{100*de:.1f} cm" + (" (<turn_r 13)" if de < .13 else ""))
