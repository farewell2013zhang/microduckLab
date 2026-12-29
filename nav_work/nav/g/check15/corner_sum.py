"""corner_sum.py RUN FEED OUT_A OUT_B: per frame, obstacle cells (replayed map) mapped back to truth, those within
0.15 m of the corner and on/adjacent (<=3 cm) to truth-occupied space; compare two replays."""
import json, math, sys, numpy as np, collections
run, feed, fa, fb = sys.argv[1:5]
T = np.load("/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053/truth_map.npz")
occ, res, x0, y0 = T["occ"], float(T["res"]), float(T["x0"]), float(T["y0"])
def occd(x, y, r=0.03):
    for dx in np.arange(-r, r + 1e-9, res):
        for dy in np.arange(-r, r + 1e-9, res):
            a, b = int((y + dy - y0) / res), int((x + dx - x0) / res)
            if 0 <= a < occ.shape[0] and 0 <= b < occ.shape[1] and occ[a, b]: return True
    return False
CX, CY = 3.006, 2.003
G = "/Users/samsung-pc/MicroduckLab/nav_work/nav/g/"
P = {}
for k, l in enumerate(open(G + run + ".jsonl")):
    if k < 16900 or k > 17200 or not l.startswith('{"d_odom'): continue
    d = json.loads(l); P[k] = (d["odom"], d["truth"], d["t"], d["mode"][:12], d["vx"], d["vyaw"])
def load(f):
    D = collections.defaultdict(list)
    for l in open(f):
        _, k, x, y = l.split(); k = int(k)
        if k not in P: continue
        o, tr = P[k][0], P[k][1]
        dx, dy = float(x) - o[0], float(y) - o[1]; c, s = math.cos(o[2]), math.sin(o[2])
        rx, ry = c * dx + s * dy, -s * dx + c * dy; c, s = math.cos(tr[2]), math.sin(tr[2])
        wx, wy = tr[0] + c * rx - s * ry, tr[1] + s * rx + c * ry
        if math.hypot(wx - CX, wy - CY) <= 0.15 and occd(wx, wy): D[k].append((round(wx, 3), round(wy, 3)))
    return D
A, B = load(fa), load(fb)
for k in sorted(P):
    if k % 5 == 0 or 17135 <= k <= 17150:
        tr = P[k][1]
        print(k, round(P[k][2], 2), P[k][3], "truth", [round(v, 3) for v in tr], "dcorner", round(math.hypot(tr[0] - CX, tr[1] - CY), 3),
              "he0", len(A[k]), "he2", len(B[k]), "he0:", A[k][:4], "he2:", B[k][:4])
