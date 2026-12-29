"""reach.py RUN FX FY TX TY [world]: emulate the twin explore route grid on the final SLAM grid (walked->floor,
<=3-cell obstacle clusters -> SMALL passable unless a cell has thing>=2 (keep)), and report reachability from F to T
at inflate 0.13/0.10/0.05 (unknown passable) for variants: A as run, B no keep, C no keep + thing>=2 obstacle cells
cleared. Also the widest-path clearance (max inflate still connecting). Coordinates in world if 'world' given."""
import json, sys, numpy as np, cv2, heapq
G = "/Users/samsung-pc/MicroduckLab/nav_work/nav/g/"
run = sys.argv[1]; F = list(map(float, sys.argv[2:4])); Tt = list(map(float, sys.argv[4:6])); world = len(sys.argv) > 6
tx, ty, d = map(float, open(G + run + ".h2w").read().split(",")); th = np.radians(d); c, s = np.cos(th), np.sin(th)
def w2m(p): x, y = p[0] - tx, p[1] - ty; return [c * x + s * y, -s * x + c * y]
if world: F, Tt = w2m(F), w2m(Tt)
b = open(G + run + ".jsonl.slam.grid", "rb").read(); nl = b.index(b"\n"); h = json.loads(b[:nl])
W, H, res, x0, y0 = h["w"], h["h"], h["res"], h["x0"], h["y0"]
g0 = np.frombuffer(b[nl + 1:], np.uint8).reshape(H, W).copy()
import os
wk = np.frombuffer(open(G + run + ".jsonl.slam.walk", "rb").read(), np.uint8).reshape(H, W) > 0 if os.path.exists(G + run + ".jsonl.slam.walk") else np.zeros((H, W), bool)
thing = np.frombuffer(open(G + run + ".jsonl.slam.thing", "rb").read(), np.uint8).reshape(H, W) if os.path.exists(G + run + ".jsonl.slam.thing") else np.zeros((H, W), np.uint8)
def cell(p): return int((p[1] - y0) / res), int((p[0] - x0) / res)
def build(variant):
    g = g0.copy(); g[(g == 1) & wk] = 0
    if variant == "C": g[(g == 1) & (thing >= 2)] = 0
    n, lab, st, _ = cv2.connectedComponentsWithStats((g == 1).astype(np.uint8), connectivity=8)
    sizes = st[:, 4]
    kept = np.zeros(n)
    if variant == "A":
        for k in np.unique(lab[(thing >= 2) & (g == 1)]): kept[k] = 1
    small = (sizes <= 3) & (kept == 0); small[0] = False
    g[small[lab]] = 5
    return g
def dist(g):
    ob = g == 1
    return cv2.distanceTransform((~ob).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE) * res
def ok(g, dob, inf):
    ddr = cv2.distanceTransform((g != 2).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE) * res
    pas = (g != 2) & (ddr >= np.where(wk, inf, inf + 0.08) + res / 2) & ((dob >= inf + res / 2) | wk) & ~((g == 1) & ~wk)
    _, lab = cv2.connectedComponents(pas.astype(np.uint8), connectivity=4)
    a, bb = cell(F), cell(Tt)
    return lab[a] != 0 and lab[a] == lab[bb], pas[a], pas[bb]
for v in "ABC":
    g = build(v); dob = dist(g)
    r = [ok(g, dob, i) for i in (0.13, 0.10, 0.05)]
    lo, hi = 0.0, 0.3
    if not ok(g, dob, 0.0)[0]: crit = None
    else:
        for _ in range(20):
            m = (lo + hi) / 2
            lo, hi = (m, hi) if ok(g, dob, m)[0] else (lo, m)
        crit = round(lo, 3)
    print(run, v, "reach@0.13/0.10/0.05", [x[0] for x in r], "start/target passable", r[0][1:], "max inflate connecting", crit)
