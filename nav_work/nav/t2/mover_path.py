"""t2/mover_path.py SEED "x,y,yaw_deg"(robot start) OUT.json [DURATION_S] - design 055 T2: a scripted mover for the twin
(DUCK_SIM_MOVER). A cat-sized box (0.45 x 0.20 x 0.25 m) on true walkable floor (clearance >= 0.15 m), starting
1.5-4 m from the robot start in clear view (view blockers = truth geoms with top >= 0.25 m), standing still until
t = 20 s (the robot boots), then routes to random reachable points 1-6 m away at 0.3-1.2 m/s per leg, stopping 2-15 s at
half of them. Times are simulation seconds (body_server data.time)."""
import sys, json, math, heapq, pickle
import numpy as np, cv2
seed, start_s, out = int(sys.argv[1]), sys.argv[2], sys.argv[3]
dur = float(sys.argv[4]) if len(sys.argv) > 4 else 1800.0
rng = np.random.default_rng(seed)
D53 = "/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053/"
T = np.load(D53 + "truth_map.npz")
occ, drop, r, x0, y0 = T["occ"].astype(bool), T["drop"].astype(bool), float(T["res"]), float(T["x0"]), float(T["y0"])
heights = json.load(open(D53 + "truth_heights.json")); shapes = pickle.load(open(D53 + "truth_shapes.pkl", "rb"))
VR = 0.02; vw, vh = int(9.0 / VR), int(7.0 / VR); view = np.zeros((vh, vw), np.uint8)
for name, poly, mv in shapes:
    hb = heights.get(name)
    if hb is None or hb[1] < 0.25 or hb[0] > 0.2: continue
    cv2.fillPoly(view, [np.round((poly - [x0, y0]) / VR).astype(np.int32)], 1)
view = view.astype(bool)
def blocked(a, b):
    n = int(max(abs(b[0] - a[0]), abs(b[1] - a[1])) / (VR * 0.5)) + 1
    for k in range(1, n):
        f = k / n; i = int((a[0] + f * (b[0] - a[0]) - x0) / VR); j = int((a[1] + f * (b[1] - a[1]) - y0) / VR)
        if 0 <= i < vw and 0 <= j < vh and view[j, i]: return True
    return False
GR = 0.05
dist = cv2.distanceTransform((~(occ | drop)).astype(np.uint8), cv2.DIST_L2, 5) * r
walk = cv2.resize((dist >= 0.15).astype(np.uint8), (int(9.0 / GR), int(7.0 / GR)), interpolation=cv2.INTER_NEAREST).astype(bool)
gh, gw = walk.shape
def cell(p): return int((p[1] - y0) / GR), int((p[0] - x0) / GR)
def ctr(c): return [x0 + (c[1] + .5) * GR, y0 + (c[0] + .5) * GR]
def route(a, b):
    sa, sb = cell(a), cell(b)
    if not walk[sa] or not walk[sb]: return None
    g = {sa: 0.0}; prev = {}; q = [(0.0, sa)]
    while q:
        d, c = heapq.heappop(q)
        if c == sb: break
        if d > g.get(c, 1e9): continue
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                if di == dj == 0: continue
                n = (c[0] + di, c[1] + dj)
                if 0 <= n[0] < gh and 0 <= n[1] < gw and walk[n]:
                    nd = d + math.hypot(di, dj)
                    if nd < g.get(n, 1e9): g[n] = nd; prev[n] = c; heapq.heappush(q, (nd, n))
    if sb not in g: return None
    p = [sb]
    while p[-1] != sa: p.append(prev[p[-1]])
    return [ctr(c) for c in p[::-1]]
rs = [float(v) for v in start_s.split(",")]
wi = np.argwhere(walk)
for _ in range(20000):
    p = ctr(wi[rng.integers(len(wi))]); d = math.hypot(p[0] - rs[0], p[1] - rs[1])
    # also >= 0.5 m from the robot's whole start footprint
    if 1.5 < d < 4.0 and not blocked(rs, p): start = p; break
t = 20.0; pos = start; tr = [(0.0, *start), (t, *start)]
while t < dur:
    for _ in range(500):
        goal = ctr(wi[rng.integers(len(wi))])
        if 1.0 < math.hypot(goal[0] - pos[0], goal[1] - pos[1]) < 6.0:
            pa = route(pos, goal)
            if pa: break
    v = rng.uniform(0.3, 1.2)
    for a, b in zip(pa[:-1], pa[1:]):
        t += math.hypot(b[0] - a[0], b[1] - a[1]) / v; tr.append((t, *b))
    pos = pa[-1]
    if rng.random() < 0.5:
        t += rng.uniform(2, 15); tr.append((t, *pos))
A = np.array(tr)
json.dump({"size": [0.45, 0.20, 0.25], "t": A[:, 0].round(3).tolist(), "x": A[:, 1].round(4).tolist(), "y": A[:, 2].round(4).tolist(),
           "seed": seed, "start": start}, open(out, "w"))
print(out, "start", np.round(start, 2), "points", len(A), "end t %.0f" % A[-1, 0])
