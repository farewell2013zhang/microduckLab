"""cellcounts.py RUN OBJ TEND: emulate the SLAM cell evidence (ToF floor zf / hit zh points, camera floor segment
cells, camera thing points) with TRUE poses up to wall time TEND, on the run's map grid (5 cm, via .h2w), for the
cells within 7 cm of the object's position at TEND; apply the grid_rule (2,2) with cam_floor_w=1 and the 17.45 thing
guard (thing guard only counts if the run has thing points). Approximation: true poses instead of SLAM poses."""
import json, sys, numpy as np
G = "/Users/samsung-pc/MicroduckLab/nav_work/nav/g/"
run, obj, tend = sys.argv[1], sys.argv[2], float(sys.argv[3])
tx, ty, d = map(float, open(G + run + ".h2w").read().split(",")); th0 = np.radians(d); C, S = np.cos(th0), np.sin(th0)
def key(w):
    x, y = w[0] - tx, w[1] - ty; mx, my = C * x + S * y, -S * x + C * y
    return (int(np.floor(mx / 0.05)), int(np.floor(my / 0.05)))
R = [json.loads(l) for l in open(G + run + ".jsonl") if l.startswith('{"d_odom')]
M = [json.loads(l) for l in open(G + run + ".mov.jsonl")]; mt = np.array([m["sim_t"] for m in M])
re = [r for r in R if r["t"] <= tend][-1]
q = np.array(M[min(np.searchsorted(mt, re["sim_t"]), len(M) - 1)]["movables"][obj])
cells = {key(q + np.array([dx, dy])) for dx in np.linspace(-0.07, 0.07, 8) for dy in np.linspace(-0.07, 0.07, 8)}
acc = {k: [0, 0, 0, 0, 0] for k in cells}
for r in R:
    if r["t"] > tend: break
    z = r.get("tofz")
    if not z: continue
    x0, y0, a = r["truth"][:3]; c, s = np.cos(a), np.sin(a)
    for kind, idx in (("zf", 0), ("zh", 1), ("zd", 2)):
        for p in z.get(kind, []):
            k = key((x0 + c * p[0] - s * p[1], y0 + s * p[0] + c * p[1]))
            if k in acc: acc[k][idx] += 1
st = np.array([r["sim_t"] for r in R])
for line in open(G + run + ".floor.txt"):
    v = line.split(); ts = float(v[0]); k = int(np.argmin(abs(st - ts)))
    if R[k]["t"] > tend: break
    x0, y0, a = R[k]["truth"][:3]; c, s = np.cos(a), np.sin(a)
    tw = lambda px, py: (x0 + c * px - s * py, y0 + s * px + c * py)
    nn = int(v[1]); seg = np.array(v[2:2 + 4 * nn], float).reshape(-1, 4); seen = set()
    for ax, ay, bx, by in seg:
        L = np.hypot(bx - ax, by - ay); n = max(1, int(np.ceil(L / 0.025)))
        for f in np.linspace(0, 1, n + 1):
            kk = key(tw(ax + f * (bx - ax), ay + f * (by - ay)))
            if kk in acc and kk not in seen: seen.add(kk); acc[kk][3] += 1
    if len(v) > 2 + 4 * nn:
        mm = int(v[2 + 4 * nn]); qq = np.array(v[3 + 4 * nn:3 + 4 * nn + 2 * mm], float).reshape(-1, 2); seen = set()
        for p in qq:
            kk = key(tw(*p))
            if kk in acc and kk not in seen: seen.add(kk); acc[kk][4] += 1
print(f"{run} {obj} at t {tend} (object at {q.round(2).tolist()}): cell [floor, hit, drop, camfloor, thing] -> verdict")
for k, cc in sorted(acc.items()):
    if not any(cc): continue
    ob0 = cc[1] >= 2 and 2 * cc[1] >= cc[0]
    camth = cc[4] >= 2 and 2 * cc[4] >= cc[3]
    clears = ob0 and not camth and 2 * cc[1] < cc[0] + 1.0 * cc[3]
    verdict = "OBSTACLE" if ob0 and not clears else ("cleared by camera" if clears else "floor/unknown")
    mx, my = (k[0] + .5) * 0.05, (k[1] + .5) * 0.05
    w = (C * mx - S * my + tx, S * mx + C * my + ty)
    print(f"  cell world ({w[0]:.3f},{w[1]:.3f}) {cc} -> {verdict}")
