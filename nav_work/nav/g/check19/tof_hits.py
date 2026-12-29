"""tof_hits.py RUN T0 T1 SHAPE CORNERX CORNERY: ToF obstacle points (tofz.zh, robot frame) in T0..T1 that land (truth
pose) within 3 cm of SHAPE: count, time, range, distance of the hit from the given corner; and where the same points
land in the odometry frame relative to the corner mapped with the LAST frame's truth/odom pair (= map position error)."""
import json, sys, math, pickle, numpy as np
run, t0, t1, shape, cx, cy = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), sys.argv[4], float(sys.argv[5]), float(sys.argv[6])
G = "/Users/samsung-pc/MicroduckLab/nav_work/nav/g/"
P = {n: P for n, P, mv in pickle.load(open("/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053/truth_shapes.pkl", "rb"))}[shape]
def dpoly(x, y):
    inside = P[:, 0].min() <= x <= P[:, 0].max() and P[:, 1].min() <= y <= P[:, 1].max()
    best = 9
    for k in range(len(P)):
        a, b = P[k], P[(k + 1) % len(P)]; d = b - a; t = np.clip(((np.array([x, y]) - a) @ d) / (d @ d), 0, 1); q = a + t * d
        best = min(best, math.hypot(x - q[0], y - q[1]))
    return -best if inside else best
F = [json.loads(l) for l in open(G + run + ".jsonl")]
F = [d for d in F if t0 <= d["t"] <= t1]
last = F[-1]; tx, ty, tth = last["truth"]; ox, oy, oth = last["odom"]; a = oth - tth
cxo, cyo = ox + math.cos(a) * (cx - tx) - math.sin(a) * (cy - ty), oy + math.sin(a) * (cx - tx) + math.cos(a) * (cy - ty)
hits, near_floor = [], 0
for d in F:
    z = (d.get("tofz") or {})
    for kind in ("zh", "zf"):
        for x, y in z.get(kind, []):
            for key in ("truth", "odom"):
                pass
            X, Y, T = d["truth"]; wx, wy = X + math.cos(T) * x - math.sin(T) * y, Y + math.sin(T) * x + math.cos(T) * y
            Xo, Yo, To = d["odom"]; qx, qy = Xo + math.cos(To) * x - math.sin(To) * y, Yo + math.sin(To) * x + math.cos(To) * y
            if kind == "zh" and dpoly(wx, wy) < 0.03:
                hits.append((d["t"], math.hypot(x, y), math.hypot(wx - cx, wy - cy), qx - cxo, qy - cyo, wx - cx, wy - cy))
            if kind == "zf" and math.hypot(qx - cxo, qy - cyo) < 0.08 and dpoly(wx, wy) > 0:
                near_floor += 1
print(f"{run} {t0}-{t1}: frames {len(F)}, with tofz {sum(1 for d in F if d.get('tofz'))}; ToF obstacle points on {shape}: {len(hits)}")
if hits:
    h = np.array(hits)
    for lo in np.arange(t0, t1, 5):
        s = h[(h[:, 0] >= lo) & (h[:, 0] < lo + 5)]
        if len(s):
            print(f"  t {lo:.0f}-{lo+5:.0f}: {len(s)} pts, range {s[:,1].min():.2f}-{s[:,1].max():.2f} m, nearest to corner (truth) {100*s[:,2].min():.1f} cm; "
                  f"in odom frame rel. corner mapped now: mean offset ({100*(s[:,3]-s[:,5]).mean():+.1f},{100*(s[:,4]-s[:,6]).mean():+.1f}) cm")
print(f"  floor points within 8 cm of the corner in the odom frame (truth says outside {shape}): {near_floor}")
