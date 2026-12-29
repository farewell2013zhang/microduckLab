"""s35_maps.py RUN T_LIST...: wardrobe event. Each panel: local-map snapshot at the end of the goal running at that
time, placed with the odom->truth transform of the frame at the snapshot time; truth occ black; robot footprints
(truth) at chosen times; logged zh hits of frames within +-0.3 s of the panel time (truth pose, noisy SLAM copy)."""
import json, sys, numpy as np, cv2, math
from pathlib import Path
G = Path("/Users/samsung-pc/MicroduckLab/nav_work/nav/g"); OUT = G / "check10"
run = sys.argv[1]
cx, cy = float(sys.argv[2]), float(sys.argv[3])
goals = [int(g) for g in sys.argv[4].split(",")]
foot_t = [float(t) for t in sys.argv[5].split(",")]
out = sys.argv[6]
T = np.load("/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053/truth_map.npz")
occ, res, x0, y0 = T["occ"], float(T["res"]), float(T["x0"]), float(T["y0"])
R = [json.loads(l) for l in open(G / f"{run}.jsonl")]
ts = np.array([r["t"] for r in R])
def fr(t): return R[int(np.argmin(abs(ts - t)))]
end = {}
for a, b in zip(R, R[1:]):
    if b["goal"] != a["goal"]: end[a["goal"]] = a["t"]
half, S = 0.6, 5  # 5 px per cm
N = int(2 * half * 100 * S)
def px(x, y): return int(round((x - (cx - half)) * 100 * S)), int(round(((cy + half) - y) * 100 * S))
def odom2w(r):
    tw, so = r["truth"], r["odom"]; d = tw[2] - so[2]; c, s = math.cos(d), math.sin(d)
    return lambda x, y: (tw[0] + c * (x - so[0]) - s * (y - so[1]), tw[1] + s * (x - so[0]) + c * (y - so[1]))
col = {1: (150, 230, 150), 2: (230, 120, 40), 3: (230, 0, 230), 4: (215, 245, 215)}
panels = []
for g in goals:
    te = end.get(g, ts[-1]); r = fr(te); f = odom2w(r)
    img = np.full((N, N, 3), 255, np.uint8)
    m = np.frombuffer((G / f"{run}.jsonl.map{g}").read_bytes(), np.uint8).reshape(200, 200)
    oi, oj = map(int, (G / f"{run}.jsonl.map{g}.org").read_text().split())
    jj, ii = np.nonzero(m)
    for v, i, j in zip(m[jj, ii], ii, jj):
        # cell corners in odom
        xa, ya = (i + oi) * 0.05 - 5, (j + oj) * 0.05 - 5
        P = [f(xa, ya), f(xa + .05, ya), f(xa + .05, ya + .05), f(xa, ya + .05)]
        if abs(P[0][0] - cx) > half + .1 or abs(P[0][1] - cy) > half + .1: continue
        cv2.fillPoly(img, [np.array([px(*p) for p in P], np.int32)], col[int(v)])
        cv2.polylines(img, [np.array([px(*p) for p in P], np.int32)], True, (200, 200, 200), 1)
    # truth occupancy (1 cm) as black overlay
    for yy in np.arange(cy - half, cy + half, .01):
        for xx in np.arange(cx - half, cx + half, .01):
            a, b = int((yy - y0) / res), int((xx - x0) / res)
            if 0 <= a < occ.shape[0] and 0 <= b < occ.shape[1] and occ[a, b]:
                p = px(xx, yy + .01); cv2.rectangle(img, p, (p[0] + S - 1, p[1] + S - 1), (0, 0, 0), -1)
    # truth path during the goal
    W = [q for q in R if end.get(g - 1, 0) <= q["t"] <= te]
    for a, b in zip(W, W[1:]): cv2.line(img, px(*a["truth"][:2]), px(*b["truth"][:2]), (200, 160, 0), 2)
    # zh hits of frames near te (truth pose)
    for q in R:
        if te - 0.3 <= q["t"] <= te + 0.01 and q.get("tofz"):
            tx, ty, th = q["truth"]; c, s = math.cos(th), math.sin(th)
            for hx, hy in q["tofz"]["zh"]:
                cv2.circle(img, px(tx + c * hx - s * hy, ty + s * hx + c * hy), 3, (0, 0, 255), -1)
    for tf in foot_t + [te]:
        q = fr(tf); tx, ty, th = q["truth"]; c, s = math.cos(th), math.sin(th)
        B = [(-0.048, -0.071), (0.075, -0.071), (0.075, 0.071), (-0.048, 0.071)]
        Pp = np.array([px(tx + c * x - s * y, ty + s * x + c * y) for x, y in B], np.int32)
        cv2.polylines(img, [Pp], True, (0, 0, 200) if tf != te else (120, 0, 120), 2)
        cv2.arrowedLine(img, px(tx, ty), px(tx + .1 * c, ty + .1 * s), (0, 0, 200), 1)
    cv2.putText(img, f"map{g} @t={te:.2f} ({r['nav']['kind']})", (5, 18), 0, 0.55, (0, 0, 0), 1)
    cv2.putText(img, "black truth, blue obst, green free, pale clear, red dots zh (noisy log)", (5, N - 8), 0, 0.4, (0, 0, 0), 1)
    # 10 cm scale
    cv2.line(img, (10, 30), (10 + 10 * S, 30), (0, 0, 0), 2)
    panels.append(img)
rows = [np.hstack(panels[i:i + 3] + [np.full_like(panels[0], 255)] * (3 - len(panels[i:i + 3]))) for i in range(0, len(panels), 3)]
cv2.imwrite(out, np.vstack(rows)); print(out)
