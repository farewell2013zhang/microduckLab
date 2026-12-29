"""drawlooks.py RUN OUT.png: truth map (grey) with the true path (light), look points (blue circle + goal number) and
try points (orange circle at look_at, red X at the 'beyond' point, line between), world via .h2w."""
import json, sys, math, numpy as np, cv2
G = "/Users/samsung-pc/MicroduckLab/nav_work/nav/g/"
run, out = sys.argv[1], sys.argv[2]
T = np.load("/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053/truth_map.npz")
occ, res, x0, y0 = T["occ"].astype(bool), float(T["res"]), float(T["x0"]), float(T["y0"])
S = 110; X0, Y1 = -4.4, 3.9
P = lambda x, y: (int((x - X0) * S), int((Y1 - y) * S))
img = np.full((int(7.6 * S), int(9.4 * S), 3), 255, np.uint8)
yy, xx = np.mgrid[0:img.shape[0], 0:img.shape[1]]
ti = np.clip(((X0 + (xx + .5) / S) - x0) / res, 0, occ.shape[1] - 1).astype(int); tj = np.clip(((Y1 - (yy + .5) / S) - y0) / res, 0, occ.shape[0] - 1).astype(int)
inside = ((X0 + (xx + .5) / S) - x0 >= 0) & ((Y1 - (yy + .5) / S) - y0 >= 0) & ((X0 + (xx + .5) / S) - x0 < occ.shape[1] * res) & ((Y1 - (yy + .5) / S) - y0 < occ.shape[0] * res)
img[occ[tj, ti] & inside] = (170, 170, 170)
R = [json.loads(l) for l in open(G + run + ".jsonl") if l.startswith('{"d_odom')]
cv2.polylines(img, [np.array([P(*r["truth"][:2]) for r in R[::4]], np.int32)], False, (225, 215, 200), 1)
tx, ty, d = map(float, open(G + run + ".h2w").read().split(",")); th = math.radians(d); c, s = math.cos(th), math.sin(th)
W = lambda p: (c * p[0] - s * p[1] + tx, s * p[0] + c * p[1] + ty)
for l in open(G + run + ".explore.jsonl"):
    e = json.loads(l)
    if "target" not in e or e["kind"] not in ("look", "try") or not e["look_at"]: continue
    a = P(*W(e["look_at"]))
    if e["kind"] == "look":
        cv2.circle(img, a, 7, (255, 80, 0), 2); cv2.putText(img, str(e["goal"]), (a[0] + 8, a[1] - 4), 0, 0.4, (255, 80, 0), 1)
    else:
        b = P(*W(e["try"]["beyond"])); cv2.line(img, a, b, (0, 140, 255), 1); cv2.circle(img, a, 5, (0, 140, 255), 2)
        cv2.drawMarker(img, b, (0, 0, 255), cv2.MARKER_TILTED_CROSS, 10, 2); cv2.putText(img, str(e["goal"]), (b[0] + 6, b[1] + 12), 0, 0.4, (0, 0, 255), 1)
cv2.rectangle(img, P(-3.94, 2.94), P(3.94, -2.94), (0, 0, 0), 1)
cv2.putText(img, f"{run}: looks blue (goal no.), tries orange look_at -> red X beyond; black box = house interior", (5, 15), 0, 0.45, (0, 0, 0), 1)
cv2.imwrite(out, img); print(out)
