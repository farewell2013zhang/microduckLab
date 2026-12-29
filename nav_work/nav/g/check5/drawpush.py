"""drawpush.py RUN OBJ R_OBJ T0 T1 CX CY HALF OUT.png: world crop. Truth obstacles black; final SLAM grid (via .h2w)
obstacle light blue; object footprint over time (green at T0, red at T1); true path cyan (robot body boxes every 0.5 s,
red where body overlaps the object); believed path (SLAM pose_h via .h2w) magenta; route waypoints wp_h orange dots;
camera thing points in [T0,T1] purple (true pose); ToF hit points in [T0,T1] small blue (true pose)."""
import json, sys, numpy as np, cv2
G = "/Users/samsung-pc/MicroduckLab/nav_work/nav/g/"
run, obj, ro, t0, t1, cx, cy, half, out = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5]), float(sys.argv[6]), float(sys.argv[7]), float(sys.argv[8]), sys.argv[9]
T = np.load("/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053/truth_map.npz")
occ, tres, tx0, ty0 = T["occ"].astype(bool), float(T["res"]), float(T["x0"]), float(T["y0"])
S = 600 / (2 * half)
P = lambda x, y: (int((x - cx + half) * S), int((cy + half - y) * S))
img = np.full((600, 600, 3), 255, np.uint8)
yy, xx = np.mgrid[0:600, 0:600]
ti = np.clip(((cx - half + (xx + .5) / S) - tx0) / tres, 0, occ.shape[1] - 1).astype(int)
tj = np.clip(((cy + half - (yy + .5) / S) - ty0) / tres, 0, occ.shape[0] - 1).astype(int)
img[occ[tj, ti]] = (60, 60, 60)
tx, ty, d = map(float, open(G + run + ".h2w").read().split(",")); th = np.radians(d); C, Sn = np.cos(th), np.sin(th)
W = lambda p: (C * p[0] - Sn * p[1] + tx, Sn * p[0] + C * p[1] + ty)
b = open(G + run + ".jsonl.slam.grid", "rb").read(); nl = b.index(b"\n"); h = json.loads(b[:nl])
g = np.frombuffer(b[nl + 1:], np.uint8).reshape(h["h"], h["w"])
for jj, ii in zip(*np.where(g == 1)):
    x, y = W((h["x0"] + (ii + .5) * h["res"], h["y0"] + (jj + .5) * h["res"]))
    if abs(x - cx) < half and abs(y - cy) < half:
        p = P(x, y); r = int(0.025 * S); cv2.rectangle(img, (p[0] - r, p[1] - r), (p[0] + r, p[1] + r), (240, 200, 150), 1)
R = [json.loads(l) for l in open(G + run + ".jsonl") if l.startswith('{"d_odom')]
M = [json.loads(l) for l in open(G + run + ".mov.jsonl")]; mt = np.array([m["sim_t"] for m in M])
W_ = [r for r in R if t0 <= r["t"] <= t1]
objat = lambda st: np.array(M[min(np.searchsorted(mt, st), len(M) - 1)]["movables"][obj])
BX = np.array([[-0.048, -0.071], [0.075, -0.071], [0.075, 0.071], [-0.048, 0.071]])
st = np.array([r["sim_t"] for r in R])
for line in open(G + run + ".floor.txt") if __import__("os").path.exists(G + run + ".floor.txt") else []:
    v = line.split(); k = int(np.argmin(abs(st - float(v[0]))))
    if not (t0 <= R[k]["t"] <= t1): continue
    x0, y0, a = R[k]["truth"][:3]; c, s = np.cos(a), np.sin(a); nn = int(v[1])
    if len(v) > 2 + 4 * nn:
        mm = int(v[2 + 4 * nn]); q = np.array(v[3 + 4 * nn:3 + 4 * nn + 2 * mm], float).reshape(-1, 2)
        for px_, py_ in q: cv2.circle(img, P(x0 + c * px_ - s * py_, y0 + s * px_ + c * py_), 3, (200, 0, 160), -1)
for r in W_:
    z = r.get("tofz") or {}
    x0, y0, a = r["truth"][:3]; c, s = np.cos(a), np.sin(a)
    for p in z.get("zh", []): cv2.circle(img, P(x0 + c * p[0] - s * p[1], y0 + s * p[0] + c * p[1]), 1, (255, 0, 0), -1)
last = -9
for r in W_:
    x0, y0, a = r["truth"][:3]; c, s = np.cos(a), np.sin(a)
    if r["t"] - last >= 0.5:
        last = r["t"]; q = objat(r["sim_t"]); l = np.array([c * (q[0] - x0) + s * (q[1] - y0), -s * (q[0] - x0) + c * (q[1] - y0)])
        ov = np.hypot(*(l - np.clip(l, BX.min(0), BX.max(0)))) < ro
        pts = np.array([P(x0 + c * u - s * v, y0 + s * u + c * v) for u, v in BX], np.int32)
        cv2.polylines(img, [pts], True, (0, 0, 255) if ov else (200, 200, 0), 2 if ov else 1)
cv2.polylines(img, [np.array([P(*r["truth"][:2]) for r in W_], np.int32)], False, (200, 160, 0), 2)
bel = [W(r["nav"]["pose_h"]) for r in W_ if (r.get("nav") or {}).get("pose_h")]
if bel: cv2.polylines(img, [np.array([P(*p) for p in bel], np.int32)], False, (200, 0, 200), 2)
for r in W_:
    wp = (r.get("nav") or {}).get("wp_h")
    if wp: cv2.circle(img, P(*W(wp)), 3, (0, 140, 255), -1)
for st_, col in ((W_[0]["sim_t"], (0, 180, 0)), (W_[-1]["sim_t"], (0, 0, 255))):
    q = objat(st_); r = int(ro * S); p = P(*q); cv2.rectangle(img, (p[0] - r, p[1] - r), (p[0] + r, p[1] + r), col, 2)
cv2.putText(img, f"{run} {obj} t {t0}-{t1}: cyan true, magenta believed, orange wp, purple thing, blue ToF hit", (4, 14), 0, 0.38, (0, 0, 0), 1)
cv2.putText(img, f"green obj@T0 red obj@T1; light blue = final SLAM obstacle; crop {2*half:.1f} m", (4, 30), 0, 0.38, (0, 0, 0), 1)
cv2.imwrite(out, img); print(out)
