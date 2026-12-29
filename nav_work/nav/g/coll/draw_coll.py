"""draw_coll.py RUN(tag path w/o .jsonl) T0 T1 GOAL OUT.png: zoom on a time window. Truth obstacles black, drops red,
robot map at end of GOAL (free green, obstacle blue, drop magenta), true path cyan (red = colliding per frame clearance<0
is not recomputed here: frames t in EV listed in env EV="a,b"), camera floor segments of frames in [T0,T1] placed with
the TRUE pose (orange), ToF obstacle points zh (blue dots). Crop 2.4 m around the window."""
import json, sys, os, numpy as np, cv2
from pathlib import Path
D = Path("/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053")
T = np.load(D / "truth_map.npz")
occ, drop, res, x0, y0 = T["occ"], T["drop"], float(T["res"]), float(T["x0"]), float(T["y0"])
run, t0, t1, g, out = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
R = [json.loads(l) for l in open(run + ".jsonl")]
ev = [float(x) for x in os.environ.get("EV", "").split(",") if x]
W = [r for r in R if t0 <= r["t"] <= t1]
cx, cy = np.mean([r["truth"][0] for r in W]), np.mean([r["truth"][1] for r in W])
S = 4; half = 1.2
def px(x, y):
    return int(((x - (cx - half)) / res) * S), int((((cy + half) - y) / res) * S)
n = int(2 * half / res) * S
img = np.full((n, n, 3), 255, np.uint8)
j0, i0 = int((cy - half - y0) / res), int((cx - half - x0) / res)
for a in range(int(2 * half / res)):
    for b in range(int(2 * half / res)):
        jj, ii = j0 + a, i0 + b
        if 0 <= jj < occ.shape[0] and 0 <= ii < occ.shape[1]:
            c = (0, 0, 0) if occ[jj, ii] else (0, 0, 220) if drop[jj, ii] else None
            if c: cv2.rectangle(img, (b * S, (int(2 * half / res) - 1 - a) * S), (b * S + S - 1, (int(2 * half / res) - 1 - a) * S + S - 1), c, -1)
r0 = R[0]; tw, so = np.array(r0["truth"]), np.array(r0["odom"]); dth = so[2] - tw[2]
c_, s_ = np.cos(-dth), np.sin(-dth)
mp = Path(run + f".jsonl.map{g}")
m = np.frombuffer(mp.read_bytes(), np.uint8).reshape(200, 200)
oi, oj = map(int, Path(str(mp) + ".org").read_text().split())
col = {1: (120, 220, 120), 2: (220, 120, 40), 3: (220, 0, 220), 4: (200, 245, 200)}
jj, ii = np.nonzero(m)
ox, oy = (ii + oi) * 0.05 - 5 + 0.025, (jj + oj) * 0.05 - 5 + 0.025
wx, wy = tw[0] + c_ * (ox - so[0]) - s_ * (oy - so[1]), tw[1] + s_ * (ox - so[0]) + c_ * (oy - so[1])
ov = img.copy()
for v, x, y in zip(m[jj, ii], wx, wy):
    if abs(x - cx) < half and abs(y - cy) < half:
        p = px(x, y); h = int(0.025 / res * S)
        cv2.rectangle(ov, (p[0] - h, p[1] - h), (p[0] + h, p[1] + h), col[int(v)], -1)
img = cv2.addWeighted(ov, 0.45, img, 0.55, 0)
# camera floor segments, true pose at the row's sim_t
st = np.array([r["sim_t"] for r in R])
for line in open(run + ".floor.txt"):
    v = line.split(); ts = float(v[0])
    k = int(np.argmin(abs(st - ts)))
    if not (t0 <= R[k]["t"] <= t1): continue
    tx, ty, th = R[k]["truth"][:3]; c, s = np.cos(th), np.sin(th)
    nn = int(v[1]); a = np.array(v[2:2 + 4 * nn], float).reshape(-1, 4)
    for ax, ay, bx, by in a:
        A = (tx + c * ax - s * ay, ty + s * ax + c * ay); B = (tx + c * bx - s * by, ty + s * bx + c * by)
        cv2.line(img, px(*A), px(*B), (0, 140, 255), 1)
    # camera thing points (17.45 rows: ... m x y ...), purple, true pose
    if len(v) > 2 + 4 * nn:
        mm = int(v[2 + 4 * nn]); q = np.array(v[3 + 4 * nn:3 + 4 * nn + 2 * mm], float).reshape(-1, 2)
        for ax, ay in q:
            cv2.circle(img, px(tx + c * ax - s * ay, ty + s * ax + c * ay), 3, (200, 0, 160), -1)
for k in range(1, len(R)):
    if t0 <= R[k]["t"] <= t1:
        hit = any(abs(R[k]["t"] - e) < 0.15 for e in ev)
        cv2.line(img, px(*R[k - 1]["truth"][:2]), px(*R[k]["truth"][:2]), (0, 0, 255) if hit else (200, 160, 0), 2)
        if hit:
            tx, ty, th = R[k]["truth"][:3]; c, s = np.cos(th), np.sin(th)
            B = [(-0.048, -0.071), (0.075, -0.071), (0.075, 0.071), (-0.048, 0.071)]
            P = np.array([px(tx + c * x - s * y, ty + s * x + c * y) for x, y in B], np.int32)
            cv2.polylines(img, [P], True, (0, 0, 255), 1)
if Path(run + ".mov.jsonl").exists():
    MVR = [json.loads(l) for l in open(run + ".mov.jsonl")]
    for when, colr in ((t0, (0, 200, 0)), (t1, (0, 120, 0))):
        kk = min(range(len(MVR)), key=lambda i: abs(MVR[i]["sim_t"] - R[int(np.argmin([abs(r["t"] - when) for r in R]))]["sim_t"]))
        for nm, q in MVR[kk]["movables"].items():
            if abs(q[0] - cx) < half and abs(q[1] - cy) < half:
                hh = 0.04 / res * S; p = px(*q)
                cv2.rectangle(img, (int(p[0] - hh), int(p[1] - hh)), (int(p[0] + hh), int(p[1] + hh)), colr, 1)
cv2.putText(img, f"{Path(run).name} t {t0}-{t1} map@goal{g}", (5, 20), 0, 0.6, (0, 0, 0), 1)
cv2.imwrite(out, img); print(out)
