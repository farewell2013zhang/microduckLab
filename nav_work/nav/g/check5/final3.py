"""final3.py OUT.png X0 X1 Y0 Y1 RUN [RUN...] : final SLAM grid of each run (world via .h2w) side by side, 1 cm truth
underneath (obstacle black, drop red). Own: floor pale green, obstacle blue, drop magenta, unknown white. g5 thing
counts: number printed / orange ring on cells with thing count >=2 (protected if 2*c4>=c3). True path grey."""
import json, sys, numpy as np, cv2
from pathlib import Path
G = "/Users/samsung-pc/MicroduckLab/nav_work/nav/g/"
T = np.load("/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053/truth_map.npz")
occ, drop, res, tx0, ty0 = T["occ"].astype(bool), T["drop"].astype(bool), float(T["res"]), float(T["x0"]), float(T["y0"])
out = sys.argv[1]; X0, X1, Y0, Y1 = map(float, sys.argv[2:6]); runs = sys.argv[6:]
S = 3  # px per cm
Wd, Hd = int((X1 - X0) / res * S), int((Y1 - Y0) / res * S)
def P(x, y): return int((x - X0) / res * S), int((Y1 - y) / res * S)
panels = []
for run in runs:
    img = np.full((Hd, Wd, 3), 255, np.uint8)
    tx, ty, d = map(float, open(G + run + ".h2w").read().split(",")); th = np.radians(d); c, s = np.cos(th), np.sin(th)
    b = open(G + run + ".jsonl.slam.grid", "rb").read(); nl = b.index(b"\n"); h = json.loads(b[:nl])
    g = np.frombuffer(b[nl + 1:], np.uint8).reshape(h["h"], h["w"])
    thing = None
    tp = Path(G + run + ".jsonl.slam.thing")
    if tp.exists(): thing = np.frombuffer(tp.read_bytes(), np.uint8).reshape(h["h"], h["w"])
    col = {0: (200, 245, 200), 1: (230, 140, 60), 2: (220, 0, 220), 3: (255, 255, 255)}
    hp = int(h["res"] / res * S / 2)
    for jj in range(h["h"]):
        for ii in range(h["w"]):
            mx, my = h["x0"] + (ii + .5) * h["res"], h["y0"] + (jj + .5) * h["res"]
            x, y = c * mx - s * my + tx, s * mx + c * my + ty
            if not (X0 - .05 < x < X1 + .05 and Y0 - .05 < y < Y1 + .05): continue
            p = P(x, y); v = int(g[jj, ii])
            if v != 3: cv2.rectangle(img, (p[0] - hp + 1, p[1] - hp + 1), (p[0] + hp - 1, p[1] + hp - 1), col[v], -1)
            if thing is not None and thing[jj, ii] > 0:
                cv2.putText(img, str(int(thing[jj, ii])), (p[0] - 6, p[1] + 4), 0, 0.33, (0, 0, 0) if thing[jj, ii] < 2 else (0, 0, 255), 1)
    # truth
    yy, xx = np.mgrid[0:Hd, 0:Wd]
    ti = np.clip(((X0 + (xx + .5) / S * res) - tx0) / res, 0, occ.shape[1] - 1).astype(int)
    tj = np.clip(((Y1 - (yy + .5) / S * res) - ty0) / res, 0, occ.shape[0] - 1).astype(int)
    o = occ[tj, ti]; dr = drop[tj, ti]
    edge = o & ~cv2.erode(o.astype(np.uint8), np.ones((3, 3))).astype(bool)
    img[edge] = (0, 0, 0); img[dr & ~cv2.erode(dr.astype(np.uint8), np.ones((3, 3))).astype(bool)] = (0, 0, 255)
    R = [json.loads(l) for l in open(G + run + ".jsonl") if l.startswith('{"d_odom')]
    pts = np.array([P(r["truth"][0], r["truth"][1]) for r in R[::3]], np.int32)
    cv2.polylines(img, [pts], False, (120, 120, 120), 1)
    for k in range(int(np.ceil(X0 * 2)), int(X1 * 2) + 1):
        x = k / 2; cv2.line(img, (P(x, Y0)[0], 0), (P(x, Y0)[0], 8), (0, 0, 0), 1); cv2.putText(img, f"{x:g}", (P(x, Y0)[0] + 2, 18), 0, 0.4, (0, 0, 0), 1)
    for k in range(int(np.ceil(Y0 * 2)), int(Y1 * 2) + 1):
        y = k / 2; cv2.line(img, (0, P(X0, y)[1]), (8, P(X0, y)[1]), (0, 0, 0), 1); cv2.putText(img, f"{y:g}", (10, P(X0, y)[1] + 4), 0, 0.4, (0, 0, 0), 1)
    cv2.putText(img, run, (30, Hd - 8), 0, 0.6, (0, 0, 0), 2)
    panels.append(img)
sep = np.zeros((Hd, 4, 3), np.uint8)
cv2.imwrite(out, np.hstack(sum([[p, sep] for p in panels], [])[:-1]))
print(out)
