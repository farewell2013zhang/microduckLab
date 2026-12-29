"""Edge by edge, v4 (1-D profiles along normals) against v5 (deep strip + outside check), on the same outline
points. For each edge: each method's own best velocity, its cost at the truth's velocity (truth only labels:
the target's outline shift, floor-carried), and v5's cost split into its deep-strip and outside parts, at its
best and at the truth. A numbered drawing of the edges.
  python debug/design_039/edge_compare.py file.npz frame piece vx_true vy_true drawing.png"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import edge_regions as ER  # noqa: E402
import edge_vel4 as V4  # noqa: E402
import edge_vel5 as V5  # noqa: E402

path, f, q = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
vt = np.array([float(sys.argv[4]), float(sys.argv[5])])
out_png = sys.argv[6]
z = np.load(path)
K = z["K"]
R, t = z["flow_R"][f], z["flow_t"][f]
n, hh = z["sensor_normal"][f - 1], float(z["sensor_height"][f - 1])
H = K @ (R + np.outer(t, n) / hh) @ np.linalg.inv(K)
cache = {}
sn, st, valid, _ = ER._frames(H, z["noisy"][f], z["noisy"][f - 1], cache)
lab = ER.partition(z["noisy"][f], ER.noise_edges(sn), ER.MIN_TEST)
m = lab == q
h, w = m.shape
unit = cache["unit"]
gain = V4.piece_gain(m, sn, st, valid)
din = cv2.distanceTransform(np.pad(m.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
img = cv2.cvtColor(z["noisy"][f], cv2.COLOR_RGB2BGR)
dr = img.copy()
k_e = 0
print(f"piece {q}, truth (outline shift) {vt}")
print(" #  centre     len used | v4 best          v4 cost@truth | v5 best          v5 cost@truth  (strip / outside at best | at truth)")
for pts, nr, clear, sig_t, reach in V4.outline(m, V4.tensor(sn)):
    n_pts = len(pts)
    inb = (pts[:, 0] > V4.U + V4.R_IN + 2) & (pts[:, 0] < w - V4.U - V4.R_IN - 3) & (pts[:, 1] > V4.U + V4.R_IN + 2) & (pts[:, 1] < h - V4.U - V4.R_IN - 3)
    use = clear & inb
    us, chi, inf = V4.point_costs(pts, nr, sn, st, valid, unit, gain)
    for a, b in V5.segments(n_pts, reach[:, 3], reach[:, 4] > 0):
        seg = np.arange(a, b + 1) % n_pts
        idx = seg[use[seg]]
        if len(seg) < V5.MIN_EDGE or len(idx) < 2:
            continue
        # v4 on the same points (those it finds informative)
        i4 = idx[inf[idx]]
        if len(i4) >= 2:
            run = V4.Run(us, chi, nr, sig_t, {}, pts, reach)
            for i in i4:
                run.add(i)
            v4b, c4, _ = run.best()
            c4t = float(run.exact(vt)[0]) - c4
        else:
            v4b, c4t = np.array([np.nan, np.nan]), np.nan
        e = V5.Edge(pts[idx], nr[idx], sn, st, valid, unit, gain, din)
        v5b, c5, _ = e.best()
        sb, cb = e.raw(v5b[None])
        stt, ctt = e.raw(vt[None])
        c5t = float(e.exact(vt)[0]) - float(e.exact(v5b)[0])
        k_e += 1
        c = pts[idx].mean(0)
        print(f"{k_e:2d} ({c[0]:5.0f},{c[1]:4.0f}) {len(seg):4d} {len(idx):4d} | {np.round(v4b, 2)!s:16s} {c4t:9.1f}    | {np.round(v5b, 2)!s:16s} {c5t:9.1f}   ({sb[0] * e.scale:7.1f} / {cb[0] * e.cscale:6.1f} | {stt[0] * e.scale:7.1f} / {ctt[0] * e.cscale:6.1f})")
        col = [(0, 0, 255), (0, 200, 0), (255, 0, 0), (0, 200, 200), (255, 0, 255), (255, 255, 0)][k_e % 6]
        for p in pts[seg]:
            dr[int(round(p[1])), int(round(p[0]))] = col
        cv2.putText(dr, str(k_e), (int(c[0]) - 3, int(c[1]) + 3), cv2.FONT_HERSHEY_PLAIN, 0.6, col, 1)
ys, xs = np.nonzero(m)
y0, y1, x0, x1 = max(ys.min() - 15, 0), min(ys.max() + 15, h), max(xs.min() - 15, 0), min(xs.max() + 15, w)
pair = np.concatenate([img[y0:y1, x0:x1], np.full((y1 - y0, 2, 3), 255, np.uint8), dr[y0:y1, x0:x1]], 1)
cv2.imwrite(out_png, cv2.resize(pair, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST))
