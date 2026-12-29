import json, sys, numpy as np
# map_at.py RUN xa xb ya yb: the run's final own SLAM grid (via RUN.h2w) over a world box, 5 cm steps: . floor  # obstacle
# v drop  ' ' unknown; plus the same after routing's small-cluster rule (obstacle clusters <= 3 cells -> unknown: 'o').
run = sys.argv[1]; xa, xb, ya, yb = map(float, sys.argv[2:6])
b = open(run + ".slam.grid", "rb").read(); nl = b.index(b"\n"); h = json.loads(b[:nl])
g = np.frombuffer(b[nl + 1:], np.uint8).reshape(h["h"], h["w"]).copy()
import cv2
n, lab, st, _ = cv2.connectedComponentsWithStats((g == 1).astype(np.uint8), connectivity=8)
small = np.isin(lab, [k for k in range(1, n) if st[k, 4] <= 3])
hx, hy, hd = [float(v) for v in open(run[:-6] + ".h2w").read().split(",")]; c, s = np.cos(np.radians(hd)), np.sin(np.radians(hd))
for wy in np.arange(yb, ya - 1e-9, -0.05):
    row = ""
    for wx in np.arange(xa, xb + 1e-9, 0.05):
        dx, dy = wx - hx, wy - hy; mx, my = c * dx + s * dy, -s * dx + c * dy
        i, j = int(np.floor((mx - h["x0"]) / h["res"])), int(np.floor((my - h["y0"]) / h["res"]))
        v = g[j, i] if 0 <= i < h["w"] and 0 <= j < h["h"] else 3
        row += "o" if v == 1 and small[j, i] else ".#v "[v] if v < 4 else "?"
    print(f"{wy:6.2f} |{row}|")
