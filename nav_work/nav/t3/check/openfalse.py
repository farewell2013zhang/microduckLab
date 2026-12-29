"""t3/check/openfalse.py RUN.jsonl ...: final SLAM obstacle cells in open floor (> 0.25 m from truth occupancy), and
how many of them lie within 0.25 m of the mover's per-frame truth path (follow.mover_w)."""
import sys, json, math
import numpy as np, cv2
T = np.load("/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053/truth_map.npz")
occ, tres, tx0, ty0 = T["occ"].astype(bool), float(T["res"]), float(T["x0"]), float(T["y0"])
D = cv2.distanceTransform((~occ).astype(np.uint8), cv2.DIST_L2, 5) * tres
def d_occ(x, y):
    i, j = int((x - tx0) / tres), int((y - ty0) / tres)
    return D[j, i] if 0 <= j < occ.shape[0] and 0 <= i < occ.shape[1] else 0.0
for run in sys.argv[1:]:
    P = []
    for l in open(run):
        if '"mover_w":[' in l:
            f = json.loads(l); P.append(f["follow"]["mover_w"])
    P = np.array(P[::3]) if P else np.zeros((0, 2))
    b = open(run + ".slam.grid", "rb").read(); nl = b.index(b"\n"); h = json.loads(b[:nl])
    g = np.frombuffer(b[nl + 1:], np.uint8).reshape(h["h"], h["w"])
    hx, hy, hd = [float(v) for v in open(run[:-6] + ".h2w").read().split(",")]
    c, s = math.cos(math.radians(hd)), math.sin(math.radians(hd))
    jj, ii = np.nonzero(g == 1)
    X = h["x0"] + (ii + .5) * h["res"]; Y = h["y0"] + (jj + .5) * h["res"]
    WX, WY = hx + c * X - s * Y, hy + s * X + c * Y
    op = [(x, y) for x, y in zip(WX, WY) if d_occ(x, y) > 0.25]
    near = sum(1 for x, y in op if len(P) and np.min(np.hypot(P[:, 0] - x, P[:, 1] - y)) < 0.25)
    print(f"{run}: obstacle cells {len(WX)}, open-floor (>0.25 m off truth) {len(op)}, of those near mover path {near}")
