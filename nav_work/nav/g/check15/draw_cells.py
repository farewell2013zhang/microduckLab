"""draw_cells.py RUN A.txt B.txt K1,K2,.. OUT.png: replayed-map Obstacle cells (S lines) of two replays at frame K,
mapped into truth with that frame's odom->truth relation (A blue outline, B red fill), truth occupancy grey, true path
orange, body box at K. One panel per K. Also prints the min distance robot centre -> obstacle cell (odom) for A and B."""
import json, math, sys, numpy as np, cv2, collections
run, fa, fb, ks, out = sys.argv[1], sys.argv[2], sys.argv[3], [int(v) for v in sys.argv[4].split(",")], sys.argv[5]
T = np.load("/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053/truth_map.npz")
occ, res, x0, y0 = T["occ"], float(T["res"]), float(T["x0"]), float(T["y0"])
G = "/Users/samsung-pc/MicroduckLab/nav_work/nav/g/"
R = {}
for k, l in enumerate(open(G + run + ".jsonl")):
    if k < min(ks) - 200 or k > max(ks) + 60 or not l.startswith('{"d_odom'): continue
    R[k] = json.loads(l)
def load(f):
    D = collections.defaultdict(list)
    for l in open(f):
        _, k, x, y = l.split(); D[int(k)].append((float(x), float(y)))
    return D
A, B = load(fa), load(fb)
panels = []
for K in ks:
    o, tr = R[K]["odom"], R[K]["truth"]
    def o2t(x, y):
        dx, dy = x - o[0], y - o[1]; c, s = math.cos(o[2]), math.sin(o[2])
        rx, ry = c * dx + s * dy, -s * dx + c * dy; c, s = math.cos(tr[2]), math.sin(tr[2])
        return tr[0] + c * rx - s * ry, tr[1] + s * rx + c * ry, rx, ry
    cx, cy = tr[:2]; half, S = 0.35, 8; n = int(2 * half * 100 * S)
    px = lambda x, y: (int(round((x - (cx - half)) * 100 * S)), int(round(((cy + half) - y) * 100 * S)))
    img = np.full((n, n, 3), 255, np.uint8)
    for yy in np.arange(cy - half, cy + half, res):
        for xx in np.arange(cx - half, cx + half, res):
            a, b = int((yy - y0) / res), int((xx - x0) / res)
            if 0 <= a < occ.shape[0] and 0 <= b < occ.shape[1] and occ[a, b]:
                cv2.rectangle(img, px(xx, yy + res), px(xx + res, yy), (170, 170, 170), -1)
    md = {}
    for name, D, col, fill in (("B", B, (0, 0, 255), -1), ("A", A, (255, 0, 0), 2)):
        dm = 9
        for x, y in D[K]:
            pts = [o2t(x + sx * .025, y + sy * .025)[:2] for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            cv2.polylines(img, [np.array([px(*p) for p in pts], np.int32)], True, col, 2) if fill > 0 else cv2.fillPoly(img, [np.array([px(*p) for p in pts], np.int32)], col)
            dm = min(dm, math.hypot(x - o[0], y - o[1]))
        md[name] = round(dm, 3)
    for k in range(K - 150, min(K + 40, max(R))):
        if k in R and k - 1 in R:
            cv2.line(img, px(*R[k - 1]["truth"][:2]), px(*R[k]["truth"][:2]), (0, 150, 255), 1)
    Bx = [(-0.048, -0.071), (0.075, -0.071), (0.075, 0.071), (-0.048, 0.071)]
    tx, ty, th = tr; cs, sn = math.cos(th), math.sin(th)
    cv2.polylines(img, [np.array([px(tx + cs * x - sn * y, ty + sn * x + cs * y) for x, y in Bx], np.int32)], True, (0, 120, 0), 2)
    cv2.putText(img, f"{K} t={R[K]['t']:.1f} minD A={md['A']} B={md['B']}", (5, 16), 0, .45, (0, 0, 0), 1)
    cv2.line(img, (10, n - 12), (10 + 10 * S, n - 12), (0, 0, 0), 3); cv2.putText(img, "10cm", (12, n - 18), 0, .4, (0, 0, 0), 1)
    panels.append(img); print(K, R[K]["t"], "minD", md)
cv2.putText(panels[0], f"{run}: blue outline=A {fa}, red fill=B {fb}", (5, 34), 0, .4, (0, 0, 0), 1)
cv2.imwrite(out, np.hstack(panels)); print(out)
