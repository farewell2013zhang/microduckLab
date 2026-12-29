"""regions.py RUN INFLATE OUT.png [X0 X1 Y0 Y1] [VARIANT A|B|C] [GRIDFILE]: emulated twin route grid (see reach.py) at
INFLATE drawn in world: connected passable regions in colours (largest = pale), blocked floor/unknown grey-ish,
obstacles dark blue, thing>=2 obstacle cells red dot, kept small clusters orange, truth outline black, path grey."""
import json, sys, os, numpy as np, cv2
G = "/Users/samsung-pc/MicroduckLab/nav_work/nav/g/"
run, inf, out = sys.argv[1], float(sys.argv[2]), sys.argv[3]
X0, X1, Y0, Y1 = map(float, sys.argv[4:8]) if len(sys.argv) > 7 else (-4.1, 4.1, -3.1, 3.1)
variant = sys.argv[8] if len(sys.argv) > 8 else "A"
gridf = sys.argv[9] if len(sys.argv) > 9 else G + run + ".jsonl.slam.grid"
T = np.load("/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053/truth_map.npz")
occ, tres, tx0, ty0 = T["occ"].astype(bool), float(T["res"]), float(T["x0"]), float(T["y0"])
tx, ty, d = map(float, open(G + run + ".h2w").read().split(",")); th = np.radians(d); c, s = np.cos(th), np.sin(th)
b = open(gridf, "rb").read(); nl = b.index(b"\n"); h = json.loads(b[:nl])
W, H, res, x0, y0 = h["w"], h["h"], h["res"], h["x0"], h["y0"]
g0 = np.frombuffer(b[nl + 1:], np.uint8).reshape(H, W).copy()
ld = lambda f, t: np.frombuffer(open(f, "rb").read(), np.uint8).reshape(H, W) if os.path.exists(f) and os.path.getsize(f) == W * H else np.zeros((H, W), np.uint8)
wk = ld(gridf.replace(".slam.grid", ".slam.walk"), 0) > 0
thing = ld(gridf.replace(".slam.grid", ".slam.thing"), 0)
g = g0.copy(); g[(g == 1) & wk] = 0
if variant == "C": g[(g == 1) & (thing >= 2)] = 0
n, lab, st, _ = cv2.connectedComponentsWithStats((g == 1).astype(np.uint8), connectivity=8)
keptc = np.zeros(n, bool)
if variant == "A":
    for k in np.unique(lab[(thing >= 2) & (g == 1)]): keptc[k] = True
small = (st[:, 4] <= 3) & ~keptc; small[0] = False
keptsmall = (st[:, 4] <= 3) & keptc; keptsmall[0] = False
g[small[lab]] = 5
dob = cv2.distanceTransform((g != 1).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE) * res
ddr = cv2.distanceTransform((g != 2).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE) * res
pas = (g != 2) & (ddr >= np.where(wk, inf, inf + 0.08) + res / 2) & ((dob >= inf + res / 2) | wk) & ~((g == 1) & ~wk)
nr, rl, rst, _ = cv2.connectedComponentsWithStats(pas.astype(np.uint8), connectivity=4)
order = np.argsort(-rst[1:, 4]) + 1
pal = [(210, 240, 210), (120, 200, 255), (255, 170, 120), (200, 140, 255), (120, 255, 255), (255, 120, 200)]
rc = {k: pal[min(i, len(pal) - 1)] for i, k in enumerate(order)}
S = int(os.environ.get("S", 120))  # px per m
Wd, Hd = int((X1 - X0) * S), int((Y1 - Y0) * S)
img = np.full((Hd, Wd, 3), 255, np.uint8)
P = lambda x, y: (int((x - X0) * S), int((Y1 - y) * S))
hp = int(res * S / 2)
for jj in range(H):
    for ii in range(W):
        mx, my = x0 + (ii + .5) * res, y0 + (jj + .5) * res
        x, y = c * mx - s * my + tx, s * mx + c * my + ty
        if not (X0 - .05 < x < X1 + .05 and Y0 - .05 < y < Y1 + .05): continue
        v = g[jj, ii]; p = P(x, y)
        if v == 1: col = (150, 60, 20)
        elif v == 2: col = (200, 0, 200)
        elif pas[jj, ii]: col = rc[rl[jj, ii]]
        elif v == 3: col = (235, 235, 235)
        else: col = (170, 170, 170)
        cv2.rectangle(img, (p[0] - hp + 1, p[1] - hp + 1), (p[0] + hp - 1, p[1] + hp - 1), col, -1)
        if v == 5: cv2.rectangle(img, (p[0] - hp + 1, p[1] - hp + 1), (p[0] + hp - 1, p[1] + hp - 1), (0, 140, 255), 1)
        if keptsmall[lab[jj, ii]] and g0[jj, ii] == 1: cv2.rectangle(img, (p[0] - hp, p[1] - hp), (p[0] + hp, p[1] + hp), (0, 140, 255), 2)
        if thing[jj, ii] >= 2 and g0[jj, ii] == 1: cv2.circle(img, p, 2, (0, 0, 255), -1)
yy, xx = np.mgrid[0:Hd, 0:Wd]
ti = np.clip(((X0 + (xx + .5) / S) - tx0) / tres, 0, occ.shape[1] - 1).astype(int)
tj = np.clip(((Y1 - (yy + .5) / S) - ty0) / tres, 0, occ.shape[0] - 1).astype(int)
o = occ[tj, ti]
img[o & ~cv2.erode(o.astype(np.uint8), np.ones((3, 3))).astype(bool)] = (0, 0, 0)
R = [json.loads(l) for l in open(G + run + ".jsonl") if l.startswith('{"d_odom')]
cv2.polylines(img, [np.array([P(r["truth"][0], r["truth"][1]) for r in R[::3]], np.int32)], False, (90, 90, 90), 1)
for k in range(int(np.ceil(X0 * 2)), int(X1 * 2) + 1):
    cv2.putText(img, f"{k / 2:g}", (P(k / 2, 0)[0], 12), 0, 0.4, (0, 0, 0), 1)
for k in range(int(np.ceil(Y0 * 2)), int(Y1 * 2) + 1):
    cv2.putText(img, f"{k / 2:g}", (2, P(0, k / 2)[1]), 0, 0.4, (0, 0, 0), 1)
cv2.putText(img, f"{os.path.basename(gridf)} {variant} inflate {inf}", (5, Hd - 6), 0, 0.5, (0, 0, 0), 1)
cv2.imwrite(out, img); print(out)
