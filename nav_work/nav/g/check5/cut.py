"""cut.py RUN FX FY TX TY INF [VARIANT] [GRID]: (world coords) emulated route grid at INF (see regions.py); the passable
regions of F and T are separate: list the obstacle cells nearest to the blocked cells that touch both regions (the cut),
with thing count and the value of the same world point in other runs' final grids (env OTHERS="run run")."""
import json, sys, os, numpy as np, cv2
G = "/Users/samsung-pc/MicroduckLab/nav_work/nav/g/"
run = sys.argv[1]; F = list(map(float, sys.argv[2:4])); Tt = list(map(float, sys.argv[4:6])); inf = float(sys.argv[6])
variant = sys.argv[7] if len(sys.argv) > 7 else "A"
gridf = sys.argv[8] if len(sys.argv) > 8 else G + run + ".jsonl.slam.grid"
def load(run, gridf=None):
    gridf = gridf or G + run + ".jsonl.slam.grid"
    tx, ty, d = map(float, open(G + run + ".h2w").read().split(",")); th = np.radians(d)
    b = open(gridf, "rb").read(); nl = b.index(b"\n"); h = json.loads(b[:nl])
    g = np.frombuffer(b[nl + 1:], np.uint8).reshape(h["h"], h["w"]).copy()
    return dict(tx=tx, ty=ty, c=np.cos(th), s=np.sin(th), h=h, g=g, gridf=gridf)
M = load(run, gridf); h = M["h"]; W, H, res, x0, y0 = h["w"], h["h"], h["res"], h["x0"], h["y0"]
def w2m(M, p): x, y = p[0] - M["tx"], p[1] - M["ty"]; return [M["c"] * x + M["s"] * y, -M["s"] * x + M["c"] * y]
def m2w(M, p): return [M["c"] * p[0] - M["s"] * p[1] + M["tx"], M["s"] * p[0] + M["c"] * p[1] + M["ty"]]
def cellv(M, pw):
    m = w2m(M, pw); hh = M["h"]; i, j = int(np.floor((m[0] - hh["x0"]) / hh["res"])), int(np.floor((m[1] - hh["y0"]) / hh["res"]))
    return int(M["g"][j, i]) if 0 <= i < hh["w"] and 0 <= j < hh["h"] else -1
ld = lambda f: np.frombuffer(open(f, "rb").read(), np.uint8).reshape(H, W) if os.path.exists(f) and os.path.getsize(f) == W * H else np.zeros((H, W), np.uint8)
wk = ld(gridf.replace(".slam.grid", ".slam.walk")) > 0; thing = ld(gridf.replace(".slam.grid", ".slam.thing"))
g = M["g"].copy(); g[(g == 1) & wk] = 0
if variant == "C": g[(g == 1) & (thing >= 2)] = 0
n, lab, st, _ = cv2.connectedComponentsWithStats((g == 1).astype(np.uint8), connectivity=8)
keptc = np.zeros(n, bool)
if variant == "A":
    for k in np.unique(lab[(thing >= 2) & (g == 1)]): keptc[k] = True
small = (st[:, 4] <= 3) & ~keptc; small[0] = False
g[small[lab]] = 5
dob, lbl = cv2.distanceTransformWithLabels((g != 1).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
dob = dob * res
zs = np.argwhere(g == 1)  # labels index zero pixels in scan order
lab2pix = {}
ys, xs = np.where(g == 1)
# map label -> pixel: cv2 labels zero pixels in row-major order starting at 1
for k, (yy, xx) in enumerate(zip(ys, xs)): lab2pix[k + 1] = (yy, xx)
ddr = cv2.distanceTransform((g != 2).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE) * res
pas = (g != 2) & (ddr >= np.where(wk, inf, inf + 0.08) + res / 2) & ((dob >= inf + res / 2) | wk) & ~((g == 1) & ~wk)
_, rl = cv2.connectedComponents(pas.astype(np.uint8), connectivity=4)
def cell(p): m = w2m(M, p); return int((m[1] - y0) / res), int((m[0] - x0) / res)
ra, rb = rl[cell(F)], rl[cell(Tt)]
print("regions", ra, rb, "same" if ra == rb else "separate")
A = cv2.dilate((rl == ra).astype(np.uint8), np.ones((3, 3))); B = cv2.dilate((rl == rb).astype(np.uint8), np.ones((3, 3)))
# blocked non-obstacle cells: grow from both sides through blocked cells until they meet
blk = (~pas & (g != 1)).astype(np.uint8)
fa, fb = A & blk, B & blk
for _ in range(10):
    meet = fa & fb
    if meet.any(): break
    fa = cv2.dilate(fa, np.ones((3, 3))) & blk; fb = cv2.dilate(fb, np.ones((3, 3))) & blk
cut = set()
for yy, xx in np.argwhere(meet):
    cut.add(lab2pix[int(lbl[yy, xx])])
others = [load(r) for r in os.environ.get("OTHERS", "").split()]
names = os.environ.get("OTHERS", "").split()
for yy, xx in sorted(cut):
    pw = m2w(M, [x0 + (xx + .5) * res, y0 + (yy + .5) * res])
    print(f"  culprit obstacle cell world ({pw[0]:.2f},{pw[1]:.2f}) thing {thing[yy, xx]}", " ".join(f"{nm}:{cellv(o, pw)}" for nm, o in zip(names, others)))
