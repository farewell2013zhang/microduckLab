"""eval_upd.py RUN.jsonl MAP.grid H2W_FILE OUT.png: score the map update while walking (design 15).
Reads RUN.jsonl.upd{last goal}.json (changed cells, house frame [x, y, kind]). Per kind: how many cells changed;
for new obstacle cells the distance to the nearest truth obstacle (wrong = over 10 cm); for new floor cells whether
truth has an obstacle there. Draws: truth grey, own map dark green, new obstacle cells red (wrong ones magenta),
new floor blue, new drop orange; kit_stool2 circled."""
import json, sys, glob, re
import numpy as np, cv2
from pathlib import Path
H = Path(__file__).parent
run, mapf, h2wf, outp = sys.argv[1:5]
fs = sorted(glob.glob(run + ".upd*.json"), key=lambda f: int(re.findall(r"upd(\d+)\.json$", f)[0]))
U = np.array(json.load(open(fs[-1]))).reshape(-1, 3)
hx, hy, hd = [float(v) for v in open(h2wf).read().split(",")]
a = np.radians(hd); c, s = np.cos(a), np.sin(a)
wx, wy = hx + c * U[:, 0] - s * U[:, 1], hy + s * U[:, 0] + c * U[:, 1]
T = np.load(H.parent / "design_053" / "truth_map.npz")
occ, tres, tx0, ty0 = T["occ"], float(T["res"]), float(T["x0"]), float(T["y0"])
dist = cv2.distanceTransform((1 - occ.astype(np.uint8)), cv2.DIST_L2, 5) * tres
def td(x, y):
    i = np.clip(((x - tx0) / tres).astype(int), 0, occ.shape[1] - 1); j = np.clip(((y - ty0) / tres).astype(int), 0, occ.shape[0] - 1)
    return dist[j, i]
k = U[:, 2].astype(int)
d = td(wx, wy)
ob, fl, dr = k == 1, k == 0, k == 2
wrong = ob & (d > 0.10)
st = np.hypot(wx + 1.7, wy - 0.95) < 0.2
print(f"  update: {ob.sum()} new obstacle cells ({wrong.sum()} over 10 cm from any truth obstacle = {100 * wrong.sum() / max(ob.sum(), 1):.0f}%), "
      f"{fl.sum()} new floor ({(fl & (d < 0.025)).sum()} on a truth obstacle), {dr.sum()} new drop; stool2 cells marked obstacle {(ob & st).sum()}")
b = open(mapf, "rb").read(); nl = b.index(b"\n"); hd_ = json.loads(b[:nl])
gm = np.frombuffer(b[nl + 1:], np.uint8).reshape(hd_["h"], hd_["w"])
P = 100
im = np.full((int(occ.shape[0] * tres * P), int(occ.shape[1] * tres * P), 3), 255, np.uint8)
w2p = lambda x, y: (int((x - tx0) * P), int(im.shape[0] - (y - ty0) * P))
sm = cv2.resize(occ.astype(np.uint8), (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST)[::-1]
im[sm > 0] = (200, 200, 200)
jj, ii = np.nonzero(gm == 1)
mxh, myh = hd_["x0"] + (ii + 0.5) * hd_["res"], hd_["y0"] + (jj + 0.5) * hd_["res"]
for x, y in zip(hx + c * mxh - s * myh, hy + s * mxh + c * myh):
    cv2.circle(im, w2p(x, y), 1, (60, 130, 60), -1)
for x, y, kk, ww in zip(wx, wy, k, wrong):
    col = (255, 0, 255) if ww else {1: (0, 0, 230), 0: (230, 120, 0), 2: (0, 140, 255)}[kk]
    cv2.circle(im, w2p(x, y), 2, col, -1)
cv2.circle(im, w2p(-1.7, 0.95), 14, (0, 0, 0), 1)
cv2.putText(im, "update: red new obstacle, magenta wrong (>10 cm), blue new floor, orange new drop; circle stool2", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
cv2.imwrite(outp, im)
print("  " + outp)
