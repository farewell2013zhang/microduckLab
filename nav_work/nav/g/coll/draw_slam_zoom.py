"""draw_slam_zoom.py RUN.jsonl CX CY HALF OUT.png: final SLAM grid (via .h2w) over truth, world crop. Truth obstacle black,
drop red; own floor light green, obstacle blue, drop magenta, unknown white; true path grey; frontier targets of the last
explore records (orange x = reachable, red x = unreachable list not logged -> blocked list as red o)."""
import json, sys, numpy as np, cv2
from pathlib import Path
T = np.load("/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053/truth_map.npz")
occ, drop, res, x0, y0 = T["occ"].astype(bool), T["drop"].astype(bool), float(T["res"]), float(T["x0"]), float(T["y0"])
run, cx, cy, half, out = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), sys.argv[5]
base = run[:-6]
tx, ty, thd = map(float, Path(base + ".h2w").read_text().split(","))
th = np.radians(thd); c, s = np.cos(th), np.sin(th)
b = open(run + ".slam.grid", "rb").read(); nl = b.index(b"\n"); h = json.loads(b[:nl])
g = np.frombuffer(b[nl + 1:], np.uint8).reshape(h["h"], h["w"])
S = 3; n = int(2 * half / res)
img = np.full((n * S, n * S, 3), 255, np.uint8)
def px(x, y): return int((x - (cx - half)) / res * S), int(((cy + half) - y) / res * S)
col = {1: (230, 140, 60), 2: (220, 0, 220), 3: (190, 240, 190)}
jj, ii = np.nonzero(g)
mx, my = h["x0"] + (ii + .5) * h["res"], h["y0"] + (jj + .5) * h["res"]
wx, wy = c * mx - s * my + tx, s * mx + c * my + ty
hp = int(h["res"] / res * S / 2)
for v, x, y in zip(g[jj, ii], wx, wy):
    if abs(x - cx) < half + .05 and abs(y - cy) < half + .05:
        p = px(x, y); cv2.rectangle(img, (p[0] - hp, p[1] - hp), (p[0] + hp, p[1] + hp), col[int(v)], -1)
j0, i0 = int((cy - half - y0) / res), int((cx - half - x0) / res)
def crop(m):
    out = np.zeros((n, n), bool)
    a0, b0 = max(j0, 0), max(i0, 0); a1, b1 = min(j0 + n, m.shape[0]), min(i0 + n, m.shape[1])
    if a1 > a0 and b1 > b0: out[a0 - j0:a1 - j0, b0 - i0:b1 - i0] = m[a0:a1, b0:b1]
    return out[::-1]
sub_o = crop(occ); sub_d = crop(drop)
big = lambda m: cv2.resize(m.astype(np.uint8), None, fx=S, fy=S, interpolation=cv2.INTER_NEAREST).astype(bool)
o, d = big(sub_o), big(sub_d)
img[o] = (img[o] * 0.3).astype(np.uint8); img[d] = (0, 0, 200)
R = [json.loads(l) for l in open(run) if l.startswith('{"d_odom')]
for k in range(1, len(R)):
    cv2.line(img, px(*R[k - 1]["truth"][:2]), px(*R[k]["truth"][:2]), (120, 120, 120), 1)
E = [json.loads(l) for l in open(base + ".explore.jsonl") if '"frontiers"' in l]
mw = lambda p: (c * p[0] - s * p[1] + tx, s * p[0] + c * p[1] + ty)
for e in E:
    for f in e["frontiers"]:
        cv2.drawMarker(img, px(*mw(f["target"])), (0, 140, 255), cv2.MARKER_TILTED_CROSS, 8, 1)
    for bl in e["blocked"]:
        cv2.circle(img, px(*mw(bl)), 6, (0, 0, 255), 1)
    if e.get("look_at"): cv2.drawMarker(img, px(*mw(e["look_at"])), (255, 0, 0), cv2.MARKER_DIAMOND, 12, 2)
cv2.putText(img, f"{Path(base).name} final SLAM grid", (5, 18), 0, 0.55, (0, 0, 0), 1)
cv2.imwrite(out, img); print(out)
