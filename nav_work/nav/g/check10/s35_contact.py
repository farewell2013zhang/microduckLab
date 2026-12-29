"""s35_contact.py: g10_s35L3 contact at t 1148.8. Live local map at the end of goal 60 (t 1146.68, the newest live
snapshot before the contact), placed with the frame's odom->truth offset; truth wardrobe hatched; body boxes
(truth) at 1148.49 (TurnAway), 1148.56 (Escape starts), 1148.79 (contact, red); the cell Escape fled from
(nearest at bearing ~55 deg, 0 % truly occupied) circled magenta; true wardrobe corner cell circled orange;
Escape target heading -35.8 deg (green) vs the robot's actual heading -5.8 deg (red line)."""
import json, math, numpy as np, cv2
from pathlib import Path
G = Path("/Users/samsung-pc/MicroduckLab/nav_work/nav/g"); run = "g10_s35L3"
T = np.load("/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053/truth_map.npz")
occ, res, x0, y0 = T["occ"], float(T["res"]), float(T["x0"]), float(T["y0"])
R = [json.loads(l) for l in open(G / f"{run}.jsonl")]; ts = np.array([r["t"] for r in R])
fr = lambda t: R[int(np.argmin(abs(ts - t)))]
cx, cy, half, S = 3.47, 1.78, 0.25, 12
N = int(2 * half * 100 * S)
px = lambda x, y: (int(round((x - (cx - half)) * 100 * S)), int(round(((cy + half) - y) * 100 * S)))
img = np.full((N, N, 3), 255, np.uint8)
r = fr(1146.68); dx, dy = r["truth"][0] - r["odom"][0], r["truth"][1] - r["odom"][1]
m = np.frombuffer((G / f"{run}.jsonl.map60").read_bytes(), np.uint8)
org = tuple(map(int, (G / f"{run}.jsonl.map60.org").read_text().split()))
col = {1: (150, 230, 150), 2: (230, 120, 40), 3: (230, 0, 230), 4: (215, 245, 215)}
for idx in np.nonzero(m)[0]:
    i, j = idx % 200, idx // 200; xa, ya = (i + org[0]) * 0.05 - 5 + dx, (j + org[1]) * 0.05 - 5 + dy
    if abs(xa - cx) > half + .05 or abs(ya - cy) > half + .05: continue
    cv2.rectangle(img, px(xa, ya + .05), px(xa + .05, ya), col[int(m[idx])], -1)
    cv2.rectangle(img, px(xa, ya + .05), px(xa + .05, ya), (170, 170, 170), 1)
for yy in np.arange(cy - half, cy + half, .01):
    for xx in np.arange(cx - half, cx + half, .01):
        a, b = int(round((yy - y0) / res)), int(round((xx - x0) / res))
        if occ[a, b]:
            p = px(xx, yy + .01)
            if ((p[0] // S) + (p[1] // S)) % 3 == 0: cv2.rectangle(img, p, (p[0] + S - 1, p[1] + S - 1), (0, 0, 0), -1)
cv2.circle(img, px(3.48 + .025, 1.836 + .025), int(.035 * 100 * S), (255, 0, 255), 3)
cv2.circle(img, px(3.53 + .025, 1.786 + .025), int(.035 * 100 * S), (0, 140, 255), 3)
for t, c in ((1148.49, (120, 120, 120)), (1148.56, (0, 0, 0)), (1148.79, (0, 0, 255))):
    q = fr(t); tx, ty, th = q["truth"]; cs, sn = math.cos(th), math.sin(th)
    B = [(-0.048, -0.071), (0.075, -0.071), (0.075, 0.071), (-0.048, 0.071)]
    cv2.polylines(img, [np.array([px(tx + cs * x - sn * y, ty + sn * x + cs * y) for x, y in B], np.int32)], True, c, 2)
    cv2.putText(img, f"{t:.2f}", px(tx - .045, ty - .085 if t > 1148.6 else ty - .1), 0, .5, c, 1)
q = fr(1148.56); tx, ty, th = q["truth"]
cv2.line(img, px(tx, ty), px(tx + .2 * math.cos(th), ty + .2 * math.sin(th)), (0, 0, 255), 2)
h = math.radians(-35.8); cv2.arrowedLine(img, px(tx, ty), px(tx + .2 * math.cos(h), ty + .2 * math.sin(h)), (0, 160, 0), 2)
cv2.circle(img, px(tx, ty), int(.13 * 100 * S), (0, 120, 255), 1)
for k, s in enumerate(["live map end of g60 (t 1146.68); truth wardrobe hatched", "magenta: nearest map cell at 1148.56 (0.094 m, bearing 55, 0% occupied)",
                       "orange: true corner cell (0.104 m, bearing 24)", "red line: actual heading -5.8; green: Escape target -35.8", "boxes: 1148.49 grey, 1148.56 black, 1148.79 red (contact -0.9 cm)"]):
    cv2.putText(img, s, (6, N - 92 + 18 * k), 0, .45, (0, 0, 0), 1)
cv2.line(img, (10, 20), (10 + 10 * S, 20), (0, 0, 0), 3); cv2.putText(img, "10 cm", (10, 40), 0, .5, (0, 0, 0), 1)
out = G / "check10/s35_contact_escape.png"; cv2.imwrite(str(out), img); print(out)
