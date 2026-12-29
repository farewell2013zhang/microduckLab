"""contact_draw.py RUN K0 K1 KS OUT.png: truth occupancy (black) around frames K0..K1, true path (orange),
body boxes (red) at frames KS (comma list), local-map obstacle cells (blue) from the frame's 'obst' list if present."""
import json, math, sys, numpy as np, cv2
run, k0, k1, ks, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), [int(v) for v in sys.argv[4].split(",")], sys.argv[5]
T = np.load("/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053/truth_map.npz")
occ, res, x0, y0 = T["occ"], float(T["res"]), float(T["x0"]), float(T["y0"])
R = [json.loads(l) for l in open(f"/Users/samsung-pc/MicroduckLab/nav_work/nav/g/{run}.jsonl")]
cx, cy = R[ks[-1]]["truth"][:2]; half, S = 0.4, 10
n = int(2 * half * 100 * S)
px = lambda x, y: (int(round((x - (cx - half)) * 100 * S)), int(round(((cy + half) - y) * 100 * S)))
img = np.full((n, n, 3), 255, np.uint8)
for yy in np.arange(cy - half, cy + half, res):
    for xx in np.arange(cx - half, cx + half, res):
        a, b = int((yy - y0) / res), int((xx - x0) / res)
        if 0 <= a < occ.shape[0] and 0 <= b < occ.shape[1] and occ[a, b]:
            cv2.rectangle(img, px(xx, yy + res), px(xx + res, yy), (0, 0, 0), -1)
for k in range(max(k0, 1), k1):
    cv2.line(img, px(*R[k - 1]["truth"][:2]), px(*R[k]["truth"][:2]), (0, 150, 255), 2)
Bx = [(-0.048, -0.071), (0.075, -0.071), (0.075, 0.071), (-0.048, 0.071)]
for i, k in enumerate(ks):
    tx, ty, th = R[k]["truth"]; cs, sn = math.cos(th), math.sin(th)
    col = (0, 0, 255) if i == len(ks) - 1 else (120, 120, 255)
    cv2.polylines(img, [np.array([px(tx + cs * x - sn * y, ty + sn * x + cs * y) for x, y in Bx], np.int32)], True, col, 2)
    cv2.line(img, px(tx, ty), px(tx + .075 * cs, ty + .075 * sn), col, 2)
    cv2.putText(img, str(k), px(tx + .01, ty + .01), 0, .45, col, 1)
cv2.line(img, (10, n - 12), (10 + 10 * S, n - 12), (0, 0, 0), 3); cv2.putText(img, "10 cm", (12, n - 18), 0, .5, (0, 0, 0), 1)
cv2.putText(img, f"{run} frames {k0}-{k1}  red = body at {ks}", (5, 18), 0, .5, (0, 0, 0), 1)
cv2.imwrite(out, img); print(out)
