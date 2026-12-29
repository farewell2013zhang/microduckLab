import json, sys, numpy as np, cv2
# contact.py RUN T0 T1 OUT.png: truth map (grey) + own final SLAM map via RUN.h2w (green obstacles, white floor), true path T0..T1 (blue -> red), contact frames (red rings)
run, t0, t1, out = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
T = np.load("/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053/truth_map.npz")
occ, tr, tx0, ty0 = T["occ"].astype(bool), float(T["res"]), float(T["x0"]), float(T["y0"])
R = [json.loads(l) for l in open(run) if l.startswith('{"d_odom')]
s0 = R[0]["sim_t"]; W = [r for r in R if t0 <= r["sim_t"] - s0 <= t1]
b = open(run + ".slam.grid", "rb").read(); nl = b.index(b"\n"); h = json.loads(b[:nl])
g = np.frombuffer(b[nl + 1:], np.uint8).reshape(h["h"], h["w"])
hx, hy, hd = [float(v) for v in open(run[:-6] + ".h2w").read().split(",")]; c, s = np.cos(np.radians(hd)), np.sin(np.radians(hd))
cx, cy = np.mean([r["truth"][0] for r in W]), np.mean([r["truth"][1] for r in W]); S = 300; half = 0.9
im = np.full((int(2 * half * S), int(2 * half * S), 3), 170, np.uint8)
P = lambda x, y: (int((x - cx + half) * S), int((cy + half - y) * S))
py, px = np.mgrid[0:im.shape[0], 0:im.shape[1]]
X, Y = cx - half + px / S, cy + half - py / S
im[occ[np.clip(((Y - ty0) / tr).astype(int), 0, occ.shape[0] - 1), np.clip(((X - tx0) / tr).astype(int), 0, occ.shape[1] - 1)]] = (90, 90, 90)
for k, col in ((0, (255, 255, 255)), (1, (0, 170, 0))):
    jj, ii = np.where(g == k); mx = h["x0"] + (ii + .5) * h["res"]; my = h["y0"] + (jj + .5) * h["res"]
    wx, wy = c * mx - s * my + hx, s * mx + c * my + hy
    for x_, y_ in zip(wx, wy):
        if abs(x_ - cx) < half and abs(y_ - cy) < half:
            cv2.circle(im, P(x_, y_), 2 if k else 1, col, -1)
for i, r in enumerate(W):
    f = i / max(len(W) - 1, 1); cv2.circle(im, P(*r["truth"][:2]), 2, (int(255 * (1 - f)), 0, int(255 * f)), -1)
    if i % 25 == 0:
        x, y, a = r["truth"]; cv2.arrowedLine(im, P(x, y), P(x + 0.12 * np.cos(a), y + 0.12 * np.sin(a)), (0, 0, 0), 1, tipLength=0.3)
        cv2.putText(im, f"{r['sim_t'] - s0:.0f}", P(x + 0.03, y + 0.03), 0, 0.35, (0, 0, 0), 1)
for tc in [float(v) for v in sys.argv[5].split(",")] if len(sys.argv) > 5 else []:
    r = min(R, key=lambda r: abs(r["sim_t"] - s0 - tc)); cv2.circle(im, P(*r["truth"][:2]), 12, (0, 0, 255), 2)
cv2.putText(im, f"{run.split('/')[-1]} t {t0:.0f}-{t1:.0f}s path blue->red, grey truth walls, green own obstacles, red ring contact", (5, 15), 0, 0.4, (0, 0, 0), 1)
cv2.imwrite(out, im); print(out)
