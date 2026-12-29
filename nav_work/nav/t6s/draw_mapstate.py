"""t6s/draw_mapstate.py SNAP.json RUN.jsonl OUT.png [label]: the replayed local map (t6s_mapreplay) around the robot,
put into the truth frame with the snapshot frame's odometry->truth transform, over the truth map: free green,
clear pale green, obstacle black, drop red, unknown white; truth stairwell outlined blue; the robot path over the last
20 s (grey), the robot box (red outline), ToF/camera direction (body + measured head yaw) blue line, heading red.
Also counts what the map held on the truth drop cells within 0.5 m of the robot."""
import sys, json, math
import numpy as np, cv2
T = np.load("/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053/truth_map.npz")
occ = T["occ"].astype(bool); tdrop = T["drop"].astype(bool); tr = float(T["res"]); tx0 = float(T["x0"]); ty0 = float(T["y0"])
S = json.load(open(sys.argv[1])); out = sys.argv[3]; label = sys.argv[4] if len(sys.argv) > 4 else ""
ox, oy, oth = S["odom"]; X, Y, TH = S["truth"]; t_s = S["sim_t"]
a = TH - oth; ca, sa = math.cos(a), math.sin(a)
def o2t(px, py):
    dx, dy = px - ox, py - oy
    return X + ca * dx - sa * dy, Y + sa * dx + ca * dy
R = [json.loads(l) for l in open(sys.argv[2]) if l.startswith("{")]
R = [q for q in R if q.get("truth") and t_s - 20 <= q["sim_t"] <= t_s + 0.01]
sc = 200; half = 1.2  # px per m, view half size (m) around the robot (truth)
W = int(2 * half * sc)
im = np.full((W, W, 3), 255, np.uint8)
P = lambda x, y: (int((x - (X - half)) * sc), int(((Y + half) - y) * sc))
py, px = np.mgrid[0:W, 0:W]
wx = X - half + (px + .5) / sc; wy = Y + half - (py + .5) / sc
ti = np.clip(((wx - tx0) / tr).astype(int), 0, occ.shape[1] - 1); tj = np.clip(((wy - ty0) / tr).astype(int), 0, occ.shape[0] - 1)
im[occ[tj, ti]] = (170, 170, 170)
# map cells (odometry frame) -> truth
res = S["res"]; side = S["side"]; c0 = S["centre"]; h = side * res / 2
cells = np.array(S["cells"], np.uint8).reshape(side, side)
col = {1: (120, 210, 120), 2: (0, 0, 0), 3: (0, 0, 230), 4: (200, 240, 200)}
ov = im.copy()
for j in range(side):
    for i in range(side):
        v = cells[j, i]
        if v == 0: continue
        cx, cy = c0[0] + i * res - h + res / 2, c0[1] + j * res - h + res / 2
        if math.hypot(cx - ox, cy - oy) > half * 1.45: continue
        corners = [o2t(cx + dx * res / 2, cy + dy * res / 2) for dx, dy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        cv2.fillPoly(ov, [np.array([P(*q) for q in corners], np.int32)], col[v])
im = cv2.addWeighted(ov, 0.75, im, 0.25, 0)
# truth hole outline
hm = tdrop[tj, ti].astype(np.uint8)
cnts, _ = cv2.findContours(hm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
cv2.drawContours(im, cnts, -1, (230, 120, 0), 2)
for i in range(1, len(R)):
    g = int(180 * (1 - i / len(R)))
    cv2.line(im, P(*R[i - 1]["truth"][:2]), P(*R[i]["truth"][:2]), (g, g, g), 1)
# robot box 0.19 x 0.142 (approx), heading red, camera blue
L, Wd = 0.19, 0.142
cs, sn = math.cos(TH), math.sin(TH)
box = [(X + cs * u - sn * v, Y + sn * u + cs * v) for u, v in ((L / 2, Wd / 2), (L / 2, -Wd / 2), (-L / 2, -Wd / 2), (-L / 2, Wd / 2))]
cv2.polylines(im, [np.array([P(*q) for q in box], np.int32)], True, (0, 0, 200), 2)
cv2.line(im, P(X, Y), P(X + 0.3 * cs, Y + 0.3 * sn), (0, 0, 220), 2)
last = R[-1] if R else None
hj = ((last or {}).get("follow") or {}).get("head", {}) or {}
hj = hj.get("j", 0.0) if isinstance(hj, dict) else 0.0
for s_ in (-22.5, 0, 22.5):
    a2 = TH + hj + math.radians(s_)
    cv2.line(im, P(X, Y), P(X + 0.8 * math.cos(a2), Y + 0.8 * math.sin(a2)), (220, 100, 0), 1 if s_ else 2)
# what the map held on the truth hole within 0.5 m of the robot
inv = lambda x, y: (ox + ca * (x - X) + sa * (y - Y), oy - sa * (x - X) + ca * (y - Y))
cnt = {}
jj, ii = np.nonzero(tdrop)
xs = tx0 + (ii + .5) * tr; ys = ty0 + (jj + .5) * tr
sel = np.hypot(xs - X, ys - Y) < 0.5
names = {0: "unknown", 1: "free", 2: "obstacle", 3: "drop", 4: "clear"}
for x, y in zip(xs[sel][::3], ys[sel][::3]):
    qx, qy = inv(x, y)
    i = int(math.floor((qx - (c0[0] - h)) / res)); j = int(math.floor((qy - (c0[1] - h)) / res))
    v = cells[j, i] if 0 <= i < side and 0 <= j < side else 0
    cnt[names[int(v)]] = cnt.get(names[int(v)], 0) + 1
tot = sum(cnt.values()) or 1
txt = ", ".join(f"{k} {100 * v / tot:.0f}%" for k, v in sorted(cnt.items(), key=lambda kv: -kv[1]))
cv2.rectangle(im, (0, 0), (W, 44), (255, 255, 255), -1)
cv2.putText(im, f"{label} t={t_s:.1f}s free_len {S['free_len']:.2f} nearest {S['nearest']}", (4, 14), 0, 0.42, (0, 0, 0), 1)
cv2.putText(im, f"map on true hole <0.5m: {txt}", (4, 30), 0, 0.42, (0, 0, 0), 1)
cv2.putText(im, "green free, red drop, black obstacle; blue outline true hole; blue lines ToF/camera", (4, W - 6), 0, 0.36, (0, 0, 0), 1)
cv2.imwrite(out, im); print(out, txt)
