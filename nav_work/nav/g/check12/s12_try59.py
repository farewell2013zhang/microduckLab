"""s12_try59.py: g12_s12L3 goal 59 (try) at the bed_wardrobe corner. Left: 1.6 m view - truth (black), local map at end of
goal 59 (odom->truth offset of frame 1038.0; free green, obstacle blue, drop magenta, clear pale), true path 1025-1041
(orange = normal planner drove, red = try route steering overrode the planner: vx 0.2 / Escape with vx 0 / TurnAway with vx>0),
try stand S, passage P, beyond Bp and waypoints (SLAM -> truth by a rigid fit of pose_h to truth 1030-1041).
Right: 0.5 m close-up, body boxes at the six contact frames (red), wardrobe corner orange, try target arrows green."""
import json, math, numpy as np, cv2
from pathlib import Path
G = Path("/Users/samsung-pc/MicroduckLab/nav_work/nav/g"); run = "g12_s12L3"
T = np.load("/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053/truth_map.npz")
occ, drop, res, x0, y0 = T["occ"], T["drop"], float(T["res"]), float(T["x0"]), float(T["y0"])
R = [json.loads(l) for l in open(G / f"{run}.jsonl")]; ts = np.array([r["t"] for r in R])
fr = lambda t: R[int(np.argmin(abs(ts - t)))]
W = [r for r in R if 1030 <= r["t"] <= 1041 and r["nav"]["kind"] == "try"]
A = np.array([r["nav"]["pose_h"][:2] for r in W]); Bt = np.array([r["truth"][:2] for r in W])
dth = np.mean([math.atan2(math.sin(r["truth"][2] - r["nav"]["pose_h"][2]), math.cos(r["truth"][2] - r["nav"]["pose_h"][2])) for r in W])
Rm = np.array([[math.cos(dth), -math.sin(dth)], [math.sin(dth), math.cos(dth)]])
tv = (Bt - A @ Rm.T).mean(0)
s2w = lambda p: tuple(Rm @ np.array(p) + tv)
print("slam->truth rot %.1f deg, t %s, resid %.3f m" % (math.degrees(dth), tv, np.abs(Bt - (A @ Rm.T + tv)).max()))
STAND, AT, BEY = (1.075, 1.575), (1.525, 1.625), (1.875, 1.975)
def panel(cx, cy, half, S, boxes):
    n = int(2 * half * 100 * S)
    px = lambda x, y: (int(round((x - (cx - half)) * 100 * S)), int(round(((cy + half) - y) * 100 * S)))
    img = np.full((n, n, 3), 255, np.uint8)
    r = fr(1038.0); dx, dy = r["truth"][0] - r["odom"][0], r["truth"][1] - r["odom"][1]
    m = np.frombuffer((G / f"{run}.jsonl.map59").read_bytes(), np.uint8)
    org = tuple(map(int, (G / f"{run}.jsonl.map59.org").read_text().split()))
    col = {1: (150, 230, 150), 2: (230, 120, 40), 3: (230, 0, 230), 4: (215, 245, 215)}
    for idx in np.nonzero(m)[0]:
        i, j = idx % 200, idx // 200; xa, ya = (i + org[0]) * 0.05 - 5 + dx, (j + org[1]) * 0.05 - 5 + dy
        if abs(xa - cx) > half + .05 or abs(ya - cy) > half + .05: continue
        cv2.rectangle(img, px(xa, ya + .05), px(xa + .05, ya), col[int(m[idx])], -1)
    for yy in np.arange(cy - half, cy + half, res):
        for xx in np.arange(cx - half, cx + half, res):
            a, b = int((yy - y0) / res), int((xx - x0) / res)
            if 0 <= a < occ.shape[0] and 0 <= b < occ.shape[1] and occ[a, b]:
                p = px(xx, yy + res); q = px(xx + res, yy)
                cv2.rectangle(img, p, q, (0, 0, 0), -1)
    for k in range(1, len(R)):
        if 1025 <= R[k]["t"] <= 1041.0:
            r = R[k]; md = r["mode"]
            over = r["nav"]["kind"] == "try" and r["t"] > 1030 and ((md.startswith("Escape") and r["vx"] == 0) or (md.startswith(("TurnAway", "Turn ")) and r["vx"] > 0) or abs(r["vx"] - 0.2) < 1e-6)
            cv2.line(img, px(*R[k - 1]["truth"][:2]), px(*r["truth"][:2]), (0, 0, 230) if over else (0, 150, 255), 2)
    for nm, p, c in (("S", STAND, (0, 120, 0)), ("P", AT, (200, 0, 200)), ("Bp", BEY, (200, 0, 200))):
        w = s2w(p); cv2.circle(img, px(*w), 6, c, 2); cv2.putText(img, nm, px(w[0] + .02, w[1] + .02), 0, .5, c, 1)
    for t in boxes:
        q = fr(t); tx, ty, th = q["truth"]; cs, sn = math.cos(th), math.sin(th)
        Bx = [(-0.048, -0.071), (0.075, -0.071), (0.075, 0.071), (-0.048, 0.071)]
        cv2.polylines(img, [np.array([px(tx + cs * x - sn * y, ty + sn * x + cs * y) for x, y in Bx], np.int32)], True, (0, 0, 255), 1)
        cv2.line(img, px(tx, ty), px(tx + .075 * cs, ty + .075 * sn), (0, 0, 255), 1)
        wp = q["nav"]["wp_h"]
        if wp:
            w = s2w(wp); h = math.atan2(w[1] - ty, w[0] - tx)
            cv2.arrowedLine(img, px(tx, ty), px(tx + .12 * math.cos(h), ty + .12 * math.sin(h)), (0, 160, 0), 1, tipLength=.25)
    cv2.circle(img, px(3.54, 1.80), 5, (0, 140, 255), 2)
    cv2.line(img, (10, n - 12), (10 + 10 * S, n - 12), (0, 0, 0), 3); cv2.putText(img, "10 cm", (12, n - 18), 0, .45, (0, 0, 0), 1)
    return img
L = panel(3.35, 1.95, 0.8, 4, [])
Rr = panel(3.47, 1.78, 0.25, 12, [1038.45, 1038.85, 1039.30, 1039.75, 1040.11, 1040.49])
L = cv2.resize(L, (Rr.shape[1], Rr.shape[0]), interpolation=cv2.INTER_NEAREST)
img = np.hstack([L, np.full((L.shape[0], 8, 3), 80, np.uint8), Rr])
txt = ["g12_s12L3 goal 59 = try (stand S, passage P gap 0.19 m, beyond Bp; SLAM->truth fit). Map: local map end of g59.",
       "path: orange planner drove, red = try route steering (planner Escape/TurnAway overridden). Right: contact boxes",
       "1038.45/1038.85/1039.30/1039.75/1040.11/1040.49, green arrow = try waypoint bearing, orange circle = wardrobe corner"]
for k, s in enumerate(txt): cv2.putText(img, s, (8, 18 + 18 * k), 0, .45, (0, 0, 0), 1)
out = G / "check12/s12_try59.png"; cv2.imwrite(str(out), img); print(out)
