"""try_side.py RUN GOAL OUT.png: a try that ended try_fail "side". Truth occupancy (black, liv/bed furniture incl.
low/high parts), the run's local map dump at the end of that goal (odom frame shifted by the odom->truth offset of
the last frame; free green, obstacle blue, drop magenta), true path of the goal (orange), body boxes (red) at the
frames where the robot stood still during the try (vx 0, vyaw 0 = TRY_SIDE hold/fail), SLAM points stand S / passage
P / beyond B mapped to truth by a rigid fit of pose_h to truth over the goal. Right: 0.5 m close-up of the last hold."""
import json, math, sys, numpy as np, cv2
from pathlib import Path
G = Path("/Users/samsung-pc/MicroduckLab/nav_work/nav/g"); run, gl, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
T = np.load("/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053/truth_map.npz")
occ, res, x0, y0 = T["occ"], float(T["res"]), float(T["x0"]), float(T["y0"])
R = [json.loads(l) for l in open(G / f"{run}.jsonl")]
E = [json.loads(l) for l in open(G / f"{run}.explore.jsonl")]
st = [d for d in E if d.get("goal") == gl and "t" in d][0]
en = [d for d in E if d.get("goal") == gl and "result" in d][0]
t0, t1 = st["t"], st["t"] + en["s"]
W = [r for r in R if t0 <= r["t"] <= t1 + 0.05]
A = np.array([r["nav"]["pose_h"][:2] for r in W]); Bt = np.array([r["truth"][:2] for r in W])
dth = np.mean([math.atan2(math.sin(r["truth"][2] - r["nav"]["pose_h"][2]), math.cos(r["truth"][2] - r["nav"]["pose_h"][2])) for r in W])
Rm = np.array([[math.cos(dth), -math.sin(dth)], [math.sin(dth), math.cos(dth)]]); tv = (Bt - A @ Rm.T).mean(0)
s2w = lambda p: tuple(Rm @ np.array(p) + tv)
print("fit rot %.1f deg resid max %.3f m" % (math.degrees(dth), np.abs(Bt - (A @ Rm.T + tv)).max()))
hold = [r for r in W if r["vx"] == 0 and r["vyaw"] == 0]
print("hold frames", len(hold), [round(r["t"], 2) for r in hold][:20])
pts = {"S": st["target"], "P": st["look_at"], "B": st["try"]["beyond"]}
def panel(cx, cy, half, S, boxes):
    n = int(2 * half * 100 * S)
    px = lambda x, y: (int(round((x - (cx - half)) * 100 * S)), int(round(((cy + half) - y) * 100 * S)))
    img = np.full((n, n, 3), 255, np.uint8)
    r = W[-1]; dx, dy = r["truth"][0] - r["odom"][0], r["truth"][1] - r["odom"][1]
    mp = G / f"{run}.jsonl.map{gl}"
    if mp.exists():
        m = np.frombuffer(mp.read_bytes(), np.uint8); org = tuple(map(int, (G / f"{run}.jsonl.map{gl}.org").read_text().split()))
        col = {1: (150, 230, 150), 2: (230, 120, 40), 3: (230, 0, 230), 4: (215, 245, 215)}
        for idx in np.nonzero(m)[0]:
            i, j = idx % 200, idx // 200; xa, ya = (i + org[0]) * 0.05 - 5 + dx, (j + org[1]) * 0.05 - 5 + dy
            if abs(xa - cx) > half + .05 or abs(ya - cy) > half + .05: continue
            cv2.rectangle(img, px(xa, ya + .05), px(xa + .05, ya), col.get(int(m[idx]), (200, 200, 200)), -1)
    for yy in np.arange(cy - half, cy + half, res):
        for xx in np.arange(cx - half, cx + half, res):
            a, b = int((yy - y0) / res), int((xx - x0) / res)
            if 0 <= a < occ.shape[0] and 0 <= b < occ.shape[1] and occ[a, b]:
                cv2.rectangle(img, px(xx, yy + res), px(xx + res, yy), (0, 0, 0), -1)
    for k in range(1, len(W)):
        cv2.line(img, px(*W[k - 1]["truth"][:2]), px(*W[k]["truth"][:2]), (0, 150, 255), 2)
    for nm, p in pts.items():
        w = s2w(p); cv2.circle(img, px(*w), 6, (200, 0, 200), 2); cv2.putText(img, nm, px(w[0] + .02, w[1] + .02), 0, .5, (200, 0, 200), 1)
    for q in boxes:
        tx, ty, th = q["truth"]; cs, sn = math.cos(th), math.sin(th)
        Bx = [(-0.048, -0.071), (0.075, -0.071), (0.075, 0.071), (-0.048, 0.071)]
        cv2.polylines(img, [np.array([px(tx + cs * x - sn * y, ty + sn * x + cs * y) for x, y in Bx], np.int32)], True, (0, 0, 255), 1)
        cv2.line(img, px(tx, ty), px(tx + .075 * cs, ty + .075 * sn), (0, 0, 255), 1)
        wp = q["nav"]["wp_h"]
        if wp:
            w = s2w(wp); h = math.atan2(w[1] - ty, w[0] - tx)
            cv2.arrowedLine(img, px(tx, ty), px(tx + .12 * math.cos(h), ty + .12 * math.sin(h)), (0, 160, 0), 1, tipLength=.25)
    cv2.line(img, (10, n - 12), (10 + 10 * S, n - 12), (0, 0, 0), 3); cv2.putText(img, "10 cm", (12, n - 18), 0, .45, (0, 0, 0), 1)
    cv2.putText(img, f"{run} goal {gl} {en['result']} {en['try_why']}", (5, 15), 0, .45, (0, 0, 0), 1)
    return img
c = np.mean([s2w(p) for p in pts.values()], 0)
L = panel(c[0], c[1], 0.8, 4, hold[-1:] if hold else [])
hq = hold[-1]["truth"] if hold else W[-1]["truth"]
Rr = panel(hq[0], hq[1], 0.25, 12, hold[-3:] if hold else [W[-1]])
L = cv2.resize(L, (Rr.shape[1], Rr.shape[0]), interpolation=cv2.INTER_NEAREST)
cv2.imwrite(out, np.hstack([L, Rr])); print(out)
