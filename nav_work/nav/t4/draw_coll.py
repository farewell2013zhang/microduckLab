"""t4/draw_coll.py RUN.jsonl T [OUT.png]: zoomed drawing of a collision at log time t=T (score_run 't'): truth map
grey, robot truth path 30 s before .. 5 s after (dark = later), body heading red and head (camera / ToF) direction
blue every 1 s, the robot box at T, mover orange, follow act / goal kind and head yaw printed."""
import sys, json, math, numpy as np, cv2
D53 = "/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053/"
T = np.load(D53 + "truth_map.npz"); occ, tres, tx0, ty0 = T["occ"].astype(bool), float(T["res"]), float(T["x0"]), float(T["y0"])
run, tc = sys.argv[1], float(sys.argv[2])
out = sys.argv[3] if len(sys.argv) > 3 else run[:-6] + f"_coll_t{tc:.0f}.png"
R = [json.loads(l) for l in open(run)]
R = [f for f in R if "truth" in f and "t" in f]
seg = [f for f in R if tc - 30 <= f["t"] <= tc + 5]
c0 = min(R, key=lambda f: abs(f["t"] - tc))
cx, cy = c0["truth"][0], c0["truth"][1]
S = 250; W = 2.4
im = np.full((int(W * S), int(W * S), 3), 255, np.uint8)
P = lambda x, y: (int((x - cx + W / 2) * S), int((cy + W / 2 - y) * S))
py, px = np.mgrid[0:im.shape[0], 0:im.shape[1]]
tj = np.clip(((cy + W / 2 - py / S - ty0) / tres).astype(int), 0, occ.shape[0] - 1); ti = np.clip(((cx - W / 2 + px / S - tx0) / tres).astype(int), 0, occ.shape[1] - 1)
im[occ[tj, ti]] = (170, 170, 170)
last = -9
for i in range(1, len(seg)):
    a, b = seg[i - 1], seg[i]; g = int(200 * (1 - i / len(seg)))
    cv2.line(im, P(*a["truth"][:2]), P(*b["truth"][:2]), (g, g, g), 2)
    if b["t"] - last >= 1.0:
        last = b["t"]; tr = b["truth"]; hj = ((b.get("follow") or {}).get("head") or {}).get("j", 0.0)
        cv2.line(im, P(tr[0], tr[1]), P(tr[0] + 0.12 * math.cos(tr[2]), tr[1] + 0.12 * math.sin(tr[2])), (0, 0, 220), 1)
        cv2.line(im, P(tr[0], tr[1]), P(tr[0] + 0.2 * math.cos(tr[2] + hj), tr[1] + 0.2 * math.sin(tr[2] + hj)), (220, 120, 0), 1)
    m = (b.get("follow") or {}).get("mover_w")
    if m: cv2.circle(im, P(*m), 2, (0, 140, 255), -1)
tr = c0["truth"]; c, s = math.cos(tr[2]), math.sin(tr[2])
box = [(-0.048, -0.071), (0.075, -0.071), (0.075, 0.071), (-0.048, 0.071)]
pts = np.array([P(tr[0] + c * x - s * y, tr[1] + s * x + c * y) for x, y in box], np.int32)
cv2.polylines(im, [pts], True, (0, 0, 255), 2)
fo = c0.get("follow") or {}
txt = f"{run.split('/')[-1][:-6]} t={tc:.1f} kind {fo.get('kind')} act {fo.get('act')} mode {c0.get('mode')} head j {(fo.get('head') or {}).get('j')}"
cv2.putText(im, txt, (5, 15), 0, 0.45, (0, 0, 0), 1)
cv2.putText(im, "path dark=late, body heading red, head direction blue (1 s), box at T red, mover orange; 2.4 m view", (5, 32), 0, 0.4, (0, 0, 0), 1)
cv2.imwrite(out, im); print(out)
# frames around T
for f in R:
    if tc - 3 <= f["t"] <= tc + 1:
        fo = f.get("follow") or {}
        print(round(f["t"], 2), fo.get("kind"), f.get("mode"), "vx", f.get("vx"), "vyaw", f.get("vyaw"), "head", (fo.get("head") or {}).get("j"))
