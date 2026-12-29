"""falls_draw.py RUN.jsonl OUT.png (cv2): truth map near the stairwell (occupied grey, stairwell drop pink), the last 12 s
of the truth path (blue -> red by time), every 0.5 s the body heading (black) and the ToF / head direction (green, body
yaw + head j, with the ToF's +-22.5 deg edges); cyan cross = end (fall). Text: reason/act/planner mode/head/free_ahead per 2 s."""
import sys, json, math, numpy as np, cv2
T = np.load("/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053/truth_map.npz")
occ = T["occ"].astype(bool); drop = T["drop"].astype(bool); r = float(T["res"]); x0 = float(T["x0"]); y0 = float(T["y0"])
run, out = sys.argv[1], sys.argv[2]
R = [q for q in (json.loads(l) for l in open(run)) if "truth" in q]
te = R[-1]["sim_t"]; W = [q for q in R if q["sim_t"] >= te - 12]
X0, X1, Y0, Y1 = -1.6, 1.0, -2.2, 0.8; S = 260
Wp, Hp = int((X1 - X0) * S), int((Y1 - Y0) * S)
def px(x, y): return int((x - X0) * S), int((Y1 - y) * S)
img = np.full((Hp, Wp, 3), 255, np.uint8)
yy, xx = np.mgrid[0:Hp, 0:Wp]
wx = X0 + (xx + 0.5) / S; wy = Y1 - (yy + 0.5) / S
ii = ((wx - x0) / r).astype(int); jj = ((wy - y0) / r).astype(int)
img[occ[jj, ii]] = (150, 150, 150); img[drop[jj, ii]] = (170, 170, 255)
for k in range(1, len(W)):
    a = (W[k]["sim_t"] - (te - 12)) / 12
    cv2.line(img, px(*W[k - 1]["truth"][:2]), px(*W[k]["truth"][:2]), (int(255 * (1 - a)), 0, int(255 * a)), 2)
pt = -9
for q in W:
    if q["sim_t"] - pt < 0.5: continue
    pt = q["sim_t"]; x, y, th = q["truth"]; h = (((q.get("follow") or {}).get("head") or {}).get("j")) or 0.0
    cv2.arrowedLine(img, px(x, y), px(x + 0.12 * math.cos(th), y + 0.12 * math.sin(th)), (0, 0, 0), 1, tipLength=0.3)
    a = th + h
    cv2.line(img, px(x, y), px(x + 0.25 * math.cos(a), y + 0.25 * math.sin(a)), (0, 160, 0), 2)
    for s in (-1, 1):
        b = a + s * math.radians(22.5); cv2.line(img, px(x, y), px(x + 0.18 * math.cos(b), y + 0.18 * math.sin(b)), (120, 220, 120), 1)
cv2.drawMarker(img, px(*W[-1]["truth"][:2]), (255, 255, 0), cv2.MARKER_CROSS, 30, 3)
pt = -9; yl = 16
cv2.putText(img, run.split("/")[-1] + ": last 12 s (blue->red), black body, green ToF dir, pink stairwell", (5, yl), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1); yl += 16
for q in W:
    if q["sim_t"] - pt < 2.0: continue
    pt = q["sim_t"]; f = q.get("follow") or {}
    s = f"{q['sim_t'] - te:5.1f}s {f.get('reason')}/{f.get('act')} {str(q.get('mode'))[:10]} head {((f.get('head') or {}).get('j') or 0):.2f} fa {q.get('free_ahead', -1):.2f}"
    cv2.putText(img, s, (5, yl), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1); yl += 15
cv2.imwrite(out, img)
