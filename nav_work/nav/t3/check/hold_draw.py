"""t3/check/hold_draw.py RUN.jsonl T0 T1 OUT.png: one hold episode - truth map grey, mover path orange (dark = late),
robot red with heading and camera wedge (+-13.1 deg) at T0 and T1, held estimate mode blue."""
import sys, json, math
import numpy as np, cv2
run, T0, T1, out = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
T = np.load("/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053/truth_map.npz")
occ, tres, tx0, ty0 = T["occ"].astype(bool), float(T["res"]), float(T["x0"]), float(T["y0"])
def rel(p, q):
    dx, dy = q[0] - p[0], q[1] - p[1]; c, s = math.cos(p[2]), math.sin(p[2]); return [c * dx + s * dy, -s * dx + c * dy]
def comp(p, d):
    c, s = math.cos(p[2]), math.sin(p[2]); return [p[0] + c * d[0] - s * d[1], p[1] + s * d[0] + c * d[1]]
R = [json.loads(l) for l in open(run) if l.startswith('{"')]
W = [f for f in R if f.get("follow") and T0 <= f["sim_t"] <= T1]
S = 120; X0, Y1 = -4.1, 3.1; im = np.full((int(6.2 * S), int(8.2 * S), 3), 255, np.uint8)
P = lambda x, y: (int((x - X0) * S), int((Y1 - y) * S))
py, px = np.mgrid[0:im.shape[0], 0:im.shape[1]]
tj = np.clip(((Y1 - py / S - ty0) / tres).astype(int), 0, occ.shape[0] - 1); ti = np.clip(((X0 + px / S - tx0) / tres).astype(int), 0, occ.shape[1] - 1)
im[occ[tj, ti]] = (200, 200, 200)
for i in range(1, len(W)):
    a, b = W[i - 1]["follow"]["mover_w"], W[i]["follow"]["mover_w"]; g = int(200 * (1 - i / len(W)))
    cv2.line(im, P(*a), P(*b), (0, 100 + g // 3, 255 - g // 2), 2)
    e = W[i]["follow"].get("est")
    if e and i % 10 == 0:
        w = comp(W[i]["truth"], rel(W[i]["odom"], e["mode"])); cv2.circle(im, P(*w), 3, (255, 80, 0), -1)
for f, lab in ((W[0], "start"), (W[-1], "end")):
    r = f["truth"]; cv2.circle(im, P(r[0], r[1]), 8, (0, 0, 230), 2)
    for s in (-1, 1):
        a = r[2] + s * math.radians(13.1); cv2.line(im, P(r[0], r[1]), P(r[0] + 1.5 * math.cos(a), r[1] + 1.5 * math.sin(a)), (0, 0, 230), 1)
cv2.putText(im, f"{run.split('/')[-1]} t {T0:.0f}-{T1:.0f}: 'still' drop at give-way -> hold; mover walks through and away; robot stands", (5, 15), 0, 0.45, (0, 0, 0), 1)
cv2.putText(im, "mover orange (dark = late), held estimate mode blue, robot red + camera wedge", (5, 32), 0, 0.45, (0, 0, 0), 1)
cv2.imwrite(out, im); print(out)
