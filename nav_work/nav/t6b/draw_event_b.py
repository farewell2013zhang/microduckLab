# t6s/draw_event.py RUN.jsonl [SIM_T] [WHAT]: t5b/draw_fall.py for any event (fall, drop approach, collision) at sim time SIM_T (default the run end). Writes RUNDIR/t6event_TAG/WHAT_tT.png.
"""t5b/draw_fall.py RUN.jsonl: the last 20 s before a fall (run end): truth map, robot path (darker = later), heading
(red) and camera direction (body + measured head, blue) every 1 s, mover orange; a strip of head cmd / measured and
body yaw rate below. Writes RUNDIR/t4fail_TAG/fall.png"""
import sys, json, math
from pathlib import Path
import numpy as np, cv2
T = np.load("/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053/truth_map.npz")
occ, tres, tx0, ty0 = T["occ"].astype(bool), float(T["res"]), float(T["x0"]), float(T["y0"]); tdr = T["drop"].astype(bool)
run = sys.argv[1]; tag = Path(run).name[:-6]; T_END = float(sys.argv[2]) if len(sys.argv) > 2 else None; WHAT = sys.argv[3] if len(sys.argv) > 3 else "FALL"
R = [json.loads(l) for l in open(run)]
R = [r for r in R if "truth" in r and "sim_t" in r]
t1 = R[-1]["t"] if T_END is None else min(R, key=lambda r: abs(r["sim_t"] - T_END))["t"]; seg = [r for r in R if t1 - 20 <= r["t"] <= t1 + 2]
S = 80; X0, Y1 = -4.1, 3.1
im = np.full((int(6.2 * S) + 160, int(8.2 * S), 3), 255, np.uint8)
P = lambda x, y: (int((x - X0) * S), int((Y1 - y) * S))
py, px = np.mgrid[0:int(6.2 * S), 0:im.shape[1]]
tj = np.clip(((Y1 - py / S - ty0) / tres).astype(int), 0, occ.shape[0] - 1); ti = np.clip(((X0 + px / S - tx0) / tres).astype(int), 0, occ.shape[1] - 1)
im[:int(6.2 * S)][occ[tj, ti]] = (190, 190, 190)
im[:int(6.2 * S)][tdr[tj, ti] & ~occ[tj, ti]] = (255, 210, 160)  # stairwell (T6s)
lt = -9
for i in range(1, len(seg)):
    a, b = seg[i - 1], seg[i]; g = int(200 * (1 - i / len(seg)))
    cv2.line(im, P(*a["truth"][:2]), P(*b["truth"][:2]), (g, g, g), 2)
    ma, mb = a.get("follow", {}).get("mover_w"), b.get("follow", {}).get("mover_w")
    if ma and mb: cv2.line(im, P(*ma), P(*mb), (0, 140, 255), 2)
    if b["t"] - lt >= 1.0:
        lt = b["t"]; x, y, th = b["truth"]; hj = (b.get("follow", {}).get("head") or {}).get("j", 0.0)
        cv2.line(im, P(x, y), P(x + 0.25 * math.cos(th), y + 0.25 * math.sin(th)), (0, 0, 220), 1)
        cv2.line(im, P(x, y), P(x + 0.4 * math.cos(th + hj), y + 0.4 * math.sin(th + hj)), (220, 80, 0), 1)
x, y, th = seg[-1]["truth"]; cv2.circle(im, P(x, y), 7, (0, 0, 230), 2)
cv2.putText(im, f"{tag} {WHAT} at t={t1:.1f}s (run clock; 20 s before, 2 s after): path black, heading red, camera blue, mover orange", (5, 15), 0, 0.45, (0, 0, 0), 1)
# strip: head cmd (red), measured (blue), body yaw rate (green) vs time; +-1.4 lines
y0 = int(6.2 * S) + 80; ts = [r["t"] for r in seg]
X = lambda t: int(10 + (t - (t1 - 20)) / 20 * (im.shape[1] - 20)); Y = lambda v: int(y0 - v * 40)
for v in (-1.4, 0, 1.4): cv2.line(im, (10, Y(v)), (im.shape[1] - 10, Y(v)), (200, 200, 200), 1)
for i in range(1, len(seg)):
    a, b = seg[i - 1], seg[i]; ha, hb = a.get("follow", {}).get("head") or {}, b.get("follow", {}).get("head") or {}
    if ha and hb:
        cv2.line(im, (X(a["t"]), Y(ha["cmd"])), (X(b["t"]), Y(hb["cmd"])), (0, 0, 220), 1)
        cv2.line(im, (X(a["t"]), Y(ha["j"])), (X(b["t"]), Y(hb["j"])), (220, 80, 0), 1)
    cv2.line(im, (X(a["t"]), Y(a.get("vyaw") or 0)), (X(b["t"]), Y(b.get("vyaw") or 0)), (0, 160, 0), 1)
cv2.putText(im, "head cmd red, head measured blue, body yaw cmd green; grey lines +-1.4 rad", (10, im.shape[0] - 8), 0, 0.42, (0, 0, 0), 1)
out = Path(run).parent / f"t6event_{tag}"; out.mkdir(exist_ok=True)
fn = out / f"{WHAT.lower().replace(' ', '_')}_t{T_END if T_END is not None else t1:.0f}.png"; cv2.imwrite(str(fn), im); print(fn)
