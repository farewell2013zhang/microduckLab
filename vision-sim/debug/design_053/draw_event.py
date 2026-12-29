"""draw_event.py RUN.jsonl T0 T1 OUT.png: zoom on a stretch of a vnav-twin run (world frame, 600 px per m).
Static obstacles' exact footprints black, movable ones grey; the duck's collision box at each frame (every 10th),
green when clear, red when it overlaps a static obstacle; the true trunk path blue; planner mode per box
(W walk / T turn / L look) written beside the first box of each mode change."""
import json, sys, pickle
import numpy as np, cv2
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from geom2d import sd

H = Path(__file__).parent
SH = pickle.load(open(H / "truth_shapes.pkl", "rb"))
BX = np.array([[-0.048, -0.071], [0.075, -0.071], [0.075, 0.071], [-0.048, 0.071]])
R = [json.loads(l) for l in open(sys.argv[1])]
t0, t1 = float(sys.argv[2]), float(sys.argv[3])
S = [r for r in R if t0 <= r["t"] <= t1]
P = np.array([r["truth"][:2] for r in S])
lo, hi = P.min(0) - 0.3, P.max(0) + 0.3
PX = 600  # px per m
W, Hh = int((hi[0] - lo[0]) * PX), int((hi[1] - lo[1]) * PX)
img = np.full((Hh, W, 3), 255, np.uint8)


def px(xy):
    xy = np.atleast_2d(xy)
    return np.stack([(xy[:, 0] - lo[0]) * PX, Hh - (xy[:, 1] - lo[1]) * PX], -1).astype(np.int32)


def body(tr):
    c, s = np.cos(tr[2]), np.sin(tr[2])
    return np.array([[tr[0] + c * x - s * y, tr[1] + s * x + c * y] for x, y in BX])


for n, Pg, mv in SH:
    cv2.fillPoly(img, [px(Pg)], (170, 170, 170) if mv else (0, 0, 0))
cv2.polylines(img, [px(P)], False, (200, 120, 0), 1)
last = None
for k, r in enumerate(S):
    m = r["mode"][0]
    A = body(r["truth"])
    hit = min((sd(A, Pg) for _, Pg, mv in SH if not mv and np.all(r["truth"][:2] >= Pg.min(0) - 0.3) and np.all(r["truth"][:2] <= Pg.max(0) + 0.3)), default=1) < 0
    if k % 10 == 0 or hit:
        cv2.polylines(img, [px(A)], True, (0, 0, 230) if hit else (0, 170, 0), 1)
    if m != last:
        q = px(r["truth"][:2])[0]
        cv2.putText(img, f"{m}{r['t']:.0f}", (int(q[0]) + 4, int(q[1]) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (120, 0, 120), 1)
        last = m
cv2.putText(img, f"{Path(sys.argv[1]).name} t={t0}-{t1}s  600 px = 1 m", (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
cv2.imwrite(sys.argv[4], img)
print(sys.argv[4], img.shape)
