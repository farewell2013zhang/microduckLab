"""vmh.py TAG: step G camera Manhattan heading, signal test (design 054 17.34, 2026-11-29).
Per frame (every STEP-th): long straight edges below the horizon (HoughLinesP on con2 long edges, >= FLEN px), projected
to the floor with the camera pose (POSE=truth here: the test asks whether the LINES carry the house axis; on the robot
pitch/roll come from IMU+head, yaw is what is measured), directions in the world; per frame the 4-theta resultant of
length-weighted directions. Windows of WIN m walked (truth path): axis offset = circular mean / 4, confidence = resultant.
Truth house axis = 0 (apartment walls run along world x/y), so the offset IS the heading measurement error.
Writes vmh_TAG.npz rows (frame, sim t, travel, sum cos4, sum sin4, weight, n segs)."""
import sys, os, math, numpy as np, cv2
TAG = sys.argv[1]
os.environ.setdefault('GDATA', '4'); os.environ.setdefault('POSE', 'truth')
src = open('/Users/samsung-pc/MicroduckLab/nav_work/nav/g7/con2.py').read().split('\nrows = []')[0]
src = src.replace("seed = int(sys.argv[1]); draw = [int(x) for x in sys.argv[2:]]", "seed = sys.argv[1]; draw = []")
exec(src)
FLEN = int(os.environ.get('FLEN', '40')); MAXR = float(os.environ.get('MAXR', '3.0')); STEP = int(os.environ.get('STEP', '3'))
rows = []
TILT = float(os.environ.get('TILT', '0')); TBIAS = float(os.environ.get('TBIAS', '0')); rng = np.random.default_rng(1)
TR = np.array([r['truth'][:2] for r in R]); trav = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(TR, axis=0).T))])
for i in range(0, len(fr), STEP):
    n, w = fr[i]
    im = cv2.imread(f'{CAM}/{n:05d}.jpg')
    if im is None: continue
    C, Rw = pose(w - LAT, 'truth')
    if TILT > 0 or TBIAS != 0:  # attitude error test (17.34): random pitch/roll error TILT deg (sd) + constant TBIAS deg, about level axes
        ex, ey = np.radians(rng.normal(0, TILT, 2) + TBIAS)
        Rx = np.array([[1, 0, 0], [0, math.cos(ex), -math.sin(ex)], [0, math.sin(ex), math.cos(ex)]])
        Ry = np.array([[math.cos(ey), 0, math.sin(ey)], [0, 1, 0], [-math.sin(ey), 0, math.cos(ey)]])
        Rw = Rx @ Ry @ Rw
    E = edges(im).astype(np.uint8) * 255
    L = cv2.HoughLinesP(E, 1, np.pi / 360, 30, minLineLength=FLEN, maxLineGap=4)
    c4 = s4 = wt = 0.0; ns = 0
    if L is not None:
        for x1, y1, x2, y2 in L[:, 0]:
            d = pix_dir(Rw, np.array([x1, x2], float), np.array([y1, y2], float))
            if (d[:, 2] > -0.03).any(): continue
            P = C + d * (C[2] / -d[:, 2])[:, None]
            if np.hypot(*(P[:, :2] - C[:2]).T).max() > MAXR: continue
            v = P[1, :2] - P[0, :2]; ln = float(np.hypot(*v))
            if ln < 0.15: continue
            a = math.atan2(v[1], v[0]); c4 += ln * math.cos(4 * a); s4 += ln * math.sin(4 * a); wt += ln; ns += 1
    k = int(np.clip(np.searchsorted(wall, w), 0, len(wall) - 1))
    rows.append((n, w, trav[k], c4, s4, wt, ns))
    if len(rows) % 300 == 0: print(len(rows), 'frames', flush=True)
np.savez(f'vmh_{TAG}{os.environ.get("OTAG", "")}.npz', P=np.array(rows, float))
P = np.array(rows, float); WIN = float(os.environ.get('WIN', '2.0'))
res = []
for t0 in np.arange(0, P[-1, 2], WIN):
    S = P[(P[:, 2] >= t0) & (P[:, 2] < t0 + WIN)]
    if len(S) < 3 or S[:, 5].sum() <= 0: continue
    c, s = S[:, 3].sum(), S[:, 4].sum(); conf = math.hypot(c, s) / S[:, 5].sum()
    res.append((t0, math.degrees(math.atan2(s, c) / 4), conf, len(S)))
res = np.array(res)
for cmin in (0.0, 0.2, 0.3, 0.45):
    m = res[:, 2] >= cmin
    e = np.abs(res[m, 1])
    print(f'{TAG} windows {WIN} m conf >= {cmin}: {m.sum()}/{len(res)}  |err| median {np.median(e):.2f} p90 {np.percentile(e, 90):.2f} max {e.max():.2f} deg, > 5 deg: {(e > 5).sum()}')
