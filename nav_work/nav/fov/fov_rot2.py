"""fov_rot2.py SEED [SEED...]: horizontal AND vertical focal length from camera rotations between nearby frames.
As fov_rot.py, but the prediction uses the full relative rotation from truth trunk pose + logged head quat:
the centre ray of frame i expressed in camera j gives (gx, gy) = (-d_left/d_fwd, -d_up/d_fwd); for focal lengths
F_h, F_v the centre content moves by (F_h*gx, F_v*gy) px. Phase correlation of the central 360x320 band measures it.
Robust least squares through 0 for each axis. Pairs: camera moves < 1.5 cm, rotation 3-12 deg, gap <= 0.6 s."""
import sys, os, math, numpy as np, cv2
os.environ['GDATA'] = '4'; os.environ['POSE'] = 'truth'
OUT = '/Users/samsung-pc/MicroduckLab/nav_work/nav/fov'
base = open('/Users/samsung-pc/MicroduckLab/nav_work/nav/g7/con2.py').read().split('\nrows = []')[0]
ALL = []
for sd in sys.argv[1:]:
    src = base.replace("seed = int(sys.argv[1]); draw = [int(x) for x in sys.argv[2:]]", f"seed = '{sd}'; draw = []")
    exec(src)
    P = [pose(w, 'truth') for n, w in fr]
    C = np.array([c for c, r in P]); RW = [r for c, r in P]
    Hn = cv2.createHanningWindow((360, 320), cv2.CV_32F); cache = {}
    def gray(n):
        if n not in cache:
            im = cv2.imread(f'{CAM}/{n:05d}.jpg', cv2.IMREAD_GRAYSCALE)
            cache[n] = None if im is None else im[160:480].astype(np.float32)
            if len(cache) > 50: cache.pop(next(iter(cache)))
        return cache[n]
    rows = []
    for i in range(len(fr)):
        for j in range(i + 1, min(i + 6, len(fr))):
            if fr[j][1] - fr[i][1] > 0.6: break
            if np.linalg.norm(C[j] - C[i]) > 0.015: continue
            d = RW[j].T @ RW[i][:, 0]
            ang = math.degrees(math.acos(np.clip(d[0], -1, 1)))
            if not 3 <= ang <= 12: continue
            a, b = gray(fr[i][0]), gray(fr[j][0])
            if a is None or b is None: continue
            (du, dv), resp = cv2.phaseCorrelate(a, b, Hn)
            rows.append((-d[1] / d[0], -d[2] / d[0], du, dv, resp, fr[i][0], fr[j][0]))
    R_ = np.array(rows); np.savez(f'{OUT}/fov_rot2_s{sd}.npz', R=R_); ALL.append(R_)
    print(sd, len(R_), 'pairs', flush=True)
A = np.concatenate(ALL); g = A[A[:, 4] > 0.1]
def fit(x, y):
    k = np.median(y[np.abs(x) > 0.03] / x[np.abs(x) > 0.03])
    for _ in range(4):
        r = y - k * x; s = 1.4826 * np.median(np.abs(r)); ok = np.abs(r) < 3 * s + 1
        k = float((x[ok] * y[ok]).sum() / (x[ok] ** 2).sum())
    r = y[ok] - k * x[ok]
    se = math.sqrt((r ** 2).sum() / (ok.sum() - 1) / (x[ok] ** 2).sum())
    return k, se, ok.sum(), float(np.sqrt((r ** 2).mean()))
for name, x, y, half in (('horizontal (upright columns, 360 px)', g[:, 0], g[:, 2], 180), ('vertical (upright rows, 640 px)', g[:, 1], g[:, 3], 320)):
    k, se, n, rms = fit(x, y)
    print(f'{name}: F = {k:.1f} +- {se:.1f} px (n {n} of {len(g)}, residual rms {rms:.1f} px) -> FOV {2 * math.degrees(math.atan(half / abs(k))):.2f} deg')
# cross terms: does the column shift depend on gy (axis swap check)?
X = np.stack([g[:, 0], g[:, 1]], 1)
for name, y in (('du', g[:, 2]), ('dv', g[:, 3])):
    c, *_ = np.linalg.lstsq(X, y, rcond=None); print(f'{name} = {c[0]:.1f}*gx + {c[1]:.1f}*gy (plain LSQ)')
print('expected for fovy 45 on the 360 side: F 434.6 both axes (45.0 x 72.7 deg); HALF 13.1 would need F_h 773')
