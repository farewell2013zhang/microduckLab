# bevpair.py SEED [STEP_DEG]: floor bird's-eye alignment for every query keyframe (node c) against every keyframe of
# nodes <= c-3. Camera attitude per keyframe from kf_sSEED.npy (render fit = stand-in for IMU + head encoders).
# Coarse: 6 cm cells, all headings in STEP_DEG steps; fine: 3 cm, +-STEP around the best, 1 deg steps.
# Rows: c, q, j, k, score, overlap_cells, th_est, dfw_est, dlt_est, th_true, dfw_true, dlt_true, view_overlap.
import sys, math, time, numpy as np, cv2
import bev
seed = int(sys.argv[1]); step = float(sys.argv[2]) if len(sys.argv) > 2 else 4.0
METHOD = sys.argv[3] if len(sys.argv) > 3 else 'ncc'; KCOL = 16
CAM = f'/Users/samsung-pc/MicroduckLab/vision-sim/data/stepG_cam/s{seed}'
K = np.load(f'kf_s{seed}.npy')
print('keyframes', len(K), 'excluded (fit cost > 3, truth unknown):', int((K[:, 11] > 3).sum()), flush=True)
K = K[K[:, 11] <= 3]
def lab(img):  # colour in a roughly perceptual space so flat colours differ by hue, not brightness only
    return cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
fr = {}
for r in K:
    n, ni = int(r[0]), int(r[1]); pos, R = r[12:15], r[15:24].reshape(3, 3)
    B, m = bev.make(lab(cv2.imread(f'{CAM}/{n:05d}.jpg')), pos, R)
    m = cv2.erode(m.astype(np.uint8), np.ones((3, 3))) > 0
    fr[n] = (ni, B, m, bev.ground_frame(pos, R))
def down(B, m):
    return cv2.resize(B, (bev.NY // 2, bev.NX // 2), interpolation=cv2.INTER_AREA), cv2.resize(m.astype(np.float32), (bev.NY // 2, bev.NX // 2), interpolation=cv2.INTER_AREA) > 0.99
def rel(ga, gb):
    dx, dy = gb[0] - ga[0], gb[1] - ga[1]; c, s = math.cos(ga[2]), math.sin(ga[2])
    return (gb[2] - ga[2] + math.pi) % (2 * math.pi) - math.pi, c * dx + s * dy, -s * dx + c * dy
def view(g):
    cells = set()
    for a in np.radians(np.linspace(-22.5, 22.5, 31)):
        h = g[2] + a
        for r in np.arange(0.4, 3.0, 0.03):
            x, y = g[0] + r * math.cos(h), g[1] + r * math.sin(h)
            i, jj = int((x - bev.TX0) / bev.TR), int((y - bev.TY0) / bev.TR)
            cells.add((int(x // 0.05), int(y // 0.05)))
            if not (0 <= jj < bev.OCC.shape[0] and 0 <= i < bev.OCC.shape[1]) or bev.OCC[jj, i]: break
    return cells
VW = {n: view(v[3]) for n, v in fr.items()}
if METHOD == 'kappa':  # shared colour palette (k-means over all keyframes' floor cells), labels per keyframe
    X = np.concatenate([v[1][v[2]] for v in fr.values()]).astype(np.float32)
    X = X[np.random.default_rng(0).choice(len(X), min(len(X), 60000), replace=False)]
    _, _, PAL = cv2.kmeans(X, KCOL, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.1), 3, cv2.KMEANS_PP_CENTERS, )
    LB = {n: np.argmin(((v[1][..., None, :] - PAL[None, None]) ** 2).sum(-1), -1) for n, v in fr.items()}
def ov(a, b): A, Bc = VW[a], VW[b]; return len(A & Bc) / max(1, min(len(A), len(Bc)))
class Grid:  # swap module grid size for the coarse pass
    def __init__(s, nx, ny, res): s.v = (nx, ny, res)
    def __enter__(s): s.o = (bev.NX, bev.NY, bev.RES); bev.NX, bev.NY, bev.RES = s.v
    def __exit__(s, *a): bev.NX, bev.NY, bev.RES = s.o
def pair(a, b):
    _, A, Am, _ = fr[a]; _, B, Bm, _ = fr[b]
    if Am.sum() < 400 or Bm.sum() < 400: return (-1, 0, np.nan, np.nan, np.nan)
    if METHOD == 'kappa':
        La, Lb = LB[a], LB[b]
        cm = lambda m: cv2.resize(m.astype(np.float32), (bev.NY // 2, bev.NX // 2), interpolation=cv2.INTER_AREA) > 0.99
        cA, cB = cm(Am), cm(Bm)
        with Grid(bev.NX // 2, bev.NY // 2, bev.RES * 2):
            top, _ = bev.align_kappa(La[::2, ::2], cA, Lb[::2, ::2], cB, np.radians(np.arange(-180, 180, step)), KCOL, min_overlap=100)
        best, _ = bev.align_kappa(La, Am, Lb, Bm, top[1] + np.radians(np.arange(-step, step + 0.1, 1.0)), KCOL, min_overlap=400)
        return best[0], best[4], best[1], best[2], best[3]
    (Ac, Acm), (Bc, Bcm) = down(A, Am), down(B, Bm)
    with Grid(bev.NX // 2, bev.NY // 2, bev.RES * 2):
        top, _ = bev.align(Ac, Acm, Bc, Bcm, np.radians(np.arange(-180, 180, step)), min_overlap=100)
    th0 = top[1]
    best, _ = bev.align(A, Am, B, Bm, th0 + np.radians(np.arange(-step, step + 0.1, 1.0)), min_overlap=400)
    return best[0], best[4], best[1], best[2], best[3]
rows, tp = [], []
keys = sorted(fr)
for a in keys:
    c = fr[a][0]
    for b in keys:
        j = fr[b][0]
        if j > c - 3: continue
        t0 = time.perf_counter(); s, n, th, dfw, dlt = pair(a, b); tp.append(time.perf_counter() - t0)
        tt = rel(fr[a][3], fr[b][3])
        rows.append((c, a, j, b, s, n, th, dfw, dlt, *tt, ov(a, b)))
    print(f'query {a} node {c}: {len(rows)} pairs, pair ms median {1e3*np.median(tp):.0f}', flush=True)
    np.save(f'bp_s{seed}_{METHOD}.npy', np.array(rows, float))
