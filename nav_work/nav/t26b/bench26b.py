"""t26b/bench26.py: per-frame cost of the T26 step check (msf26b pc / tile, mask on, + exclusion carry/dilate) and t15 stepfix on real
t9b_l_s42 frames 0..600 (grey 160x90, REALSTEP=real steps, a stand-in exclusion = c3r raw net masks); cv2 1 thread.
Run under taskpolicy -c background (E-core proxy)."""
import sys, time, glob, numpy as np, cv2
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
for p in ('t26b', 't23', 't15', 't7'): sys.path.insert(0, f'{N}/{p}')
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/vision-sim')
import msf26b as MS, stepfix as SF, prior23 as P23
from load import load
cv2.setNumThreads(1); tag = 't9b_l_s42'; F = load(tag, f'{N}/t9/runs')['F']; z = np.load(f'{N}/t19/res/rs_{tag}.npz'); Rr, Cr = z['Rr_cv'], z['Cr']
K = np.array([[108.6, 0, 44.9], [0, 108.6, 79.9], [0, 0, 1.0]])
G = [cv2.resize(cv2.cvtColor(cv2.imread(F['path'][i]), cv2.COLOR_BGR2GRAY), (90, 160), interpolation=cv2.INTER_AREA).astype(np.float32) for i in range(601)]
M = {}
for f in sorted(glob.glob(f'{N}/t19/cache_real/{tag}.c00[0-1].npz')):
    c = np.load(f)
    for j in range(int(c['n'])):
        sh = tuple(c[f'shape_{j}']); m = np.unpackbits(c[f'mask_{j}'])[:int(np.prod(sh))].reshape(sh)
        M[int(c[f'i_{j}'])] = cv2.resize(m * 255, (90, 160), interpolation=cv2.INTER_AREA) > 0
KER = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
def step(i):
    rel = Rr[i].T @ Rr[i - 1]; stp = Rr[i].T @ (Cr[i - 1] - Cr[i]); nrm = Rr[i - 1].T @ np.array([0, 0, -1.0]); return rel, stp, nrm, float(Cr[i - 1][2])
for name in ('sf06', 'pc', 'pcv3'):
    t = []; EX = None
    for i in range(1, 601):
        rel, stp, nrm, h = step(i); t0 = time.perf_counter()
        if name == 'sf06': SF.MAXDEG = 0.6; SF.refine(G[i - 1], G[i], rel, stp, nrm, h, K)
        else:
            if EX is not None: EX = P23.warp(EX, P23.hom(rel, stp, nrm, h, K))
            ex = cv2.dilate((EX > 0.5).astype(np.uint8), KER) > 0 if EX is not None else None
            if name == 'pcv3' and ex is not None: ex = MS.box_widen(ex, None, 0.02, 0.25); MS.tex_frac(G[i], ex)
            MS.refine_m(G[i - 1], G[i], rel, stp, nrm, h, K, ex, 4.0, 'pc')
            b = M.get(i, EX > 0.5 if EX is not None else np.zeros((160, 90), bool)); EX = b.astype(np.float32)
        t.append(time.perf_counter() - t0)
    t = np.array(t[20:]) * 1000
    print(f"BENCH {name:5s} ms/frame mean {t.mean():.2f} p50 {np.median(t):.2f} p90 {np.percentile(t,90):.2f}")
