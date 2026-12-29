"""t24/time24.py FUSE: per-net-frame cost of the T24 output prior alone (warp of the 160x90 previous p by the composed homography +
fusion + renormalisation), python/numpy/cv2, 1 thread; run under taskpolicy -c background (E-core proxy). 2000 calls on random maps."""
import os, sys, time, numpy as np
os.environ['FUSE'] = sys.argv[1]; os.environ['OMP_NUM_THREADS'] = '1'
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t23'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t24')
import cv2; cv2.setNumThreads(1)
import prior23 as P23, prior_rt24 as PR
rng = np.random.default_rng(0); cw = np.array([1.91, 27.0, 0.48, 0.73, 0.25])
p = rng.random((5, 90, 160)); p /= p.sum(0); prev = rng.random((90, 160)).astype(np.float32)
H = np.array([[1.01, 0.002, 1.5], [-0.001, 1.0, 0.7], [1e-5, 0, 1]])
t = []
for k in range(2000):
    t0 = time.perf_counter(); P = P23.warp(prev, H); q, sm = PR.fuse(p, P, cw); t.append(time.perf_counter() - t0)
t = np.array(t[100:]) * 1000
print(f"FUSE {sys.argv[1]} E-core proxy warp+fuse ms per net frame: mean {t.mean():.3f} p50 {np.median(t):.3f} p95 {np.percentile(t,95):.3f}")
