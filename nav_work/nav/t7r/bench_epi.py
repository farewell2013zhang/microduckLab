"""t7r/bench_epi.py THREADS: vpy.epi_evidence / epi_score on one real twin frame triple, repeated; ms per call (run under
taskpolicy -c background for E-cores)."""
import sys, time, numpy as np, cv2
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7r/vpy_t7r'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7q')
import vpy
from common import frames, K
vpy.set_threads(int(sys.argv[1]))
F = [cv2.resize(cv2.cvtColor(f['bgr'], cv2.COLOR_BGR2RGB), (90, 160), interpolation=cv2.INTER_AREA) for f in frames('t7t_l_s9', 3000, 3007)]
Kn = K.copy(); Kn[:2] *= 0.25; R = np.eye(3); t = np.array([0.01, 0, 0.02]); n = np.array([0, 0.8, 0.6]); h = 0.25
for name, fn in (('lv1', lambda: vpy.epi_evidence(F[6], F[5], R, t, Kn, n, h, 1)), ('lv2', lambda: vpy.epi_evidence(F[6], F[5], R, t, Kn, n, h, 2)),
                 ('lv3', lambda: vpy.epi_evidence(F[6], F[0], R, t, Kn, n, h, 3)),
                 ('score', lambda: vpy.epi_score(F[6], F[5], R, t, n, h, Kn, (F[0], R, t, n, h), (F[3], R, t, n, h)))):
    fn(); ts = []
    for _ in range(60):
        t0 = time.perf_counter(); fn(); ts.append(time.perf_counter() - t0)
    print(name, 'ms p50 %.2f min %.2f' % (1000 * np.median(ts), 1000 * min(ts)))
