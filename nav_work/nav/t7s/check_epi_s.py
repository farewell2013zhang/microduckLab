"""t7s/check_epi_s.py VPY_DIR OUT.npz [TAG F0 F1]: vpy.epi_score on the recorded frames as trk_s.py calls it (every 2nd
frame, history as epi_cue.history_pairs); saves every (s, c1) and the per-call ms (for bit-exact checks between builds)."""
import sys, os, time
sys.path.insert(0, sys.argv[1]); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7q'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/vision-sim')
import numpy as np, cv2
import vpy
assert vpy.__file__.startswith(sys.argv[1])
from collections import deque
from common import frames, K
import epi_cue as EC
vpy.set_threads(int(os.environ.get('VPY_THREADS', '1')))
tag = sys.argv[3] if len(sys.argv) > 3 else 't7t_l_s9'; f0 = int(sys.argv[4]) if len(sys.argv) > 4 else 3000; f1 = int(sys.argv[5]) if len(sys.argv) > 5 else 3300
NW, NH = 90, 160
Kn = K.astype(float).copy(); Kn[:2] *= NW / 360.0
f64 = lambda a: np.ascontiguousarray(a, np.float64)
HFs, HS, HL = deque(maxlen=EC.LONG_CAP + 1), deque(maxlen=EC.LONG_CAP + 1), deque(maxlen=EC.LONG_CAP + 1)
S, C, T = [], [], []; nn = 0; fp = None
for fr in frames(tag, f0, f1):
    small = cv2.resize(cv2.cvtColor(fr['bgr'], cv2.COLOR_BGR2RGB), (NW, NH), interpolation=cv2.INTER_AREA)
    HFs.append(small); HS.append(None if fr['gap'] else (fr['rel'], fr['stp'])); HL.append((fr['normal'], fr['height']))
    if fp is not None and nn % 2 == 0:
        past = mid = None
        if len(HFs) >= 3 and HS[-1] is not None:
            _a, _b, _c, _d, _e, past, mid = EC.history_pairs(list(HFs), list(HS), list(HL))
        cv = lambda q: None if q is None else (q[0], f64(q[1]), f64(q[2]), f64(q[3]), float(q[4]))
        t0 = time.perf_counter()
        s, c1 = vpy.epi_score(HFs[-1], HFs[-2], f64(fr['rel']), f64(fr['stp']), f64(fp[0]), float(fp[1]), f64(Kn), cv(past), cv(mid))
        T.append((time.perf_counter() - t0) * 1000); S.append(s); C.append(c1)
    nn += 1; fp = (fr['normal'], fr['height'])
np.savez_compressed(sys.argv[2], s=np.array(S), c=np.array(C), t=np.array(T))
print(sys.argv[1].split('/')[-1], 'calls', len(T), 'ms p50 %.2f p95 %.2f' % (np.median(T), np.percentile(T, 95)))
