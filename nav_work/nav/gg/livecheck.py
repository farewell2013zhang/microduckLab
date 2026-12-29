"""livecheck.py TAG: live camera rows g/TAG.cam.txt (trunk frame) -> world with the true yaw at their sim time; per
2 m (truth travel) window heading error vs the house axis (17.35). Evaluation only."""
import sys, json, math, numpy as np
T = sys.argv[1]
R = [json.loads(l) for l in open(f'g/{T}.jsonl') if l.startswith('{')]
R = [r for r in R if r.get('sim_t') is not None and 'truth' in r]
t = np.array([r['sim_t'] for r in R]); yaw = np.unwrap([r['truth'][2] for r in R]); X = np.array([r['truth'][:2] for r in R])
tr = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(X, axis=0).T))])
C = np.loadtxt(f'g/{T}.cam.txt', ndmin=2)
y = 4 * np.interp(C[:, 0], t, yaw); s4w = C[:, 1] * np.cos(y) + C[:, 2] * np.sin(y); c4w = C[:, 2] * np.cos(y) - C[:, 1] * np.sin(y)
d = np.interp(C[:, 0], t, tr); e = []
for t0 in np.arange(0, d[-1], 2.0):
    m = (d >= t0) & (d < t0 + 2)
    if m.sum() < 3: continue
    c, s = c4w[m].sum(), s4w[m].sum()
    if math.hypot(c, s) / C[m, 3].sum() >= 0.3: e.append(abs(math.degrees(math.atan2(s, c) / 4)))
e = np.array(e); print(f'{T}: {len(C)} rows, {len(e)} windows, |err| median {np.median(e):.2f} p90 {np.percentile(e, 90):.2f} max {e.max():.2f} deg, > 5: {(e > 5).sum()}')
