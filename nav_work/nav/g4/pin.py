"""pin.py SEED...: pinning check for tofver accepts (design 054 17.29, 2026-11-29).
For every lm2 pair with camera votes >= 2 and >= 1.5 x second: tofver.search from the camera hypothesis, f = min of both
directions (OVL rule). If f >= 0.7: the same two-direction score with the found pose moved 0.3 m in 36 directions
(stored frame) -> max = fs; and turned +-5 deg about the query centre -> max = fr. A pinned pose has f clearly above
fs and fr; a pose that slides along one wall keeps fs close to f.
Writes OUT (pin.npz) rows (seed, q, s, dist, cam, second, f, heading_err_deg, pos_err_m, fs, fr)."""
import sys, os, math, numpy as np
MY = sys.argv[1:]
__file__ = os.path.realpath(__file__); _here = os.path.dirname(__file__)
sys.argv = ['tofver.py']
exec(open(os.path.join(_here, 'tofver.py')).read().split('\nrows = []')[0])
SH = float(os.environ.get('PSH', '0.3')); RO = math.radians(float(os.environ.get('PRO', '5')))


def f2(Q, S, th, d):  # both directions, arrays th (n,), d (n, 2)
    a = fscore(Q, S, th, d[:, 0], d[:, 1])
    c, s_ = np.cos(-th), np.sin(-th)
    ix = -(c * d[:, 0] - s_ * d[:, 1]); iy = -(s_ * d[:, 0] + c * d[:, 1])
    b = np.array([fscore(S, Q, th[k:k + 1] * -1, ix[k:k + 1], iy[k:k + 1])[0] for k in range(len(th))])
    return np.minimum(a, b)


rows = []
A = np.radians(np.arange(0, 360, 10))
for seed in map(int, MY):
    CL = clouds(seed)
    for r in C[C[:, 0] == seed]:
        _, q, s, dist, sc = r[:5]; q, s = int(q), int(s)
        if sc < 2 or sc < 1.5 * max(r[8], 1) or np.isnan(r[10]):
            continue
        Q, S = CL[q], CL[s]
        _, th, d = search(Q, S, r[10], np.array([r[11], r[12]]))
        f = float(f2(Q, S, np.array([th]), d[None])[0])
        fs = fr = np.nan
        if f >= 0.7:
            fs = float(f2(Q, S, np.full(len(A), th), d[None] + SH * np.stack([np.cos(A), np.sin(A)], 1)).max())
            # turn about the query centre (the query cloud's origin): rotation th +- RO, translation unchanged
            fr = float(f2(Q, S, np.array([th - RO, th + RO]), np.stack([d, d])).max())
        tth = Q['off'] - S['off']; c, s_ = math.cos(-S['off']), math.sin(-S['off'])
        dt = np.array([[c, -s_], [s_, c]]) @ (Q['pos'] - S['pos'])
        rows.append((seed, q, s, dist, sc, r[8], f, math.degrees(wrap(th - tth)), float(np.hypot(*(d - dt))), fs, fr))
    print(f's{seed} done', flush=True)
np.savez(os.environ.get('OUT', 'pin.npz'), P=np.array(rows, float))
