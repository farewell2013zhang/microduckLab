"""shape.py SEED...: room shape proposes, camera disambiguates, ToF confirms (step G scenario 2, 2026-11-28).
Per spin: ToF cloud (tofver.clouds) and camera landmarks (lm_marks_sSEED.npy of the current run dir, lm2.arr).
Shape proposal (ToF only): nearest-surface range per 2-deg bearing; circular correlation (mean |diff| of ranges, clipped
3 m, over bins both spins saw) of the query profile against every stored spin's -> top K rotation peaks (>= 10 deg apart).
Each peak: tofver-style search th +- 6 deg (2), shift +- 1.0 m (0.1) from 0, refine (0.5 deg, 2.5 cm); f = min of the
two directions (OVL overlap rule). Camera votes at that transform: lm2.score (colour-compatible pairs consistent with
the transform). Writes shape.npz rows (seed, q, s, dist, cam, f, heading_err_deg, pos_err_m, th, dx, dy, peak rank,
true rotation covered by a peak (0/1)).
Env: K (6), RS (6 deg half-width)."""
import sys, os, math, numpy as np
MY = sys.argv[1:]
__file__ = os.path.realpath(__file__); _here = os.path.dirname(__file__)
os.environ.setdefault('OVL', '1')
sys.argv = ['tofver.py']
exec(open(os.path.join(_here, 'tofver.py')).read().split('\nrows = []')[0])
_l2 = open(os.path.join(_here, 'lm2.py')).read().split('\nrows = []')[0]
exec('\n'.join(l for l in _l2.split('\n') if not l.startswith('exec(') and not l.startswith('argv =')))
K = int(os.environ.get('K', '6')); RSH = float(os.environ.get('RS', '6'))


def profile(P):
    r = np.full(180, np.nan)
    if len(P):
        bb = ((np.degrees(np.arctan2(P[:, 1], P[:, 0])) + 180) // 2).astype(int) % 180
        d = np.minimum(np.hypot(P[:, 0], P[:, 1]), 3.0)
        r2 = np.full(180, 9.0); np.minimum.at(r2, bb, d); r[r2 < 9] = r2[r2 < 9]
    return r


def peaks(rq, rs):
    """rotation th (q -> s) candidates: bearing in s = bearing in q + th"""
    sc = np.full(180, np.inf)
    for k in range(180):
        b = np.roll(rs, -k)  # b[i] = rs[i + k]
        m = ~np.isnan(rq) & ~np.isnan(b)
        if m.sum() >= 40:
            sc[k] = np.mean(np.abs(rq[m] - b[m]))
    out = []
    for k in np.argsort(sc):
        if not np.isfinite(sc[k]) or len(out) >= K:
            break
        if all(min(abs(k - o), 180 - abs(k - o)) >= 5 for o in out):
            out.append(int(k))
    return [math.radians(2 * k) for k in out]


def search2(Q, S, th0):
    T, DX, DY = np.meshgrid(th0 + np.radians(np.arange(-RSH, RSH + 0.01, 2)), np.arange(-1.0, 1.01, 0.1), np.arange(-1.0, 1.01, 0.1), indexing='ij')
    f = fscore(Q, S, T.ravel(), DX.ravel(), DY.ravel()); k = int(np.argmax(f))
    t1, x1, y1 = T.ravel()[k], DX.ravel()[k], DY.ravel()[k]
    T, DX, DY = np.meshgrid(t1 + np.radians(np.arange(-2, 2.01, 0.5)), x1 + np.arange(-0.1, 0.101, 0.025), y1 + np.arange(-0.1, 0.101, 0.025), indexing='ij')
    f = fscore(Q, S, T.ravel(), DX.ravel(), DY.ravel()); k = int(np.argmax(f))
    th, d = float(T.ravel()[k]), np.array([DX.ravel()[k], DY.ravel()[k]])
    c_, s2 = math.cos(-th), math.sin(-th); di = -np.array([[c_, -s2], [s2, c_]]) @ d
    fb = float(fscore(S, Q, np.array([-th]), np.array([di[0]]), np.array([di[1]]))[0])
    return min(float(f[k]), fb), th, d


def marks_arr(seed):
    M = np.load(f'lm_marks_s{seed}.npy', allow_pickle=True); info = np.load(f'lm_info_s{seed}.npy')
    A = []
    for ms, inf in zip(M, info):
        L = [dict(b=float(m[0]), L=np.array(m[1:4], float), R=np.array(m[4:7], float), top=m[7], bot=m[8]) for m in ms]
        A.append(arr(L, inf[:2], inf[2]) if L else dict(b=np.zeros(0), L=np.zeros((0, 3)), R=np.zeros((0, 3)), rng=np.zeros(0), p=np.zeros((0, 2))))
    return A


def cam_votes(Q, S, th, d):
    if len(Q['b']) == 0 or len(S['b']) == 0:
        return 0
    cq = (np.linalg.norm(Q['L'][:, None] - S['L'][None], axis=2) < DE) & (np.linalg.norm(Q['R'][:, None] - S['R'][None], axis=2) < DE)
    pairs = np.argwhere(cq)
    return score(Q, S, pairs, th, d) if len(pairs) else 0


rows = []
for seed in map(int, MY):
    CL = clouds(seed); A = marks_arr(seed); PR = [profile(c['P']) for c in CL]
    n = len(CL); cov = []
    for q in range(n):
        for s in range(n):
            if s == q:
                continue
            Q, S = CL[q], CL[s]
            tth = Q['off'] - S['off']; c, s_ = math.cos(-S['off']), math.sin(-S['off'])
            dt = np.array([[c, -s_], [s_, c]]) @ (Q['pos'] - S['pos'])
            dist = float(np.hypot(*(Q['pos'] - S['pos'])))
            pk = peaks(PR[q], PR[s])
            covered = int(any(abs(wrap(p - tth)) < math.radians(RSH + 1) for p in pk))
            if dist < 1.0:
                cov.append(covered)
            for rank, p in enumerate(pk):
                f, th, d = search2(Q, S, p)
                cv = cam_votes(A[q], A[s], th, d)
                rows.append((seed, q, s, dist, cv, f, math.degrees(wrap(th - tth)), float(np.hypot(*(d - dt))), th, d[0], d[1], rank, covered))
        print(f's{seed} q{q} done', flush=True) if q % 8 == 7 else None
    print(f's{seed}: true pairs (< 1 m) {len(cov)}, true rotation covered by a shape peak {np.mean(cov) * 100:.0f}%', flush=True)
np.savez(os.environ.get('OUT', 'shape.npz'), P=np.array(rows, float))
