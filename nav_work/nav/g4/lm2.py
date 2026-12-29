"""lm2.py SEED...: as lm.py, but the match solves rotation AND displacement (Cartwright-Collett: bearings shift with
the displacement). Range of a landmark from where its edge meets the floor (camera 0.25 m high, horizon row 320):
r = 0.25 F / (bot - 320) when 328 < bot < 630 (else no range). Hypotheses: two colour-compatible pairs whose q and s
landmarks both have ranges give a rigid 2-D transform q -> s (lengths agree within 25 %), plus every single pair as a
pure rotation. Inliers (each landmark once): with a q range, the q point mapped into s seen from the s centre within
BT deg of the s bearing (and range within 35 % if s has one); else with an s range, the s point mapped into q within
BT deg; else rotation only within 2*BT. Score = inliers; second = best hypothesis > 20 deg or > 0.5 m away.
Writes lm2_pairs.npz rows (seed, q, s, dist, score, nq, ns, heading_err_deg, second, trans_err_m)."""
import sys, os, math, numpy as np
argv = sys.argv[1:]; sys.argv = ['lm.py']
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'lm.py')).read().split('rows = []')[0])
BT = math.radians(float(os.environ.get('BT', '3')))
CAMH = 0.25


ORACLE = os.environ.get('ORACLE', '0') == '1'  # DIAGNOSTIC ONLY: ranges from the true map (ray at the landmark's true bearing, <= 2.5 m)
if ORACLE:
    _T = np.load('/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053/truth_map.npz')
    _occ, _tr, _x0, _y0 = _T['occ'].astype(bool), float(_T['res']), float(_T['x0']), float(_T['y0'])


def _ray(x, y, a, rmax=2.5):
    for r in np.arange(0.05, rmax, 0.01):
        i, j = int((x + r * math.cos(a) - _x0) / _tr), int((y + r * math.sin(a) - _y0) / _tr)
        if not (0 <= j < _occ.shape[0] and 0 <= i < _occ.shape[1]) or _occ[j, i]:
            return r
    return np.nan


def arr(ms, centre, off=0.0):
    b = np.array([m['b'] for m in ms]); L = np.array([m['L'] for m in ms]); R_ = np.array([m['R'] for m in ms])
    bot = np.array([m['bot'] for m in ms], float)
    rng = np.where((bot > HOR + 8) & (bot < 630), CAMH * F / np.maximum(bot - HOR, 1), np.nan)
    if ORACLE:
        rng = np.array([_ray(centre[0], centre[1], bb + off) for bb in b])
    pts = np.stack([rng * np.cos(b), rng * np.sin(b)], 1)
    return dict(b=b, L=L, R=R_, rng=rng, p=pts)


def score(Q, S, pairs, th, d):
    c, s_ = math.cos(th), math.sin(th)
    Rm = np.array([[c, -s_], [s_, c]])
    qi, si = pairs[:, 0], pairs[:, 1]
    ok = np.zeros(len(pairs), bool)
    hq = ~np.isnan(Q['rng'][qi])
    if hq.any():
        p = Q['p'][qi[hq]] @ Rm.T + d
        bb = np.arctan2(p[:, 1], p[:, 0]); rr = np.hypot(p[:, 0], p[:, 1])
        e = np.abs((bb - S['b'][si[hq]] + np.pi) % (2 * np.pi) - np.pi) < BT
        rs = S['rng'][si[hq]]
        e &= np.isnan(rs) | (np.abs(rr - rs) < 0.35 * np.maximum(rr, rs))
        ok[hq] = e
    hs = ~hq & ~np.isnan(S['rng'][si])
    if hs.any():
        p = (S['p'][si[hs]] - d) @ Rm  # inverse
        bb = np.arctan2(p[:, 1], p[:, 0])
        ok[hs] = np.abs((bb - Q['b'][qi[hs]] + np.pi) % (2 * np.pi) - np.pi) < BT
    hn = ~hq & ~hs
    if hn.any():
        ok[hn] = np.abs((S['b'][si[hn]] - Q['b'][qi[hn]] - th + np.pi) % (2 * np.pi) - np.pi) < 2 * BT
    used_q, used_s, n = set(), set(), 0
    for k in np.where(ok)[0]:
        if qi[k] not in used_q and si[k] not in used_s:
            used_q.add(qi[k]); used_s.add(si[k]); n += 1
    return n


def match2(Q, S):
    if len(Q['b']) == 0 or len(S['b']) == 0:
        return 0, None, None, 0
    cq = (np.linalg.norm(Q['L'][:, None] - S['L'][None], axis=2) < DE) & (np.linalg.norm(Q['R'][:, None] - S['R'][None], axis=2) < DE)
    pairs = np.argwhere(cq)
    if len(pairs) == 0:
        return 0, None, None, 0
    hyps = []
    for qi, si in pairs:  # pure rotation
        hyps.append((float(wrap(S['b'][si] - Q['b'][qi])), np.zeros(2)))
    rp = [k for k, (qi, si) in enumerate(pairs) if not np.isnan(Q['rng'][qi]) and not np.isnan(S['rng'][si])]
    for a in range(len(rp)):
        for b in range(a + 1, len(rp)):
            (q1, s1), (q2, s2) = pairs[rp[a]], pairs[rp[b]]
            if q1 == q2 or s1 == s2:
                continue
            vq = Q['p'][q2] - Q['p'][q1]; vs = S['p'][s2] - S['p'][s1]
            lq, ls = np.hypot(*vq), np.hypot(*vs)
            if lq < 0.2 or abs(lq - ls) > 0.25 * max(lq, ls):
                continue
            th = math.atan2(vs[1], vs[0]) - math.atan2(vq[1], vq[0])
            c, s_ = math.cos(th), math.sin(th)
            d = S['p'][s1] - np.array([[c, -s_], [s_, c]]) @ Q['p'][q1]
            if np.hypot(*d) < 3.0:
                hyps.append((float(wrap(th)), d))
    sc = [(score(Q, S, pairs, th, d), th, d) for th, d in hyps]
    sc.sort(key=lambda x: -x[0])
    n, th, d = sc[0]
    sec = max([x[0] for x in sc if abs(wrap(x[1] - th)) > math.radians(20) or np.hypot(*(x[2] - d)) > 0.5], default=0)
    return n, th, d, sec


rows = []
for seed in map(int, argv):
    fr = frames(seed); sp = spins(fr)
    A, info = [], []
    for a, b in sp:
        ms = spin_marks(fr, a, b)
        off = float(np.angle(np.mean([np.exp(1j * (fr[k][1][2] - fr[k][2][2])) for k in range(a, b + 1)])))
        pos = np.mean([fr[k][1][:2] for k in range(a, b + 1)], 0)
        A.append(arr(ms, pos, off)); info.append((pos, off))
    print(f's{seed}: {len(sp)} spins, landmarks {[len(x["b"]) for x in A]}, with range {[int((~np.isnan(x["rng"])).sum()) for x in A]}')
    for qi in range(len(sp)):
        for si in range(len(sp)):
            if si == qi:
                continue
            n, th, d, sec = match2(A[qi], A[si])
            dist = float(np.hypot(*(info[qi][0] - info[si][0])))
            if th is None:
                rows.append((seed, qi, si, dist, 0, len(A[qi]['b']), len(A[si]['b']), np.nan, 0, np.nan, np.nan, np.nan, np.nan)); continue
            tth = info[qi][1] - info[si][1]
            c, s_ = math.cos(-info[si][1]), math.sin(-info[si][1])
            dt = np.array([[c, -s_], [s_, c]]) @ (info[qi][0] - info[si][0])
            rows.append((seed, qi, si, dist, n, len(A[qi]['b']), len(A[si]['b']), math.degrees(wrap(th - tth)), sec, float(np.hypot(*(d - dt))), th, d[0], d[1]))
np.savez('lm2o_pairs.npz' if ORACLE else 'lm2_pairs.npz', P=np.array(rows, float))
print('pairs', len(rows))
