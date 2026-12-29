"""nb.py SEED...: neighbour-consistency check for spin-to-spin accepts (design 054 17.30, 2026-11-29).
Map frame of every spin = the run's final SLAM node nearest the spin's odometry centre (as reloc.py, no truth).
For each camera candidate (cam >= 2, >= 1.5 x second) with f >= 0.7 (tofver.search, both directions): the query's
implied map pose; every OTHER stored spin n (n != q, s) whose centre lies within NR m of it: the query put at that same
map pose in n's frame, small refine (+-2 deg, +-0.1 m, for map error), two-direction f and overlap share.
Writes OUT (nb.npz): P rows (seed, q, s, dist, cam, second, f, he, pe) and NB list of [(n, f_n, ov_n, ov_rev_n), ...]."""
import sys, os, json, math, pickle, numpy as np
MY = sys.argv[1:]
__file__ = os.path.realpath(__file__); _here = os.path.dirname(__file__)
sys.argv = ['tofver.py']
exec(open(os.path.join(_here, 'tofver.py')).read().split('\nrows = []')[0])
NR = float(os.environ.get('NR', '1.5'))


def rot(a):
    c, s_ = math.cos(a), math.sin(a); return np.array([[c, -s_], [s_, c]])


def tf_of(seed, CL):  # per spin: (a, o, pn) map = R(a)(p - o) + pn; anchor = the SLAM node active during the spin
    N = json.load(open(f'{NAV}/g/gx4_s{seed}{SUF}.jsonl.slam.json'))['nodes']
    O = np.array([n['odom'] for n in N]); Pn = np.array([n['pose'] for n in N])
    return [(Pn[k, 2] - O[k, 2], O[k, :2].copy(), Pn[k, :2].copy()) for k in anchor_nodes(seed, CL, O)]


def anchor_nodes(seed, CL, O):
    """2026-11-29 fix (17.32): the node nearest in odometry over the WHOLE run can be a later revisit whose
    odometry->map transform is wrong at the spin's time. Use the nodes active during the spin (node k is active from its
    creation row to the next node's), nearest to the spin centre among them. Rows = clouds()'s row list (TKEY rows)."""
    R = [json.loads(l) for l in open(LOGF(seed)) if l.startswith('{"d_odom')]
    R = [r for r in R if r.get(TKEY) is not None]
    DO = np.array([r['d_odom'][:3] for r in R])
    nrow = np.array([int(np.argmin(np.abs(DO - o[:3]).sum(1))) for o in O])
    nrow = np.maximum.accumulate(nrow)
    out = []
    for c in CL:
        k0, k1 = c['rows']
        act = sorted(set(np.searchsorted(nrow, np.arange(k0, k1 + 1), side='right') - 1) - {-1}) or [0]
        out.append(act[int(np.argmin([np.hypot(*(O[k, :2] - c['ctr'])) for k in act]))])
    return out


def two(Q, S, th, d):
    a, ova = fscore(Q, S, np.array([th]), np.array([d[0]]), np.array([d[1]]), ret_ov=True)
    di = -rot(-th) @ d
    b, ovb = fscore(S, Q, np.array([-th]), np.array([di[0]]), np.array([di[1]]), ret_ov=True)
    return min(float(a[0]), float(b[0])), float(ova[0]), float(ovb[0])


def refine(Q, S, th0, d0):
    T, DX, DY = np.meshgrid(th0 + np.radians(np.arange(-2, 2.01, 0.5)), d0[0] + np.arange(-0.1, 0.101, 0.025), d0[1] + np.arange(-0.1, 0.101, 0.025), indexing='ij')
    f = fscore(Q, S, T.ravel(), DX.ravel(), DY.ravel()); k = int(np.argmax(f))
    return float(T.ravel()[k]), np.array([DX.ravel()[k], DY.ravel()[k]])


rows, NB = [], []
for seed in map(int, MY):
    CL = clouds(seed); TF = tf_of(seed, CL)
    MC = [TF[i][2] + rot(TF[i][0]) @ (c['ctr'] - TF[i][1]) for i, c in enumerate(CL)]  # spin centres in the map
    for r in C[C[:, 0] == seed]:
        _, q, s, dist, sc = r[:5]; q, s = int(q), int(s)
        if sc < 2 or sc < 1.5 * max(r[8], 1) or np.isnan(r[10]):
            continue
        Q, S = CL[q], CL[s]
        _, th, d = search(Q, S, r[10], np.array([r[11], r[12]]))
        f, _, _ = two(Q, S, th, d)
        if f < 0.7:
            continue
        a, o, pn = TF[s]
        xm = pn + rot(a) @ (d + S['ctr'] - o); thm = th + a  # query cloud origin and axes in the map
        nb = []
        for n, (an, on, pnn) in enumerate(TF):
            if n in (q, s) or np.hypot(*(MC[n] - xm)) > NR:
                continue
            dn = rot(-an) @ (xm - pnn) + on - CL[n]['ctr']; thn = thm - an  # q -> n, in n's centred frame
            thn, dn = refine(Q, CL[n], thn, dn)
            nb.append((n,) + two(Q, CL[n], thn, dn))
        tth = Q['off'] - S['off']; dt = rot(-S['off']) @ (Q['pos'] - S['pos'])
        rows.append((seed, q, s, dist, sc, r[8], f, math.degrees(wrap(th - tth)), float(np.hypot(*(d - dt)))))
        NB.append(nb)
    print(f's{seed} done', flush=True)
pickle.dump(dict(P=np.array(rows, float), NB=NB), open(os.environ.get('OUT', 'nb.pkl'), 'wb'))
