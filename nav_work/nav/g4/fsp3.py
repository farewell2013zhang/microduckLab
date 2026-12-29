"""fsp3.py SEED... (17.33, 2026-11-29): fsp.py + col 13 = share of far query RAYS (spin centre -> hit, from 0.3 m to
0.15 m before the hit) crossing an OBSTACLE cell, col 14 = share of far points in UNKNOWN cells. Original doc:
fsp.py SEED...: whole-map free-space check for spin-to-spin accepts (design 054 17.31, 2026-11-29).
Map = the run's SLAM grid (g/gx4_sSEED{SUF}.jsonl.slam.grid: FLOOR 0, OBSTACLE 1, DROP 2, UNKNOWN 3; map frame = SLAM
pose frame); each spin placed by its nearest final SLAM node (as reloc.py, no truth). For each camera candidate
(cam >= 2, >= 1.5 x second) with two-direction f >= 0.7: the query's wall points at the implied map pose; v_D = share
of them in FLOOR cells farther than D from any OBSTACLE cell (a wall where the map has seen floor = counter-evidence).
Writes OUT (fsp.npz) rows (seed, q, s, dist, cam, second, f, he, pe, v10, v15, v20, share of points inside known cells)."""
import sys, os, json, math, numpy as np, cv2
MY = sys.argv[1:]
__file__ = os.path.realpath(__file__); _here = os.path.dirname(__file__)
exec(open(os.path.join(_here, 'nb.py')).read().split('\nrows, NB')[0].replace('MY = sys.argv[1:]', ''))


def load_grid(seed):
    raw = open(f'{NAV}/g/gx4_s{seed}{SUF}.jsonl.slam.grid', 'rb').read(); k = raw.index(b'\n')
    h = json.loads(raw[:k]); g = np.frombuffer(raw[k + 1:], np.uint8).reshape(h['h'], h['w'])
    dob = cv2.distanceTransform((g != 1).astype(np.uint8), cv2.DIST_L2, 5) * h['res']  # distance to the nearest obstacle
    return g, dob, h


RMIN = float(os.environ.get('RMIN', '0.8'))
rows = []
for seed in map(int, MY):
    CL = clouds(seed); TF = tf_of(seed, CL); g, dob, hd = load_grid(seed)
    for r in C[C[:, 0] == seed]:
        _, q, s, dist, sc = r[:5]; q, s = int(q), int(s)
        if sc < 2 or sc < 1.5 * max(r[8], 1) or np.isnan(r[10]):
            continue
        Q, S = CL[q], CL[s]
        _, th, d = search(Q, S, r[10], np.array([r[11], r[12]]))
        f, _, _ = two(Q, S, th, d)
        if f < 0.7:
            continue
        a, o, pn = TF[s]; xm = pn + rot(a) @ (d + S['ctr'] - o); thm = th + a
        W = Q['P'] @ rot(thm).T + xm
        i = np.floor((W[:, 0] - hd['x0']) / hd['res']).astype(int); j = np.floor((W[:, 1] - hd['y0']) / hd['res']).astype(int)
        inb = (i >= 0) & (i < hd['w']) & (j >= 0) & (j < hd['h'])
        cell = np.full(len(W), 3); cell[inb] = g[j[inb], i[inb]]
        dd = np.zeros(len(W)); dd[inb] = dob[j[inb], i[inb]]
        far = np.hypot(*Q['P'].T) >= RMIN  # 17.32: L3 ToF noise makes false wall points 0.24-0.58 m ahead; count only farther points
        v = [float(np.mean(((cell == 0) & (dd > D))[far])) if far.any() else 0.0 for D in (0.10, 0.15, 0.20)]
        tth = Q['off'] - S['off']; dt = rot(-S['off']) @ (Q['pos'] - S['pos'])
        Wf = W[far]; L = np.hypot(*(Wf - xm).T); Wf, L = Wf[L >= 0.6], L[L >= 0.6]
        ts = np.arange(0.3, 8.0, 0.05); Sx = xm[0] + np.outer((Wf[:, 0] - xm[0]) / L, ts); Sy = xm[1] + np.outer((Wf[:, 1] - xm[1]) / L, ts)
        valid = ts[None, :] <= (L - 0.15)[:, None]
        si = np.floor((Sx - hd['x0']) / hd['res']).astype(int); sj = np.floor((Sy - hd['y0']) / hd['res']).astype(int)
        ib = (si >= 0) & (si < hd['w']) & (sj >= 0) & (sj < hd['h']) & valid
        ob = np.zeros(si.shape, bool); ob[ib] = g[sj[ib], si[ib]] == 1
        ray = float(np.mean(ob.any(1))) if len(L) else 0.0
        unk = float(np.mean((cell == 3)[far])) if far.any() else 0.0
        rows.append((seed, q, s, dist, sc, r[8], f, math.degrees(wrap(th - tth)), float(np.hypot(*(d - dt))), *v, float(np.mean(cell != 3)), ray, unk))
    print(f's{seed} done', flush=True)
np.savez(os.environ.get('OUT', 'fsp.npz'), P=np.array(rows, float))
