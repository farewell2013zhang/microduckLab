"""t45/sim45.py DOM OUT P_SET: vision-sim held-out check of the grow test on the t43b sim lock frames (rows == c3m3, lock masks
t43b/out/KEY_S.emask_lg.npz, labels as eval43b), slow-camera subset (sensor turn < 30 deg/s), <= MAXF right + MAXF wrong frames per
sequence. Per frame: region = lock mask, lags 1..16 frames (<= 1 s) to the past (no gap), pairs of THIS frame -> traj_decide.
Compared with the stored rel43b verdict on the same frames (t43b/res/sim_DOM_fin.npz). Also 'standing' = camera moved < 3 cm in the
last 1 s (sensor step). Out OUT.npz rows: seq, i, cls, w, rel verdict, grow verdict (1 move, 2 still, 0 none), standing."""
import sys, os, json, numpy as np, cv2
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
for p in ('t45', 't31', 't34', 't43', 't43b', 't36'): sys.path.insert(0, f'{N}/{p}')
os.environ.setdefault('T31_TEX', f'{N}/t34/tex')
import grow45 as G, sim31, sim34  # noqa
DOM, OUT = sys.argv[1], sys.argv[2]; PS = G.pset(sys.argv[3] if len(sys.argv) > 3 else ''); PP = dict(G.P_DEF); PP.update(PS)
MAXF = int(os.environ.get('MAXF', '40'))
F = np.load(f'{N}/t43b/res/sim_{DOM}_fin.npz'); X = F['X']; names = list(F['names'])
TR = np.load(f'{N}/t36/res/simtruth36.npz'); VC = {'ok': 1, 'rej': 2}
rows = []
for si, q in enumerate(sim31.seqs(DOM)):
    k = q.replace('/', '__')
    if k not in names: continue
    sj = names.index(k); Xs = X[X[:, 0] == sj]
    z = np.load(f'{N}/t43b/out/{k}_S.emask_lg.npz'); masks = dict(zip(z['i'].tolist(), z['m']))
    sel = []
    for c in (1, 0):
        cand = Xs[(Xs[:, 2] == c) & (Xs[:, 3] < 30)]
        if len(cand) > MAXF: cand = cand[np.linspace(0, len(cand) - 1, MAXF).astype(int)]
        sel += [(int(r[1]), int(r[2]), float(r[3]), int(r[7])) for r in cand]
    if not sel: continue
    need = {s[0]: s for s in sel}; last = max(need)
    K = np.asarray(sim31.K(q), float); L = G.Look(K, PS); R = np.eye(3); C = np.zeros(3); hist = []
    for fr in sim31.frames(q, 'S'):
        i = fr['i']
        if i > last: break
        if fr['gap']: R = np.eye(3); C = np.zeros(3); hist = []
        else: R = R @ np.asarray(fr['rel'], float).T; C = C - R @ np.asarray(fr['stp'], float)
        hist.append((fr['sim_t'], C.copy())); hist = hist[-17:]
        if i + 16 < min(need) and i not in need: continue
        L.push(i, fr['sim_t'], cv2.cvtColor(fr['bgr'], cv2.COLOR_BGR2RGB), R, C, i - 16)
        if fr['gap']: L.buf.clear(); L.push(i, fr['sim_t'], cv2.cvtColor(fr['bgr'], cv2.COLOR_BGR2RGB), R, C, i)
        if i not in need or not L.lags: continue
        L.floor = (fr['normal'], fr['height'])
        H2, W2 = L.buf[-1][6].shape[:2]
        om = np.unpackbits(masks[i])[:H2 * W2].reshape(H2, W2).astype(bool) if i in masks else None
        if om is None or not om.any(): continue
        ev = L.region(om, G.foot_zmin(K, om, R, C, L.floor))
        prs = [(fr['sim_t'], fr['sim_t'] - tau, (dx, dy, dz), sg, aa) for (Lg, tau, dx, dy, dz, sg, aa) in ev['pairs']]
        v, _ = G.traj_decide(prs, PP, dict(spread=ev.get('spread', 0), border=ev.get('border', 1)))
        mv = np.linalg.norm(hist[-1][1] - hist[0][1]) if len(hist) > 1 else 0.0
        _, cls, w, rv = need[i]
        rows.append([si, i, cls, w, rv, VC.get(v, 0), int(mv < 0.03)])
    print(DOM, k, len(rows), flush=True)
np.savez(OUT, X=np.array(rows, float))
R_ = np.array(rows, float)
for nm, m in (('all slow', np.ones(len(R_), bool)), ('standing', R_[:, 6] == 1)):
    for c, cn in ((1, 'right'), (0, 'wrong')):
        s = m & (R_[:, 2] == c)
        if s.sum(): print(f'{DOM} {nm} {cn} n={int(s.sum())} rel move {100 * (R_[s, 4] == 1).mean():.1f} grow move {100 * (R_[s, 5] == 1).mean():.1f} grow still {100 * (R_[s, 5] == 2).mean():.1f}')
