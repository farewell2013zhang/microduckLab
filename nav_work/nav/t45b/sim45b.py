"""t45b/sim45b.py DOM OUT P_SET: vision-sim held-out check of the T45b look test on STANDING c3m3 lock frames (rows / labels as
t43b eval43b: t43b/res/sim_DOM_fin.npz, lock masks t43b/out/KEY_S.emask_lg.npz). Standing = camera path < 3 cm AND turn < 30 deg/s
over the last 1 s (sensor pose, step S, births45b.sim_pose) and logged turn < 30 deg/s. <= MAXF right + MAXF wrong frames per sequence.
Per frame i: new test on the window ending at i (window start = i - W, candidate = lock mask there, followed), W 0.5 / 1.0 s;
E4 = fixate42 replica on frames i-3..i (lock masks, sensor-pose floor homography); R4 = stored rel43b verdict at i (fin).
Out OUT.npz X rows: si, i, cls (1 right / 0 wrong), foot depth, G5 look/tile/comb, G10 look/tile/comb, E4, R4, ms
(codes 0 none, 1 ok=move, 2 rej=still, 3 unk). Prints one summary line per class."""
import sys, os, numpy as np, cv2
from collections import deque
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
for p in ('t45b', 't31', 't34'): sys.path.insert(0, f'{N}/{p}')
os.environ.setdefault('T31_TEX', f'{N}/t34/tex')
import sim31, sim34  # noqa
import grow45b as B, test45b as TB, births45b as BB
DOM, OUT = sys.argv[1], sys.argv[2]; PS = B.pset(sys.argv[3] if len(sys.argv) > 3 else ''); PP = dict(B.P_DEF); PP.update(PS)
MAXF = int(os.environ.get('MAXF', '15')); VC = {'none': 0, 'timeout': 0, 'ok': 1, 'rej': 2, 'unk': 3}; RV = {1: 1, 2: 2, 0: 3}
F = np.load(f'{N}/t43b/res/sim_{DOM}_fin.npz'); X = F['X']; names = list(F['names'])
rows = []
for si, q in enumerate(sim31.seqs(DOM)):
    key = q.replace('/', '__')
    if key not in names: continue
    Xs = X[X[:, 0] == names.index(key)]
    R, C, t, fps = BB.sim_pose(q)
    def standing(i):
        j = i
        while j > 0 and t[i] - t[j - 1] <= 1.0 + 1e-6: j -= 1
        if t[i] - t[j] < 0.9: return False
        path = sum(np.linalg.norm(C[k + 1] - C[k]) for k in range(j, i)); turn = sum(BB.ang(R[k], R[k + 1]) for k in range(j, i))
        return path < 0.03 and turn / max(t[i] - t[j], 1e-3) < 30.0
    sel = {}
    for c in (1, 0):
        cand = [r for r in Xs if r[2] == c and r[3] < 30 and int(r[1]) < len(t) and standing(int(r[1]))]
        if len(cand) > MAXF: cand = [cand[k] for k in np.linspace(0, len(cand) - 1, MAXF).astype(int)]
        for r in cand: sel[int(r[1])] = (c, int(r[7]))
    if not sel: continue
    z = np.load(f'{N}/t43b/out/{key}_S.emask_lg.npz'); MK = dict(zip(z['i'].tolist(), z['m'])); masks = {}
    K = np.asarray(sim31.K(q), float); buf = deque(maxlen=int(1.1 * fps) + 3); last = max(sel)
    for fr in sim31.frames(q, 'S'):
        i = fr['i']
        if i > last: break
        if fr['gap'] and i > 0: buf.clear()
        f = dict(k=i, t=float(fr['sim_t']), rgb=cv2.cvtColor(fr['bgr'], cv2.COLOR_BGR2RGB), R=R[i], C=C[i], nr=np.asarray(fr['normal'], float),
                 h=float(fr['height']), gap=bool(fr['gap']), cells=None)
        f['fl'] = (f['nr'], f['h']); buf.append(f)
        if i not in sel: continue
        frs = [g for g in buf if t[i] - g['t'] <= 1.0 + 1e-6]
        for g in frs:
            if g['k'] not in masks and g['k'] in MK: masks[g['k']] = TB.unpack(MK[g['k']])
        if i not in masks: continue
        res = {}
        for W in (0.5, 1.0):
            fw = [g for g in frs if t[i] - g['t'] <= W + 1e-6]
            j0 = next((n for n, g in enumerate(fw) if g['k'] in masks), None)
            r = TB.win45b.new_test(fw[j0:], K, PP, PS, masks[fw[j0]['k']], W + 0.05) if j0 is not None else dict(look='none', tile='none', comb='none', ms=None)
            res[f'G{int(W * 10)}'] = r
        e4 = TB.e4(frs, len(frs) - 1, masks, masks[i], K)
        dep = TB.foot_depth(K, masks[i], frs[-1]['nr'], frs[-1]['h'])
        c, rv = sel[i]
        rows.append([si, i, c, np.nan if dep is None else dep] + [VC[res[w][x]] for w in ('G5', 'G10') for x in ('look', 'tile', 'comb')] +
                    [VC[e4], RV.get(rv, 3), res['G10']['ms'] or np.nan])
        for g in list(masks):
            if g < i - 40: masks.pop(g)
    print(DOM, key, len(rows), flush=True)
X_ = np.array(rows, float); np.savez(OUT, X=X_)
for c, cn in ((1, 'right'), (0, 'wrong')):
    s = X_[:, 2] == c if len(X_) else np.zeros(0, bool)
    if s.sum():
        pm = lambda col: 100 * (X_[s, col] == 1).mean()
        print(f'{DOM} standing {cn} n={int(s.sum())} move%: new G5 comb {pm(6):.1f} G10 comb {pm(9):.1f} (look {pm(7):.1f} tile {pm(8):.1f}) E4 {pm(10):.1f} R4 {pm(11):.1f}')
