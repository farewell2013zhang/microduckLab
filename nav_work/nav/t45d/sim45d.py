"""t45d/sim45d.py DOM OUT P_SET (from t45c/sim45c.py): vision-sim held-out check of the T45d saccade-and-hold test (holds emulated from the sensor rotation) on the SAME standing lock frames as t45b/sim45b.py
(rows of t45b/out/sim45b_DOM.npz: si, i, cls, foot depth; E4 / R4 / T45b verdicts taken from there). Per frame i: new test on the window
ending at i (start = i - W, candidate = lock mask there, followed), W 0.5 / 1.0 s, sensor pose chain (step S).
Out OUT.npz X rows: si, i, cls, dep, G5 look/tile/comb, G10 look/tile/comb, E4, R4, ms, T45b G5 comb, T45b G10 comb
(codes 0 none, 1 ok=move, 2 rej=still, 3 unk). Prints one summary line per class."""
import sys, os, numpy as np, cv2
from collections import deque
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
for p in ('t45d', 't45c', 't45b', 't31', 't34'): sys.path.insert(0, f'{N}/{p}')
os.environ.setdefault('T31_TEX', f'{N}/t34/tex')
import sim31, sim34  # noqa
import grow45d as C, win45d as win45c, test45b as TB, births45b as BB
DOM, OUT = sys.argv[1], sys.argv[2]; PS = C.pset(sys.argv[3] if len(sys.argv) > 3 else ''); PP = dict(C.P_DEF); PP.update(PS)
VC = {'none': 0, 'timeout': 0, 'ok': 1, 'rej': 2, 'unk': 3}
XB = np.load(f'{N}/t45b/out/sim45b_{DOM}.npz')['X']
rows = []
for si, q in enumerate(sim31.seqs(DOM)):
    Xs = XB[XB[:, 0] == si] if len(XB) else XB
    if not len(Xs): continue
    sel = {int(r[1]): r for r in Xs}
    key = q.replace('/', '__'); R, Cc, t, fps = BB.sim_pose(q)
    z = np.load(f'{N}/t43b/out/{key}_S.emask_lg.npz'); MK = dict(zip(z['i'].tolist(), z['m'])); masks = {}
    K = np.asarray(sim31.K(q), float); buf = deque(maxlen=int(1.6 * fps) + 3); last = max(sel)
    for fr in sim31.frames(q, 'S'):
        i = fr['i']
        if i > last: break
        if fr['gap'] and i > 0: buf.clear()
        f = dict(k=i, t=float(fr['sim_t']), rgb=cv2.cvtColor(fr['bgr'], cv2.COLOR_BGR2RGB), R=R[i], C=Cc[i], nr=np.asarray(fr['normal'], float),
                 h=float(fr['height']), gap=bool(fr['gap']))
        f['fl'] = (f['nr'], f['h']); buf.append(f)
        if i not in sel: continue
        frs = [g for g in buf if t[i] - g['t'] <= 1.5 + 1e-6]
        for g in frs:
            if g['k'] not in masks and g['k'] in MK: masks[g['k']] = TB.unpack(MK[g['k']])
        if i not in masks: continue
        res = {}
        for W in (0.5, 1.0):
            fw = [g for g in frs if t[i] - g['t'] <= (PP['HH5'] if W < 0.75 else PP['HH10']) + 1e-6]
            j0 = next((n for n, g in enumerate(fw) if g['k'] in masks), None)
            res[f'G{int(W * 10)}'] = win45c.new_test(fw[j0:], K, PP, PS, masks[fw[j0]['k']], W) if j0 is not None else dict(look='none', tile='none', comb='none', ms=None)
        b = sel[i]
        rows.append([si, i, b[2], b[3]] + [VC[res[w][x]] for w in ('G5', 'G10') for x in ('look', 'tile', 'comb')] + [b[10], b[11], res['G10']['ms'] or np.nan, b[6], b[9]])
        for g in list(masks):
            if g < i - 40: masks.pop(g)
    print(DOM, key, len(rows), flush=True)
X_ = np.array(rows, float); np.savez(OUT, X=X_)
for c, cn in ((1, 'right'), (0, 'wrong')):
    s = X_[:, 2] == c if len(X_) else np.zeros(0, bool)
    if s.sum():
        pm = lambda col: 100 * (X_[s, col] == 1).mean(); ps_ = lambda col: 100 * (X_[s, col] == 2).mean()
        print(f'{DOM} standing {cn} n={int(s.sum())} move%: new G5 comb {pm(6):.1f} G10 comb {pm(9):.1f} (look {pm(7):.1f} tile {pm(8):.1f}) E4 {pm(10):.1f} R4 {pm(11):.1f} T45b {pm(13):.1f}; still% new G5 {ps_(6):.1f} E4 {ps_(10):.1f}')
