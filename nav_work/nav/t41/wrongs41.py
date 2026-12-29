"""t41/wrongs41.py VAR OUTD TAG...: wrong label segments (by track) on slow frames <30, largest first; draws a debug frame of each."""
import sys, collections, numpy as np, cv2
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t41'); import draw41 as D
var, outd = sys.argv[1], sys.argv[2]; rows = []
for tag in sys.argv[3:]:
    T = np.load(f'res/ev_{var}_{tag}.npz'); L = np.load(f'{outd}/{tag}.lab.npz'); st = T['state']
    w = np.isin(st, (1, 2)) & (T['rate'] < 30) & ~T['unk'] & ~T['rp']
    for t, k in collections.Counter(L['tid'][w]).most_common(5):
        f = np.nonzero(w & (L['tid'] == t))[0]; rows.append((k, tag, t, f[len(f) // 2], np.bincount(st[f], minlength=3)[1:3].tolist(), T['vis'][f].mean()))
rows.sort(key=lambda r: -r[0])
for r in rows[:12]:
    print(r); D.frame(outd, r[1], r[3], f'draw/{var}_w_{r[1]}_f{r[3]}.jpg')
ims = [cv2.resize(cv2.imread(f'draw/{var}_w_{r[1]}_f{r[3]}.jpg'), None, fx=0.5, fy=0.5) for r in rows[:6]]
cv2.imwrite(f'draw/sheet_{var}.jpg', np.vstack([np.hstack(ims[:3]), np.hstack(ims[3:6])]))
