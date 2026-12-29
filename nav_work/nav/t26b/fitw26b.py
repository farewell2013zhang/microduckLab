"""t26b/fitw26b.py SUF: from out/TAG.sf_rp_SUF.npz 'b' (MSF_LOGB) fit the V2 weight table -> res/wt26b.json and the V3 texture
threshold -> prints 'TEX value'. Rules fixed in HANDOFF before results. Exact-truth pairs only (t19/res/fkr_TAG_c0.npz)."""
import sys, glob, os, json, numpy as np
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; s = sys.argv[1]; R = []
for f in sorted(glob.glob(f'{N}/t26b/out/*.sf_rp_{s}.npz')):
    tag = os.path.basename(f).split('.')[0]; b = np.load(f)['b']; e = np.load(f'{N}/t19/res/fkr_{tag}_c0.npz')['exact']; i = b[:, 0].astype(int)
    R.append(b[e[i] & e[i - 1]])
B = np.concatenate(R); turn, r0, tex = B[:, 1], B[:, 2], B[:, 3]; c, e = B[:, 4:7], B[:, 7:10]; acc = B[:, 10] == 2
print('pairs exact', len(B), 'accepted', acc.sum())
tb = [1.0, 2.0, 4.0]; rb = list(np.percentile(r0[acc], [33.3, 66.7])); ti = np.searchsorted(tb, turn, 'right'); ri = np.searchsorted(rb, r0, 'right')
gain = lambda m: float(np.clip((c[m] * e[m]).sum() / max((c[m] * c[m]).sum(), 1e-12), 0, 1))
W = np.zeros((4, 3))
for a in range(4):
    wa = gain(acc & (ti == a))
    for k in range(3):
        m = acc & (ti == a) & (ri == k); W[a, k] = gain(m) if m.sum() >= 200 else wa
        print(f'WT turn bin {a} r0 bin {k} n {m.sum():6d} w {W[a,k]:.2f} (turn-bin {wa:.2f})')
json.dump({'tb': tb, 'rb': rb, 'w': W.tolist()}, open(f'{N}/t26b/res/wt26b.json', 'w'))
print('rb', np.round(rb, 3))
# V3 texture threshold
ef = np.linalg.norm(c - e, axis=1); ei = np.linalg.norm(e, axis=1); m = acc & (tex >= 0)
q = np.percentile(tex[m], np.arange(0, 101, 10)); T = None
for d in range(10):
    k = m & (tex >= q[d]) & (tex <= q[d + 1]); rf, rim = np.median(ef[k]), np.median(ei[k])
    print(f'TEXBIN {d} tex {q[d]:.3f}-{q[d+1]:.3f} n {k.sum()} fix {rf:.3f} imu {rim:.3f}')
    if T is None and rf <= rim: T = q[d]
T = float(np.clip(q[10] if T is None else T, np.percentile(tex[m], 5), np.percentile(tex[m], 30)))
print('TEX %.4f' % T)
