"""t7f/summary2.py: AUC / R@1% (background FP 1 %) of the epi variants vs Bb, per camera class; mover px and boundary px.
Variants: t7e = 1 frame, ratio gain (t7e's cue); g1 = 1 frame robust gain; long = long baseline robust gain;
max = max(g1, long); cw = confidence-weighted mean of g1 and long. Writes res/summary2.json."""
import json, glob, os, sys, numpy as np


def auc(pos, neg):
    if len(pos) < 20 or len(neg) < 100: return np.nan
    x = np.concatenate([pos, neg]).astype(np.float64)
    u, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    csum = np.cumsum(cnt); rank = (csum - (cnt - 1) / 2.0)[inv]
    return float((rank[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def rec1(pos, neg):
    if len(pos) < 20 or len(neg) < 100: return np.nan
    th = np.quantile(neg.astype(np.float64), 0.99)
    return float((pos.astype(np.float64) > th).mean())



RES = os.environ.get('EPI_OUT', '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7f/res')
out = {}

for f in sorted(glob.glob(f'{RES}/*_sensor.npz')):
    key = os.path.basename(f)[:-11]; d = np.load(f)
    z0, z1, c1, zk, ck = (d[k].astype(np.float32) for k in ('z0', 'z', 'c', 'zk', 'ck'))
    p, lab, cls = d['p'], d['lab'], d['cls']
    V = dict(t7e=z0, g1=z1, long=zk, max=np.maximum(z1, zk), cw=(c1 * z1 + ck * zk) / np.maximum(c1 + ck, 1e-3))
    if 'zm' in d.files:
        zm = d['zm'].astype(np.float32); l3 = np.minimum(zk, zm)
        V.update(long3=l3, max3=np.maximum(z1, l3))
    V['Bb'] = p
    if key.startswith('held') or 'hdr' not in globals():
        hdr = 1; print('| set | camera | px | n | ' + ' | '.join(V) + ' |  (AUC/R@1%)')
    for cname, cm in (('all', np.ones(len(cls), bool)), ('walk', cls == 0), ('turn', cls == 1), ('quiet', cls == 2)):
        neg = (lab == 0) & cm
        for pname, pm in (('mover', lab > 0), ('boundary', lab == 1)):
            pos = pm & cm
            r = {v: (auc(x[pos], x[neg]), rec1(x[pos], x[neg])) for v, x in V.items()}
            out[f'{key}/{cname}/{pname}'] = dict(n=int(pos.sum()), **r)
            print(f"| {key} | {cname} | {pname} | {int(pos.sum())} | " + ' | '.join(f'{a:.3f}/{b:.2f}' for a, b in r.values()) + ' |')
    js = json.load(open(f[:-4] + '.json'))
    ks = np.array([m['k'] for m in js['meta']]); tk = np.array([m['tk'] for m in js['meta']])
    print(key, f"epi 1f+long {js['epi_ms_p50']:.2f} ms p50 (long {js['long_ms_p50']:.2f}); k hist", np.bincount(ks, minlength=7).tolist(), 'tk>=3cm', round(float((tk >= 0.03).mean()), 2))
json.dump(out, open(f'{RES}/summary2.json', 'w'), indent=1)
