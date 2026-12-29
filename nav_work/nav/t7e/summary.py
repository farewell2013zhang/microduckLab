"""t7e/summary.py: AUC / recall at 1 % background FP for epi z vs Bb p(moving), split by camera class and mover pixel type.
Background pixels are a 10 % sample (same for both methods). Prints a markdown table; writes res/summary.json."""
import json, glob, os, numpy as np
RES = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7e/res'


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


rows, out = [], {}
for f in sorted(glob.glob(f'{RES}/*.npz')):
    key = os.path.basename(f)[:-4]; d = np.load(f); js = json.load(open(f[:-4] + '.json'))
    z, c, p, lab, cls = d['z'].astype(np.float32), d['c'], d['p'], d['lab'], d['cls']
    for cname, cm in (('all', np.ones(len(cls), bool)), ('walk', cls == 0), ('turn', cls == 1), ('quiet', cls == 2)):
        neg = (lab == 0) & cm
        for pname, pm in (('mover', lab > 0), ('boundary', lab == 1), ('int_tex', lab == 2), ('int_plain', lab == 3)):
            pos = pm & cm
            r = dict(n_pos=int(pos.sum()), epi_auc=auc(z[pos], z[neg]), bb_auc=auc(p[pos], p[neg]),
                     epi_r1=rec1(z[pos], z[neg]), bb_r1=rec1(p[pos], p[neg]),
                     conf_cov=float((c[pos] > 2).mean()) if pos.any() else np.nan)
            lt = (lab == -2) & cm
            if lt.sum() > 100:
                r['light_above_epi'] = float((z[lt] > np.quantile(z[neg], 0.99)).mean()); r['light_above_bb'] = float((p[lt] > np.quantile(p[neg], 0.99)).mean())
            out[f'{key}/{cname}/{pname}'] = r
            if pname in ('mover', 'boundary') or cname == 'all':
                rows.append(f"| {key} | {cname} | {pname} | {r['n_pos']} | {r['epi_auc']:.3f} | {r['bb_auc']:.3f} | {r['epi_r1']:.3f} | {r['bb_r1']:.3f} | {r['conf_cov']:.2f} | {r.get('light_above_epi', float('nan')):.2f} / {r.get('light_above_bb', float('nan')):.2f} |")
    nf = np.bincount([m['cls'] for m in js['meta']], minlength=3)
    print(key, 'frames walk/turn/quiet', nf.tolist(), f"epi {js['epi_ms_p50']:.2f} ms p50, {js['epi_ms_p95']:.2f} p95")
print('| set_mode | camera | px | n | epi AUC | Bb AUC | epi R@1% | Bb R@1% | conf>2 | mover-light px above thr epi/Bb |')
print('|---|---|---|---|---|---|---|---|---|---|')
print('\n'.join(rows))
json.dump(out, open(f'{RES}/summary.json', 'w'), indent=1)
