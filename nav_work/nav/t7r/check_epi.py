"""t7r/check_epi.py SET N STRIDE: design 055 T7r - the Rust epi cue (vcore::epi via t7r/vpy_t7r) against vision-sim/epi_cue.py
on the same inputs (t7f/epi_eval2 frame generators: held | t7r_l_s8 | t7t_l_s9 ...). Per frame the T7f score
s = max(z1, min(zk, zm)) and the 1-frame confidence c1 from both; max / mean abs diff, share of pixels whose evidence
decision (s >= 6 & c1 >= 2, the T7q/FU threshold) flips, pixel AUC (mover px vs background px) of s for each.
Out: t7r/res/check_SET.json."""
import sys, os, json, time
import numpy as np
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7r/vpy_t7r')
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7f')
import vpy
assert 't7r' in vpy.__file__
import epi_eval2 as EV
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/vision-sim')
import epi_cue as EC

set_name, N, STRIDE = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
vpy.set_threads(1)
it = {'held': EV.gen_held}.get(set_name, None)
it = it('sensor') if it else EV.gen_twin(set_name, 'sensor')
f64 = lambda a: np.ascontiguousarray(a, np.float64)


def auc(pos, neg):
    x = np.r_[pos, neg]; r = np.argsort(np.argsort(x, kind='mergesort'), kind='mergesort').astype(np.float64) + 1
    # average ranks for ties
    xs = np.sort(x); _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    first = np.r_[0, np.cumsum(cnt)[:-1]] + 1; avg = first + (cnt - 1) / 2.0; r = avg[inv]
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


rows = []; P = {'py': [], 'rs': []}; NEG = {'py': [], 'rs': []}; tp, tr = [], []
for j, (name, now, prev, R, t, n, d, K, frac, ign, light, lp) in enumerate(it):
    if j % STRIDE: continue
    lab = EV.labels_from_frac(frac, ign)
    if light is not None: lab[light & (lab == 0)] = -2
    if (lab > 0).sum() < 20: continue
    past_, Rk, tk, nk, hk, kk, mid_ = lp
    past = (past_, Rk, tk, nk, hk) if kk >= 2 else None
    mid = (mid_[0], mid_[1], mid_[2], mid_[3], mid_[4]) if (kk >= 2 and mid_[5] >= 2) else None
    t0 = time.perf_counter()
    z1, c1 = EC.epi_evidence(now, prev, R, t, K, n, d); s = z1
    if past is not None:
        zk, _ = EC.epi_evidence(now, past[0], past[1], past[2], K, past[3], past[4], levels=3)
        zm = EC.epi_evidence(now, mid[0], mid[1], mid[2], K, mid[3], mid[4], levels=3)[0] if mid is not None else z1
        s = np.maximum(z1, np.minimum(zk, zm))
    tp.append(time.perf_counter() - t0)
    cv = lambda q: None if q is None else (np.ascontiguousarray(q[0]), f64(q[1]), f64(q[2]), f64(q[3]), float(q[4]))
    t0 = time.perf_counter()
    s2, c2 = vpy.epi_score(np.ascontiguousarray(now), np.ascontiguousarray(prev), f64(R), f64(t), f64(n), float(d), f64(K), cv(past), cv(mid))
    tr.append(time.perf_counter() - t0)
    ds, dc = np.abs(s - s2), np.abs(c1 - c2)
    e1 = (s >= 6) & (c1 >= 2); e2 = (s2 >= 6) & (c2 >= 2)
    rows.append(dict(name=name, k=int(kk), s_max=float(ds.max()), s_mean=float(ds.mean()), c_max=float(dc.max()), c_mean=float(dc.mean()),
                     s_rel_p99=float(np.percentile(ds / np.maximum(s, 1), 99)), flip=float((e1 != e2).mean()), ev=float(e1.mean()),
                     big=float((ds > 0.5).mean()), s_max_c05=float(ds[c1 >= 0.5].max()) if (c1 >= 0.5).any() else 0.0))
    for key, arr in (('py', s), ('rs', s2)):
        P[key].append(arr[lab > 0]); NEG[key].append(arr[lab == 0])
    if len(rows) >= N: break
res = dict(set=set_name, frames=len(rows),
           s_absdiff_max=max(r['s_max'] for r in rows), s_absdiff_mean=float(np.mean([r['s_mean'] for r in rows])),
           c_absdiff_max=max(r['c_max'] for r in rows), c_absdiff_mean=float(np.mean([r['c_mean'] for r in rows])),
           s_gt05_pct=100 * float(np.mean([r['big'] for r in rows])), s_absdiff_max_where_c1ge05=max(r['s_max_c05'] for r in rows),
           s_reldiff_p99_med=float(np.median([r['s_rel_p99'] for r in rows])),
           evidence_flip_pct=100 * float(np.mean([r['flip'] for r in rows])), evidence_pct=100 * float(np.mean([r['ev'] for r in rows])),
           auc_py=auc(np.concatenate(P['py']), np.concatenate(NEG['py'])), auc_rs=auc(np.concatenate(P['rs']), np.concatenate(NEG['rs'])),
           py_ms_p50=1000 * float(np.median(tp)), rs_ms_p50=1000 * float(np.median(tr)), worst=sorted(rows, key=lambda r: -r['s_max'])[:5])
os.makedirs('/Users/samsung-pc/MicroduckLab/nav_work/nav/t7r/res', exist_ok=True)
json.dump(res, open(f'/Users/samsung-pc/MicroduckLab/nav_work/nav/t7r/res/check_{set_name}.json', 'w'), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != 'worst'}))
for w in res['worst']: print(' worst', w)
