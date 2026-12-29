"""odometry edges: error of z (SLAM edge) and of raw odometry vs truth, per metre; vs head speed / scan / follow share
in the edge interval. Groups t4d vs t5d (12 runs each)."""
import json, glob, numpy as np, sys
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t5/check')
from edges import rel, w
def frames(fn):
    F = []
    for l in open(fn):
        if not l.startswith('{"d_odom'): continue
        r = json.loads(l); f = r.get('follow') or {}; h = f.get('head') or {}
        F.append((r['t'], r['d_odom'], h.get('j', 0.0), f.get('kind'), f.get('filt', 0), r['vyaw'], r['vx']))
    return F
out = {}
for grp, pat in [('t4d', '/Users/samsung-pc/MicroduckLab/nav_work/nav/t4/runs/t4d_[lu]_s*.jsonl'), ('t5d', '/Users/samsung-pc/MicroduckLab/nav_work/nav/t5/runs/t5d_[lu]_s*.jsonl')]:
    rows = []
    for fn in [x for x in sorted(glob.glob(pat)) if x.count('.')==1]:
        S = json.load(open(fn + '.slam.json')); N = S['nodes']; F = frames(fn)
        T = np.array([x[0] for x in F]); D = np.array([x[1] for x in F]); J = np.array([x[2] for x in F])
        K = [x[3] for x in F]
        nt = [T[np.argmin(np.hypot(*(D[:, :2] - n['odom'][:2]).T) + np.abs(w(D[:, 2] - n['odom'][2])))] for n in N]
        for e in S['edges']:
            if e['loop']: continue
            a, b = N[e['a']], N[e['b']]
            tr = rel(a['truth'], b['truth']); z = np.array(e['z']); od = rel(a['odom'], b['odom'])
            L = np.hypot(*tr[:2])
            m = (T >= nt[e['a']]) & (T <= nt[e['b']])
            if m.sum() < 5: continue
            jj = J[m]; tt = T[m]
            hs = np.abs(np.diff(jj)) / np.maximum(np.diff(tt), 1e-3)
            scan = np.mean([(k in ('frontier', 'wait')) and abs(j) > 0.3 for k, j in zip(np.array(K, dtype=object)[m], jj)])
            fol = np.mean([k == 'follow' for k in np.array(K, dtype=object)[m]])
            rows.append(dict(run=fn.split('/')[-1], L=L, ez=np.hypot(*(tr[:2] - z[:2])), eo=np.hypot(*(tr[:2] - od[:2])), thz=np.degrees(abs(w(tr[2] - z[2]))),
                             tho=np.degrees(abs(w(tr[2] - od[2]))), hs=np.mean(hs), hs90=np.percentile(hs, 90), scan=scan, fol=fol, absj=np.mean(np.abs(jj))))
    out[grp] = rows
    ez = np.array([r['ez'] for r in rows]); eo = np.array([r['eo'] for r in rows]); L = np.array([r['L'] for r in rows])
    thz = np.array([r['thz'] for r in rows]); tho = np.array([r['tho'] for r in rows])
    print(f"{grp}: odo edges {len(rows)}; z err mean {ez.mean()*100:.1f} cm ({(ez.sum()/L.sum())*100:.1f} cm/m), raw odo err mean {eo.mean()*100:.1f} cm; z heading err mean {thz.mean():.2f} deg, raw {tho.mean():.2f} deg")
    for nm, key, th in [('scan>10%', 'scan', 0.1), ('follow>50%', 'fol', 0.5), ('|j| mean>0.4', 'absj', 0.4), ('head speed mean>0.3', 'hs', 0.3)]:
        sel = np.array([r[key] > th for r in rows])
        for lab, s_ in [('yes', sel), ('no', ~sel)]:
            if s_.sum(): print(f"   {nm} {lab}: n {s_.sum()}, z err {ez[s_].mean()*100:.1f} cm, {ez[s_].sum()/L[s_].sum()*100:.1f} cm/m; heading z {thz[s_].mean():.2f} deg; raw odo heading {tho[s_].mean():.2f}")
json.dump(out, open('/Users/samsung-pc/MicroduckLab/nav_work/nav/t5/check/edgecorr.json', 'w'))
