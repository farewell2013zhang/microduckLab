"""loop-match point count and acceptance vs head yaw / follow / search share in the interval that built the node"""
import json, glob, numpy as np, sys
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t5/check')
from edges import w
for grp, pat in [('t4d', '/Users/samsung-pc/MicroduckLab/nav_work/nav/t4/runs/t4d_[lu]_s*.jsonl'), ('t5d', '/Users/samsung-pc/MicroduckLab/nav_work/nav/t5/runs/t5d_[lu]_s*.jsonl')]:
    rows = []
    for fn in [x for x in sorted(glob.glob(pat)) if x.count('.') == 1]:
        S = json.load(open(fn + '.slam.json')); N = S['nodes']
        F = [json.loads(l) for l in open(fn) if l.startswith('{"d_odom')]
        T = np.array([r['t'] for r in F]); D = np.array([r['d_odom'] for r in F])
        J = np.array([abs(((r['follow'] or {}).get('head') or {}).get('j', 0)) for r in F])
        FO = np.array([(r['follow'] or {}).get('kind') == 'follow' for r in F])
        SR = np.array([bool((r['follow'] or {}).get('srch')) for r in F])
        nt = [T[np.argmin(np.hypot(*(D[:, :2] - n['odom'][:2]).T) + np.abs(w(D[:, 2] - n['odom'][2])))] for n in N]
        for m in S['matches']:
            k = m['node']; a = nt[k - 1] if k > 0 else 0; b = nt[k]
            sel = (T > a) & (T <= b)
            if sel.sum() < 5: continue
            rows.append((m['pts'], m['accepted'], J[sel].mean(), FO[sel].mean(), SR[sel].mean(), m['best'] - m['second']))
    R = np.array(rows, float)
    print(grp, 'matches', len(R), 'corr(pts, |j|) %.2f, corr(pts, follow) %.2f' % (np.corrcoef(R[:, 0], R[:, 2])[0, 1], np.corrcoef(R[:, 0], R[:, 3])[0, 1]))
    for nm, sel in [('|j| mean > 0.4', R[:, 2] > 0.4), ('|j| mean <= 0.4', R[:, 2] <= 0.4), ('search > 20%', R[:, 4] > 0.2), ('search <= 20%', R[:, 4] <= 0.2)]:
        if sel.sum(): print(f'   {nm}: n {sel.sum()}, pts median {np.median(R[sel,0]):.0f}, accepted {R[sel,1].mean():.0%}, margin best-second median {np.median(R[sel,5]):.3f}')
