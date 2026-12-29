"""t7p/still_anal_p.py TAG...: per T7o live lock episode (id), world bearing (b_r + yaw_r) spread (max |dev from median|, deg)
over the first 2 s and the min over sliding 3 s windows; hint-distance spread; correct (>50% of its frames on the mover) or wrong."""
import sys, json, numpy as np
RUNS = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7o/runs'; O = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7o'
wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi
res = {'c': [], 'w': []}
for tag in sys.argv[1:]:
    Z = np.load(f'{O}/frames_{tag}_live.npz'); on = Z['on']
    L = [json.loads(l) for l in open(f'{RUNS}/{tag}.trk_live.jsonl')]
    eps = {}
    for i, x in enumerate(L):
        if x['st'] == 'track' and x.get('b_r') is not None and not x.get('skip'):
            eps.setdefault(x['id'], []).append((x['sim_t'], wrap(x['b_r'] + x['yaw_r']), on[i], x.get('half', 0)))
    for k, e in eps.items():
        t = np.array([a[0] for a in e]); b = np.unwrap(np.array([a[1] for a in e])); o = np.mean([a[2] for a in e])
        dur = t[-1] - t[0]
        f2 = t - t[0] <= 2.0
        s2 = np.degrees(np.abs(b[f2] - np.median(b[f2])).max())
        s3 = []
        for j in range(len(t)):
            m = (t >= t[j]) & (t <= t[j] + 3.0)
            if t[m][-1] - t[j] >= 2.7: s3.append(np.degrees(np.abs(b[m] - np.median(b[m])).max()))
        res['c' if o > 0.5 else 'w'].append((tag, k, round(dur, 1), round(s2, 1), round(min(s3), 1) if s3 else None))
for key in 'cw':
    R = res[key]; print(key, len(R))
    d = np.array([r[2] for r in R]); s2 = np.array([r[3] for r in R]); s3 = np.array([r[4] if r[4] is not None else np.nan for r in R])
    for th in (1, 2, 3, 4, 6):
        print(f'  thr {th}: first2s spread<=thr {np.sum((s2 <= th) & (d >= 2))}/{np.sum(d >= 2)} (eps >=2s); min 3s-window<=thr {np.sum(s3 <= th)}/{np.sum(~np.isnan(s3))}; secs in those {d[s3 <= th].sum():.0f}')
    print('  long eps', sorted([r for r in R if r[2] >= 5], key=lambda r: -r[2])[:12])
