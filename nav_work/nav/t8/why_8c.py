"""t8/why_8c.py: §41 slide onsets - where the box is in the image just before (a-3) and at onset; clipped by the border."""
import sys, json, numpy as np
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t8')
from why_8 import ONL, OFF
R = {r['tag']: r for r in json.load(open('/Users/samsung-pc/MicroduckLab/nav_work/nav/t8/why_8.json'))}
for nm, L in (('online', ONL), ('offline plain', OFF[:2])):
    c = dict(n=0, side_m3=0, side0=0, clip0=0, clip_m3=0, still0=0); w = dict(c)
    for tag, runs, mode, fz in L:
        T = np.load(f'{runs}/{tag}.truth.npz'); cu = (T['x0'] + T['x1']) / 2
        for s in R[tag]['segs']:
            if s['ty'] != 'slide' or s['nvw'] == 0: continue
            a = s['i']; k = s['nvw']
            for d, x in ((c, 1), (w, k)):
                d['n'] += x; d['side_m3'] += x * (abs(cu[a - 3] - 180) > 120); d['side0'] += x * (abs(cu[a] - 180) > 120)
                d['clip0'] += x * ((T['x0'][a] < 2) | (T['x1'][a] > 358)); d['clip_m3'] += x * ((T['x0'][a - 3] < 2) | (T['x1'][a - 3] > 358))
                d['still0'] += x * (T['speed'][a] <= 0.1)
    print(nm, 'count:', {k: f'{100 * v / c["n"]:.0f}%' for k, v in c.items() if k != 'n'}, c['n'], '| vw-weighted:', {k: f'{100 * v / w["n"]:.0f}%' for k, v in w.items() if k != 'n'})
