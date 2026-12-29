"""t42/fkseg42.py TAG...: fair-keep LOST segments (>=1 s, non-huge box) with reason, for clip picking (T42 arm runs with full frames)."""
import numpy as np, json, sys
sys.path.insert(0, 't36'); import fair36 as F
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
for tag in sys.argv[1:]:
    Q = np.load(f'{N}/t34/truth/frames_{tag}_live_v19.npz'); Z = np.load(f'{N}/t34/truth/{tag}.truth19.npz')
    n = len(Q['vis']); vis, on, trk = Q['vis'][:n].astype(bool), Q['on'][:n].astype(bool), Q['trk'][:n].astype(bool)
    k3, fk, _, mov = F.masks(vis, Z['speed'][:n])
    huge = ((Z['x1'] - Z['x0'])[:n] > 360) | ((Z['y1'] - Z['y0'])[:n] > 640)
    rows = [json.loads(l) for l in open(f'{N}/t34/runs/{tag}.live.jsonl')]; rows = [r for r in rows if r.get('sim_t') is not None]
    rt = np.array([r['sim_t'] for r in rows]); k = np.clip(np.searchsorted(rt, Z['sim_t'][:n]), 0, len(rt) - 1)
    evt = np.array([r['sim_t'] for r in rows if r['st'] in ('fixate', 'fxrej')])
    def why(i):
        r = rows[k[i]]
        if trk[i] and r['st'] == 'track': return 'lock-else'
        if r['st'] == 'fixate': return 'looking'
        t = Z['sim_t'][i]; dt = t - evt[evt <= t].max() if (evt <= t).any() else 99
        return 'nolock<3s-after-look' if dt < 3 else 'nolock-other'
    lost = fk & ~huge & ~on; i = 0
    while i < n:
        if not lost[i]: i += 1; continue
        j = i
        while j + 1 < n and lost[j + 1]: j += 1
        if j - i + 1 >= 15:
            from collections import Counter
            c = Counter(why(x) for x in range(i, j + 1)).most_common(2)
            print(f"{tag} t {Z['sim_t'][i]:.1f}-{Z['sim_t'][j]:.1f} ({(j-i+1)/15:.1f}s) {c}")
        i = j + 1
