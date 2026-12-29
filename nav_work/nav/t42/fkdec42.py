"""t42/fkdec42.py (main session 2026-12-18): fair-keep (fk) decomposition on frames without truth-box errors (huge boxes excluded),
t34s vs t42f, 24 pairs pooled. Shares of ALL frames and of valid fk frames; reason for each not-kept fk frame."""
import numpy as np, json, sys
sys.path.insert(0, 't36'); import fair36 as F
from collections import Counter
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
SEEDS = [214,216,217,218,219,220,222,224,226,227,228,229,230,232,233,234,236,237,238,239,240,241,242,246]
for arm in ('t34s', 't42f'):
    C = Counter()
    for s in SEEDS:
        tag = f'{arm}_l_s{s}'
        Q = np.load(f'{N}/t34/truth/frames_{tag}_live_v19.npz'); Z = np.load(f'{N}/t34/truth/{tag}.truth19.npz')
        n = len(Q['vis']); vis, on, trk = Q['vis'][:n].astype(bool), Q['on'][:n].astype(bool), Q['trk'][:n].astype(bool)
        k3, fk, _, mov = F.masks(vis, Z['speed'][:n])
        huge = ((Z['x1'] - Z['x0'])[:n] > 360) | ((Z['y1'] - Z['y0'])[:n] > 640)
        rows = [json.loads(l) for l in open(f'{N}/t34/runs/{tag}.live.jsonl')]; rows = [r for r in rows if r.get('sim_t') is not None]
        rt = np.array([r['sim_t'] for r in rows]); k = np.clip(np.searchsorted(rt, Z['sim_t'][:n]), 0, len(rt) - 1)
        evt = np.array([r['sim_t'] for r in rows if r['st'] in ('fixate', 'fxrej')])
        C['all'] += n; C['fk huge'] += int((fk & huge).sum())
        for i in np.flatnonzero(fk & ~huge):
            C['fk'] += 1; r = rows[k[i]]
            if on[i]: C['kept'] += 1; continue
            if trk[i] and r['st'] == 'track': C['lost: lock on something else'] += 1; continue
            if r['st'] == 'fixate':
                ok = r.get('u') is not None and Z['x0'][i] - 15 <= r['u'] <= Z['x1'][i] + 15 and Z['y0'][i] - 15 <= r['v'] <= Z['y1'][i] + 15
                C['lost: looking, candidate IS the target (hidden)' if ok else 'lost: looking at something else'] += 1; continue
            t = Z['sim_t'][i]; dt = t - evt[evt <= t].max() if (evt <= t).any() else 99
            C['lost: no lock, < 3 s after a look' if dt < 3 else 'lost: no lock, other'] += 1
    fkv = C['fk']
    print(f"{arm}: all frames {C['all']}, valid fk frames {fkv} ({100 * fkv / C['all']:.1f} % of all; huge-box fk {C['fk huge']}), kept {100 * C['kept'] / fkv:.1f} % of fk = {100 * C['kept'] / C['all']:.2f} % of all")
    for kk, x in sorted(C.items(), key=lambda a: -a[1]):
        if kk.startswith('lost'): print(f'   {kk:48s} {100 * x / fkv:5.1f} % of fk  {100 * x / C["all"]:5.2f} % of all')
