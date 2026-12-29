"""t42b/k3dec42.py ARM [ARM..]: kept3 decomposition on valid k3 frames (k3 from t36/fair36.masks, huge truth box w>360 or h>640 excluded)
over the 24 T42 seeds (coordinator 2026-12-18, based on its scratchpad k3dec.py, copy t42b/k3dec_coord.py).
Classes: on | wrong lock | no lock while fixating (candidate on target +-15 px / elsewhere) | no lock < 3 s after the end of a fixation decision
(split by its result: rej, ok, unk, died/timeout (timeout, replaced, other), banned (spot/column ban), bpass) | other no lock.
Fixation decisions from t34/runs/TAG.fx42.json recs (t1 = decision time; 'wasban' log-only recs ignored)."""
import sys, json, numpy as np
from collections import Counter
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
sys.path.insert(0, f'{N}/t36'); import fair36 as F
SEEDS = [214, 216, 217, 218, 219, 220, 222, 224, 226, 227, 228, 229, 230, 232, 233, 234, 236, 237, 238, 239, 240, 241, 242, 246]
RES = {'rej': 'rej', 'ok': 'ok', 'unk': 'unk', 'banned': 'banned', 'bpass': 'bpass'}
for arm in sys.argv[1:]:
    C = Counter(); nv = 0; ns = 0
    for s in SEEDS:
        tag = f'{arm}_l_s{s}'
        try:
            Q = np.load(f'{N}/t34/truth/frames_{tag}_live_v19.npz'); Z = np.load(f'{N}/t34/truth/{tag}.truth19.npz')
        except Exception:
            continue
        ns += 1
        n = len(Q['vis']); vis, on, trk = Q['vis'][:n].astype(bool), Q['on'][:n].astype(bool), Q['trk'][:n].astype(bool)
        sp = Z['speed'][:n]; k3, _, _, _ = F.masks(vis, sp)
        huge = ((Z['x1'] - Z['x0'])[:n] > 360) | ((Z['y1'] - Z['y0'])[:n] > 640)
        rows = [json.loads(l) for l in open(f'{N}/t34/runs/{tag}.live.jsonl')]; rows = [r for r in rows if r.get('sim_t') is not None]
        rt = np.array([r['sim_t'] for r in rows]); k = np.clip(np.searchsorted(rt, Z['sim_t'][:n]), 0, len(rt) - 1)
        try:
            recs = [c for c in json.load(open(f'{N}/t34/runs/{tag}.fx42.json'))['recs'] if c['res'] != 'wasban']
        except Exception:
            recs = []
        recs.sort(key=lambda c: c['t1']); t1s = np.array([c['t1'] for c in recs])
        for i in np.flatnonzero(k3 & ~huge):
            nv += 1; r = rows[k[i]]; t = Z['sim_t'][i]
            if on[i]: C['on'] += 1; continue
            if trk[i]: C['wrong lock'] += 1; continue
            if r['st'] == 'fixate':
                ok = r.get('u') is not None and Z['x0'][i] - 15 <= r['u'] <= Z['x1'][i] + 15 and Z['y0'][i] - 15 <= r['v'] <= Z['y1'][i] + 15
                C['fixating, cand ON target' if ok else 'fixating, cand elsewhere'] += 1; continue
            j = np.searchsorted(t1s, t, side='right') - 1
            if j >= 0 and t - t1s[j] < 3.0:
                C['no lock <3s after fix: ' + RES.get(recs[j]['res'], 'died/timeout')] += 1
            else:
                C['other no lock'] += 1
    if not nv:
        print(arm, 'no data'); continue
    print(f'{arm}: {ns} seeds, valid k3 frames {nv}')
    order = ['on', 'wrong lock', 'fixating, cand ON target', 'fixating, cand elsewhere']
    ks = order + sorted(kk for kk in C if kk not in order and kk != 'other no lock') + ['other no lock']
    after = sum(x for kk, x in C.items() if kk.startswith('no lock <3s'))
    for kk in ks:
        print(f'   {kk:40s} {100 * C[kk] / nv:5.1f} %')
    print(f'   {"(sum no lock <3s after fix)":40s} {100 * after / nv:5.1f} %')
