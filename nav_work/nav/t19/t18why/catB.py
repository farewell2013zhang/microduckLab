# categorise wrong lock segments (from seg_TAG.json)
import sys, json, numpy as np, collections
for tag in sys.argv[1:]:
    S = json.load(open(f'/Users/samsung-pc/MicroduckLab/nav_work/nav/t19/t18why/seg_{tag}.json'))
    tot = sum(s['aw'] for s in S.values())
    C = collections.defaultdict(lambda: [0, 0])
    lens = []; sr = []
    for lid, s in S.items():
        if s['aw'] == 0: continue
        acq = (s['path'] or '?').split('@')[0] + '+' + (s['tr0'][3] if s['tr0'] and len(s['tr0']) > 3 else 'plain')
        dur = s['t1'] - s['t0']; b = '<2s' if dur < 2 else '2-5s' if dur < 5 else '5-10s' if dur < 10 else '>=10s'
        wr = s['aw'] / max(s['trk'], 1)
        trl = s.get('trl') or []
        strong = (trl[1] / trl[0]) if len(trl) >= 2 and not isinstance(trl[0], str) and trl[0] > 0 else None
        if dur >= 5: lens.append(dur); sr.append(strong)
        C[('acq', acq)][0] += s['aw']; C[('acq', acq)][1] += 1
        C[('dur', b)][0] += s['aw']; C[('dur', b)][1] += 1
        C[('hold-end', s['hold'] > 0)][0] += s['aw']; C[('hold-end', s['hold'] > 0)][1] += 1
        C[('dec', s['dec'] > 0)][0] += s['aw']; C[('dec', s['dec'] > 0)][1] += 1
        C[('vis0', s['vis'] == 0)][0] += s['aw']; C[('vis0', s['vis'] == 0)][1] += 1
    print(f"== {tag}: AW {tot}")
    for k in sorted(C): print(f"  {k[0]:9s} {str(k[1]):14s} AW {C[k][0]:5d} ({100*C[k][0]/tot:3.0f}%) segs {C[k][1]}")
    sr2 = [x for x in sr if x is not None]
    print(f"  segs >=5 s: n {len(lens)} total {sum(lens):.0f} s; strong share at end (ns/n_net) median {np.median(sr2) if sr2 else float('nan'):.2f}")
