"""t62/diag/tab62.py ROWS.json [ROWS.json ...]: miss-category table of miss62 rows (moving frames). Primary category = first matching
property in the fixed priority order below (fixed before looking at per-category counts); multi-label counts are also printed.
Env STAGE=stage62 json (from stage62.py: per (set, tag, f, k) detector stage) adds the stage split per category."""
import sys, json, os, collections
rows = [r for fn in sys.argv[1:] for r in json.load(open(fn))]
ST = json.load(open(os.environ['STAGE'])) if os.environ.get('STAGE') else {}
def stage(r):
    key = f"{r['set']}|{r['tag']}|{r['f']}|{r['k']}"
    if r['hit']: return 'hit'
    if r['raw']: return 'postfilter/combo dropped (' + '+'.join(sorted(set(r['raw']))) + ')'
    return ST.get(key, 'detector (no raw hit)')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from cats62 import CATS, prim
mv = len(rows); mis = [r for r in rows if not r['hit']]
print(f'moving frames {mv}, hit {mv - len(mis)} ({100 * (mv - len(mis)) / max(mv, 1):.1f} %), missed {len(mis)}')
print('per set:', {s: (sum(1 for r in rows if r['set'] == s), sum(1 for r in mis if r['set'] == s)) for s in sorted(set(r['set'] for r in rows))})
print('\n| primary category | missed | share | of moving with this property: missed / all | stage split |\n|---|---|---|---|---|')
for n, fn in CATS:
    m = [r for r in mis if prim(r) == n]; allp = [r for r in rows if fn(r)]; mp = [r for r in allp if not r['hit']]
    sc = collections.Counter(stage(r) for r in m)
    print(f'| {n} | {len(m)} | {100 * len(m) / max(len(mis), 1):.1f} % | {len(mp)} / {len(allp)} | ' + ', '.join(f'{k} {v}' for k, v in sc.most_common()) + ' |')
print('\nstage split of all misses:', collections.Counter(stage(r) for r in mis).most_common())
print('per set x stage:', {s: collections.Counter(stage(r) for r in mis if r['set'] == s).most_common() for s in sorted(set(r['set'] for r in rows))})
import numpy as np
def q(v): v = [x for x in v if x is not None]; return np.round(np.percentile(v, [10, 50, 90]), 2).tolist() if v else None
for k in ('size', 'vimg', 'vraw', 'dE', 'tex', 'crot', 'ctr', 'L', 'dist', 'sp'):
    print(k, 'missed p10/50/90', q([r.get(k) for r in mis]), 'hit', q([r.get(k) for r in rows if r['hit']]))
