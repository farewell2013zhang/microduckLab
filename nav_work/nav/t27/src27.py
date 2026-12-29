"""t27/src27.py SUF: memory-source lock cues for each mem@ relock (res/mem27_SUF.json): the source lock segment (the lock tracked at the
memory's source frame): birth kind, length, net frames, strong frames (row tr [n_net, ns, trusted] at its end), strong share, mean blob epi.
AUC right vs wrong relocks. Only online-observable cues."""
import sys, json, numpy as np
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t27')
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; T27 = f'{N}/t27'; suf = sys.argv[1]
import importlib.util
spec = importlib.util.spec_from_file_location('m27', f'{T27}/mem27.py'); 
def auc(x, y):
    x = np.asarray(x, float); y = np.asarray(y, bool); ok = np.isfinite(x); x, y = x[ok], y[ok]; a, b = x[y], x[~y]
    if not len(a) or not len(b): return float('nan')
    return float(((a[:, None] > b[None]).sum() + 0.5 * (a[:, None] == b[None]).sum()) / (len(a) * len(b)))
E = [e for e in json.load(open(f'{T27}/res/mem27_{suf}.json')) if e['acc']]
R = {}
for e in E:
    t = e['tag']
    if t not in R: R[t] = [json.loads(l) for l in open(f'{T27}/out/{t}.trk_rp_{suf}.jsonl')]
    rows = R[t]; s = e.get('src')
    e['sk'] = None
    if s is None: continue
    p = rows[s]['path']; i0 = s
    while i0 - 1 >= 0 and rows[i0 - 1]['st'] == 'track' and rows[i0 - 1]['path'] == p: i0 -= 1
    tr = rows[s]['tr']; kind = (p.split('@')[0] if '@' in p else 'net')
    if kind == 'mem':
        t0 = rows[i0]['tr']; kind = t0[-1] if (isinstance(t0, list) and t0 and t0[-1] in ('mem', 'chain')) else 'mem?'
    eps = [rows[k]['ep'][0] for k in range(i0, s + 1) if rows[k]['ep'] and rows[k]['ep'][0] is not None]
    e['sk'] = kind; e['slen'] = s - i0 + 1
    nn = [x for x in (rows[k]['tr'] for k in range(i0, s + 1)) if isinstance(x, list) and len(x) >= 3 and isinstance(x[0], int)]
    e['snet'] = nn[-1][0] if nn else None; e['sns'] = nn[-1][1] if nn else None
    e['sfrac'] = (e['sns'] / e['snet']) if (nn and e['snet']) else None
    e['sep'] = float(np.median(eps)) if eps else None; e['sepmax'] = float(np.max(eps)) if eps else None
y = np.array([e['right'] for e in E])
print('source kind: right/wrong relocks (ON / W)')
for k in sorted({str(e['sk']) for e in E}):
    a = [e for e in E if str(e['sk']) == k]
    print(f"  {k:6s} {sum(e['right'] for e in a):3d}/{sum(1-e['right'] for e in a):3d}  ({sum(e['ON'] for e in a if e['right'])} / {sum(e['W'] for e in a if not e['right'])})")
for f in ('slen', 'snet', 'sns', 'sfrac', 'sep', 'sepmax'):
    x = np.array([np.nan if e.get(f) is None else e[f] for e in E], float); ok = np.isfinite(x)
    print(f"  {f:7s} AUC {auc(x, y):.3f}  median right {np.nanmedian(x[y==1]):.2f} wrong {np.nanmedian(x[y==0]):.2f}")
print('sns bins: right/wrong (ON/W)')
for lo, hi in ((0, 1), (1, 2), (2, 3), (3, 5), (5, 10), (10, 999)):
    a = [e for e in E if e.get('sns') is not None and lo <= e['sns'] < hi]
    print(f"  [{lo},{hi}) {sum(e['right'] for e in a):3d}/{sum(1-e['right'] for e in a):3d}  ({sum(e['ON'] for e in a if e['right'])} / {sum(e['W'] for e in a if not e['right'])})")
print('relock now: ns3 x epi e (right/wrong, ON/W)')
for nm, fn in (('e>=4 now', lambda e: e['e'] is not None and e['e'] >= 4), ('e<4 or None', lambda e: not (e['e'] is not None and e['e'] >= 4))):
    a = [e for e in E if fn(e)]
    print(f"  {nm:12s} {sum(e['right'] for e in a):3d}/{sum(1-e['right'] for e in a):3d}  ({sum(e['ON'] for e in a if e['right'])} / {sum(e['W'] for e in a if not e['right'])})")
json.dump(E, open(f'{T27}/res/mem27src_{suf}.json', 'w'))
