"""t28/ana28b.py SUF: per chain-force birth, hit-level relative evidence (e vs frame noise p99/p98/p95 outside the raw net mask):
how many births would (a) not have reached NS=2 relative strong hits, (b) not be trusted at once (last hit), counted by right/wrong, W/ON."""
import sys, json, glob, numpy as np
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; suf = sys.argv[1]; CD = f'{N}/t19/cache_real'
O = json.load(open(f'{N}/t28/res/ch28_{suf}.json')); by = {}
for o in O: by.setdefault(o['tag'], []).append(o)
P = (95, 98, 99); res = {p: {'a': [0, 0, 0, 0], 'b': [0, 0, 0, 0], 'ab': [0, 0, 0, 0]} for p in P}
for tag, L in by.items():
    D = {}
    for f in sorted(glob.glob(f'{CD}/{tag}.c*.npz')):
        z = np.load(f)
        for j in range(int(z['n'])): D[int(z[f'i_{j}'])] = (f, j)
    H = {json.loads(l)['i']: json.loads(l) for l in open(f'{N}/t28/out/{tag}.ch_rp_{suf}.jsonl')}
    zc = {}
    for o in L:
        q = {p: [] for p in P}; ee = []
        for x in H[o['i']]['h']:
            if x['i'] not in D or 'e' not in x: continue
            f, j = D[x['i']]
            if f not in zc: zc = {f: np.load(f)}
            z = zc[f]; sh = tuple(z[f'shape_{j}']); m = np.unpackbits(z[f'mask_{j}'])[:int(np.prod(sh))].reshape(sh)[::4, ::4] > 0
            s = z[f'scs_{j}'].astype(np.float32)[~m]; ee.append(x['e'])
            for p in P: q[p].append(float(np.percentile(s, p)))
        for p in P:
            st = [e >= max(4.0, qq) for e, qq in zip(ee, q[p])]
            a = sum(st) < 2; b = not (st and st[-1])
            k = 0 if o['right'] else 2; v = o['ON'] if o['right'] else o['W']
            for key, cond in (('a', a), ('b', b), ('ab', a or b)):
                if cond: res[p][key][k] += 1; res[p][key][k + 1] += v
R = [o for o in O if o['right']]; W = [o for o in O if not o['right']]
print(f'births right {len(R)} ON {sum(o["ON"] for o in R)}, wrong {len(W)} W {sum(o["W"] for o in W)}')
for p in P:
    for key in ('a', 'b', 'ab'):
        r = res[p][key]; print(f'p{p} {key:2s}: right {r[0]:3d} (ON {r[1]:5d})  wrong {r[2]:3d} (W {r[3]:5d})')
