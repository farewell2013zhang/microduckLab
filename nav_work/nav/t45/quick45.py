"""t45/quick45.py SFX TAGS..: quick class x decision counts of out/TAG.grow45SFX.jsonl (tuning helper)"""
import sys, json, numpy as np
from collections import Counter, defaultdict
sfx = sys.argv[1]; tags = sys.argv[2:]
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
C = defaultdict(Counter); D = defaultdict(lambda: [0, 0, 0, 0, 0])
for t in tags:
    dz = np.load(f'{N}/diag45/out/{t}.depth45.npz'); DEP = dict(zip(dz['idx'].tolist(), dz['dep']))
    cs = json.load(open(f'{N}/diag45/out/{t}.cases45.json'))['cases']
    for l in open(f'{N}/t45/out/{t}.grow45{sfx}.jsonl'):
        r = json.loads(l); c = cs[r['ci']]
        cls = {'synT': 'synT', 'synS': 'synS'}.get(c['kind']) or ('fixTm' if c['lab'] == 'Tm' else ('fixFunk' if c['lab'] == 'F' and c['res'] in ('unk', 'timeout') else ('fixF' if c['lab'] == 'F' else 'fixO')))
        for W in ('G5', 'G10'):
            C[(cls, W)][r['dec'][W]] += 1
            if cls == 'synS':
                p = list(c['pts'].values())[0]; dd = DEP.get(c['i0']); z = float(dd[int(np.clip(p[1] / 4, 0, 159)), int(np.clip(p[0] / 4, 0, 89))]) if dd is not None else 9
                b = '<0.6' if z < 0.6 else ('0.6-1.5' if z < 1.5 else ('1.5-3' if z < 3 else '>3'))
                C[(f'synS{b}', W)][r['dec'][W]] += 1
        if 'full' in r and r.get('dwin', True):
            for W in ('D5', 'D10'):
                q = r['full']['res'][W]
                if not q['avail']: continue
                d = D[W]; d[0] += 1; d[1] += q['nfalse']
                if q['tgt']: d[2] += 1; d[3] += int(q['found']); d[4] += int(q.get('raw', 0))
for k in sorted(C):
    c = C[k]; n = sum(c.values()); print(f'{k[0]:12s} {k[1]:4s} n={n:3d} ok {c["ok"]:3d} ({100*c["ok"]/n:4.0f}%) rej {c["rej"]:3d} ({100*c["rej"]/n:4.0f}%) unk {c["unk"]:3d} none {c["none"]:3d}')
for W, d in D.items():
    print(W, 'windows', d[0], 'false/win %.2f' % (d[1] / max(d[0], 1)), 'recall %d/%d = %.0f%%' % (d[3], d[2], 100 * d[3] / max(d[2], 1)), 'raw tiles %d' % d[4])
