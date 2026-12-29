"""t62/diag/pfwhy62.py: for missed moving frames whose raw ALL detector output hits the mover (miss62 rawid), why the final output lost it:
pf61e dropped the object on that frame / whole object (judge jsonl reason) or the combo dropped a kept S3/S4 region (overlap with a main region
>= 0.3 or within 10 px of one: owned by a main object that does not hit). Prints counts per reason and per set; writes diag/pfwhy.json."""
import json, glob, pickle, collections, re
D = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t62'
PF = dict(tw=f'{D}/out/dev/base/tw', dP=f'{D}/out/dev/base/dP', dY=f'{D}/out/dev/base/dY', simdev='/Users/samsung-pc/MicroduckLab/nav_work/nav/t61e/out/final/sim')
rows = [r for s in ('tw', 'dP', 'dY', 'simdev') for r in json.load(open(f'{D}/diag/rows_{s}.json')) if not r['hit'] and r.get('rawid')]
J = {}; KEPT = {}
def judge(s, tag):
    if (s, tag) not in J:
        d = collections.defaultdict(list)
        for fn in glob.glob(f'{PF[s]}/judge_{tag}.jsonl'):
            for l in open(fn):
                x = json.loads(l); d[x['obj']].append(x)
        J[(s, tag)] = d
        fr = {}
        for fn in glob.glob(f'{PF[s]}/main1/{tag}_*.pkl'):
            A = pickle.load(open(fn, 'rb'))
            for f, v in A['frames'].items(): fr[f] = {oi for oi, _ in v}
        KEPT[(s, tag)] = fr
    return J[(s, tag)], KEPT[(s, tag)]
out = []; cnt = collections.Counter(); per = collections.defaultdict(collections.Counter)
for r in rows:
    jd, kept = judge(r['set'], r['tag']); f = r['f']; why = []
    for oi, src in zip(r['rawid'], r['raw']):
        if oi in kept.get(f, set()): why.append(f'{src}: kept by pf, dropped by combo (owned by a main region)'); continue
        js = jd.get(oi, [])
        fj = [x for x in js if x['f'] == f]; oj = [x for x in js if x['f'] == -1]
        if fj and not fj[0]['keep']: w = fj[0]['why']
        elif oj and not oj[0]['keep']: w = 'object: ' + oj[0]['why']
        elif not js: w = 'main object not judged (pf main filter / not output)'
        else: w = 'dropped (other: ' + (js[-1]['why'] if js else '') + ')'
        w = re.sub(r'\{.*', '', w).strip(); why.append(f'{src}: {w}')
    k = sorted(set(why))[0]; cnt[k] += 1; per[r['set']][k] += 1; out.append(dict(set=r['set'], tag=r['tag'], f=f, k=r['k'], why=why))
json.dump(out, open(f'{D}/diag/pfwhy.json', 'w'))
for k, v in cnt.most_common(): print(v, k)
for s, c in per.items(): print(s, c.most_common(6))
