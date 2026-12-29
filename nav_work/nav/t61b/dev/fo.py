"""dev/fo.py PFDIR EX: false S3/S4 regions of C12_EX.json -> object, judge record of the object (nearest judged frame)"""
import sys, json, collections
pf, ex = sys.argv[1], sys.argv[2]
d = json.load(open(f'{pf}/C12_{ex}.json')); J = collections.defaultdict(list)
import glob
for fn in glob.glob(f'{pf}/judge_*.jsonl'):
    for l in open(fn): j = json.loads(l); J[(j['tag'], j['obj'])].append(j)
seen = collections.Counter(); rows = {}
for tag, f, oid, f2 in d['fobj']:
    if oid < 10000: seen[('main', tag)] += 1; continue
    o = oid - 10000; js = J.get((tag, o), [])
    j = min(js, key=lambda q: abs(q['f'] - f)) if js else None
    rows.setdefault((tag, o), []).append(f)
    if j: rows[(tag, o)] = rows[(tag, o)]
for (tag, o), fs in sorted(rows.items()):
    js = J.get((tag, o), []); j = min(js, key=lambda q: abs(q['f'] - fs[0])) if js else {}
    inf = j.get('info', {}); rr = inf.pop('rr', {})
    print(tag[-4:], o, j.get('src'), 'false frames', fs[0], '-', fs[-1], len(fs), j.get('why'), inf, {k: (v.get('ang'), v.get('Bw'), v.get('dx'), v.get('dy'), v.get('rres')) for k, v in rr.items()})
print(seen)
