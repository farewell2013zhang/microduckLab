"""t13d/cmp13d.py TAG A B (+ x events): row-by-row compare of two replays (st, u, v rounded 1e-6, bb, path, misses, still); first diffs."""
import sys, json
A = [json.loads(l) for l in open(f'out/{sys.argv[1]}.trk_{sys.argv[2]}.jsonl')]; B = [json.loads(l) for l in open(f'out/{sys.argv[1]}.trk_{sys.argv[3]}.jsonl')]
r = lambda x: None if x is None else round(x, 6)
k = lambda q: (q['st'], r(q['u']), r(q['v']), q['bb'], q['path'], q['misses'], q["still"], json.dumps(q.get("x"), sort_keys=True))
d = [i for i, (a, b) in enumerate(zip(A, B)) if k(a) != k(b)]
print(sys.argv[1], len(A), len(B), 'diff rows', len(d), 'first', d[:3])
for i in d[:2]: print(' ', k(A[i]), '\n  ', k(B[i]), A[i].get('tr'), B[i].get('tr'))
