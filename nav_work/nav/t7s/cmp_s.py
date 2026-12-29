"""t7s/cmp_s.py A.jsonl B.jsonl: frames where the tracker outputs (st, u, v, half, misses, bb) differ."""
import sys, json
A = [json.loads(l) for l in open(sys.argv[1])]; B = [json.loads(l) for l in open(sys.argv[2])]
k = lambda r: (r['st'], r['u'], r['v'], r['half'], r['misses'], r['bb'])
d = [a['i'] for a, b in zip(A, B) if k(a) != k(b)]
print(sys.argv[2].split('/')[-1], 'rows', len(A), len(B), 'differ', len(d), 'first', d[:10])
