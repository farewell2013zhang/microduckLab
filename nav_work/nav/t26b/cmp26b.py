"""t25/cmp25.py A.jsonl B.jsonl [N]: row diffs (all fields except timing T) over the first N rows (default: min length)."""
import sys, json
a = [json.loads(l) for l in open(sys.argv[1])]; b = [json.loads(l) for l in open(sys.argv[2])]
n = int(sys.argv[3]) if len(sys.argv) > 3 else min(len(a), len(b)); n = min(n, len(a), len(b))
d = 0; first = None
for x, y in zip(a[:n], b[:n]):
    x.pop('T', None); y.pop('T', None)
    if x != y:
        d += 1; first = first or (x['i'], [k for k in x if x[k] != y.get(k)])
print(f'rows {n} diffs {d} first {first}')
