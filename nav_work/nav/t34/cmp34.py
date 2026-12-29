"""t34/cmp34.py (copy of t31b/cmp31b.py) A.jsonl B.jsonl: row diffs (all fields except timing T) over the full length; lengths must match (else diffs = -1)."""
import sys, json
a = [json.loads(l) for l in open(sys.argv[1])]; b = [json.loads(l) for l in open(sys.argv[2])]
d = 0; first = None
for x, y in zip(a, b):
    x.pop('T', None); y.pop('T', None)
    if x != y:
        d += 1; first = first or (x['i'], [k for k in x if x[k] != y.get(k)])
if len(a) != len(b): d = -1
print(f'{sys.argv[1].split("/")[-1]} vs {sys.argv[2].split("/")[-1]} rows {len(a)}/{len(b)} diffs {d} first {first}')
