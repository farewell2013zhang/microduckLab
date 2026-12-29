"""t40/cmp40.py A.jsonl B.jsonl: row diffs ignoring timing fields (T, *_ms); prints n rows and diff counts per key."""
import sys, json, collections
a = [json.loads(l) for l in open(sys.argv[1])]; b = [json.loads(l) for l in open(sys.argv[2])]
skip = {'T', 'rs_ms', 'app_ms', 'tr_ms', 'tof_ms', 'sm_ms', 'sf_ms', 'recv_ms', 'start_ms', 'out_ms', 'state_age_ms', 'render_ns', 'recv_ns', 'out_ns'}
c = collections.Counter(); n = min(len(a), len(b))
for x, y in zip(a, b):
    for k in set(x) | set(y):
        if k in skip: continue
        if x.get(k) != y.get(k): c[k] += 1
print('rows', len(a), len(b), 'diffs', sum(c.values()), dict(c))
