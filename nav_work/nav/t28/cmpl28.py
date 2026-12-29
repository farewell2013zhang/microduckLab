"""t26c/cmp26c.py LIVE_REPLAY.jsonl OFFLINE.jsonl [N]: row diffs of the tracker fields between a trk_live26c REPLAY run and an offline
t26b/trk_r26b (or t19 c3r) run, matched by frame index i."""
import sys, json
F = ('net', 'st', 'u', 'v', 'half', 'misses', 'still', 'ntg', 'bb', 'path', 'id', 'app', 'al', 'tr', 'x')
a = {r['i']: r for r in map(json.loads, open(sys.argv[1]))}; b = {r['i']: r for r in map(json.loads, open(sys.argv[2]))}
n = int(sys.argv[3]) if len(sys.argv) > 3 else None
ks = sorted(set(a) & set(b)); ks = ks[:n] if n else ks
d = [i for i in ks if any(a[i].get(k) != b[i].get(k) for k in F)]
print(f'rows {len(ks)} (live {len(a)} offline {len(b)}) diffs {len(d)}' + (f' first i={d[0]} fields {[k for k in F if a[d[0]].get(k) != b[d[0]].get(k)]}' if d else ''))
