"""t69/birdhit69.py JSON...: bird y61c 170-206 visible-moving frames hit (score67-style per-frame dump 'vmh')."""
import sys, json
for fn in sys.argv[1:]:
    d = json.load(open(fn)); b = [(f, h) for t, k, f, h in d['vmh'] if t == 'y61c_l_s603' and k == 0 and 170 <= f <= 206]
    print(fn.split('/')[-1], 'bird', sum(h for _, h in b), 'of', len(b), 'missed', [f for f, h in b if not h], 'vm_hit', d['vm_hit'])
