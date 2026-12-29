"""t26b/v4rule26b.py FIN_TXT: V4 = union of V1..V3 per the HANDOFF rule (fixed before results). Prints 'V4 v1 v3' etc."""
import sys, re
R = {}
for l in open(sys.argv[1]):
    m = re.match(r'RES (\S+)-c3r (\S+)\s+mean ([-+\d.]+) \[([-+\d.]+),([-+\d.]+)\] better (\d+)/12', l)
    if m: R.setdefault(m[1], {})[m[2]] = (float(m[3]), float(m[4]), float(m[5]))
V = ['v1', 'v2', 'v3']; k0 = R['m4r']['kept3'][0]
q = [v for v in V if R[v]['kept3'][0] > k0 and R[v]['aw'][2] < 0]
if len(q) < 2:
    p = [v for v in V if R[v]['aw'][0] < 0]; p = p if len(p) >= 2 else V
    q = sorted(p, key=lambda v: -R[v]['kept3'][0])[:2]
print('V4', ' '.join(sorted(q)))
