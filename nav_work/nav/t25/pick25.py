"""t25/pick25.py FIN_TXT: apply the T24/T25 pick rule (HANDOFF, fixed before results) to fin24 RES lines (base c3r).
Pass: kept3 - c3r CI lower > 0 AND AW/trk - c3r CI upper < +3 AND vw - c3r CI upper < +3.
Best (for SHOLD-off check + drawings): passing setting with the largest kept3 mean gain; if none passes, the largest kept3 mean gain.
Prints a table and 'BEST name PASS|NONE'."""
import sys, re
R = {}
for l in open(sys.argv[1]):
    m = re.match(r'RES (\S+)-c3r (\S+)\s+mean ([-+\d.]+) \[([-+\d.]+),([-+\d.]+)\] better (\d+)/12', l)
    if m: R.setdefault(m[1], {})[m[2]] = (float(m[3]), float(m[4]), float(m[5]), int(m[6]))
ok = {}
for a, d in R.items():
    if 'kept3' not in d: continue
    p = d['kept3'][1] > 0 and d['aw'][2] < 3 and d['vw'][2] < 3; ok[a] = p
    print(f"{a:8s} " + '  '.join(f"{k} {d[k][0]:+.2f} [{d[k][1]:+.2f},{d[k][2]:+.2f}] {d[k][3]}/12" for k in ('vw', 'kept', 'kept3', 'aw')) + f"  {'PASS' if p else 'fail'}")
P = [a for a in ok if ok[a]]
best = max(P or list(ok), key=lambda a: R[a]['kept3'][0])
print('BEST', best, 'PASS' if P else 'NONE')
C = [a for a in P if R[a]['kept3'][3] >= 9]
print('CLEAR', max(C, key=lambda a: R[a]['kept3'][0]) if C else 'NONE', '(pass AND kept3 better on >= 9/12: online run)')
