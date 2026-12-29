"""t26b/pick26.py FIN_TXT: T26 pick rule (HANDOFF, fixed before results), base c3r.
Pass: AW/trk - c3r CI upper < 0 AND kept3 - c3r CI lower > -2 AND vw - c3r CI upper < +2. Best = passing arm with the lowest AW mean
diff (none passes: lowest AW mean diff). CLEAR = best passes and AW better on >= 9/12. Prints table, 'BEST name PASS|NONE', 'CLEAR name|NONE'."""
import sys, re
R = {}
for l in open(sys.argv[1]):
    m = re.match(r'RES (\S+)-c3r (\S+)\s+mean ([-+\d.]+) \[([-+\d.]+),([-+\d.]+)\] better (\d+)/12', l)
    if m: R.setdefault(m[1], {})[m[2]] = (float(m[3]), float(m[4]), float(m[5]), int(m[6]))
ok = {}
for a, d in [(a, d) for a, d in R.items() if not a.startswith('m4')]:
    p = d['aw'][2] < 0 and d['kept3'][1] > -2 and d['vw'][2] < 2; ok[a] = p
    print(f"{a:8s} " + '  '.join(f"{k} {d[k][0]:+.2f} [{d[k][1]:+.2f},{d[k][2]:+.2f}] {d[k][3]}/12" for k in ('vw', 'kept', 'kept3', 'aw')) + f"  {'PASS' if p else 'fail'}")
P = [a for a in ok if ok[a]]
best = min(P or [a for a in R if not a.startswith('m4')], key=lambda a: R[a]['aw'][0])
print('BEST', best, 'PASS' if P else 'NONE')
print('CLEAR', best if (P and R[best]['aw'][3] >= 9) else 'NONE')
