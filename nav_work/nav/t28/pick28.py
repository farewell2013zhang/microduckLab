"""t27/pick27.py fin27.txt: T27 step-2 rule (fixed in HANDOFF before results). PASS: AW/trk mean < 0 and CI upper < 0; kept3 CI lower > -2;
vw CI upper < +2. BEST = passing arm with the lowest AW mean (if another passing arm is within 0.5 AW points, the higher kept3 mean)."""
import sys, re
R = {}
for l in open(sys.argv[1]):
    m = re.match(r'RES (\S+)-(\S+) (\S+)\s+mean ([-+\d.]+) \[([-+\d.]+),([-+\d.]+)\] better (\d+)/12', l)
    if m: R.setdefault(m.group(1), {})[m.group(3)] = tuple(float(m.group(k)) for k in (4, 5, 6)) + (int(m.group(7)),)
P = []
for a, d in R.items():
    ok = d['aw'][0] < 0 and d['aw'][2] < 0 and d['kept3'][1] > -2 and d['vw'][2] < 2
    print(f"{a:6s} AW {d['aw'][0]:+.2f} [{d['aw'][1]:+.2f},{d['aw'][2]:+.2f}] {d['aw'][3]}/12  kept3 {d['kept3'][0]:+.2f} [{d['kept3'][1]:+.2f},{d['kept3'][2]:+.2f}] {d['kept3'][3]}/12  vw {d['vw'][0]:+.2f} [{d['vw'][1]:+.2f},{d['vw'][2]:+.2f}]  -> {'PASS' if ok else 'fail'}")
    if ok: P.append((d['aw'][0], -d['kept3'][0], a))
if P:
    P.sort(); best = P[0]
    for x in P[1:]:
        if x[0] - best[0] <= 0.5 and -x[1] > -best[1]: best = x
    print('BEST', best[2])
else: print('BEST NONE')
