"""t30/pick30.py fin30.txt [EXCL,..]: T30 rule (fixed in HANDOFF before results). PASS: kept3 mean >= -0.3 and kept3 CI lower > -1;
AW/trk mean < 0 and CI upper < 0; vw CI upper < +2. BEST = passing arm with the lowest AW mean (arms in EXCL = references, not eligible).
COMB (stage-2 partners for tof): up to 2 non-reference arms: passing arms by lowest AW; then arms with kept3 mean >= -0.3 by lowest AW
(AW CI upper < 0); then arms with kept3 CI lower > -1 by lowest AW (AW CI upper < 0).
MILD = arm with the highest kept3 mean among arms with AW CI upper < 0 (drawn if no arm passes)."""
import sys, re
R = {}
excl = sys.argv[2].split(',') if len(sys.argv) > 2 else []
for l in open(sys.argv[1]):
    m = re.match(r'RES (\S+)-(\S+) (\S+)\s+mean ([-+\d.]+) \[([-+\d.]+),([-+\d.]+)\] better (\d+)/12', l)
    if m: R.setdefault(m.group(1), {})[m.group(3)] = tuple(float(m.group(k)) for k in (4, 5, 6)) + (int(m.group(7)),)
P = []
for a, d in R.items():
    ok = d['kept3'][0] >= -0.3 and d['kept3'][1] > -1 and d['aw'][0] < 0 and d['aw'][2] < 0 and d['vw'][2] < 2
    d['ok'] = ok
    print(f"{a:8s} AW {d['aw'][0]:+.2f} [{d['aw'][1]:+.2f},{d['aw'][2]:+.2f}] {d['aw'][3]}/12  kept3 {d['kept3'][0]:+.2f} [{d['kept3'][1]:+.2f},{d['kept3'][2]:+.2f}] {d['kept3'][3]}/12  vw {d['vw'][0]:+.2f} [{d['vw'][1]:+.2f},{d['vw'][2]:+.2f}]  -> {'PASS' if ok else 'fail'}{' (ref)' if a in excl else ''}")
    if ok and a not in excl: P.append((d['aw'][0], a))
print('BEST', sorted(P)[0][1] if P else 'NONE')
el = [a for a in R if a not in excl]
c1 = sorted([a for a in el if R[a]['ok']], key=lambda a: R[a]['aw'][0])
c2 = sorted([a for a in el if a not in c1 and R[a]['kept3'][0] >= -0.3 and R[a]['aw'][2] < 0], key=lambda a: R[a]['aw'][0])
c3 = sorted([a for a in el if a not in c1 + c2 and R[a]['kept3'][1] > -1 and R[a]['aw'][2] < 0], key=lambda a: R[a]['aw'][0])
print('COMB', ' '.join((c1 + c2 + c3)[:2]))
mm = sorted([a for a in el if R[a]['aw'][2] < 0], key=lambda a: -R[a]['kept3'][0])
print('MILD', mm[0] if mm else 'NONE')
