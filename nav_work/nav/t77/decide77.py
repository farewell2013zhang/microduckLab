"""t77/decide77.py: pre-registered dev rules (written before any dev result was seen) -> res/dev_decision.json.
TN (item 1 track size): 2 if the TN=2 dev chain (h77) has false + major <= the TN=3 chain (h77n3) on tw + simdev + dP (+ dY false / spill)
and hits >= ; else 3.  TCW (item 5 withhold evidence): 1 if the TCW=1 post (q1) removes px that are >= 60 % off truth (audit vs h77 on tw +
simdev) AND its dev false + major <= TCW=0 (q0); else 0."""
import json, re
def dev(v):
    out = dict(fm=0, hit=0)
    for l in open(f'res/dev_{v}.txt'):
        w = l.split()
        if w and w[0] in ('tw', 'simdev', 'dP'):
            i = w.index(v); a = [int(x) for x in w[i + 1].split('/')]; out['fm'] += a[0] + a[1]; out['hit'] += a[3]
        if w and w[0] == 'dY':
            g = lambda k: int(re.search(rf"'{k}': (\d+)", l).group(1)); out['fm'] += g('false_frames') + g('spill_major'); out['hit'] += g('vm_hit')
    return out
D = {v: dev(v) for v in ('b76', 'h77', 'h77n3', 'q0', 'q1')}
TN = 2 if D['h77']['fm'] <= D['h77n3']['fm'] and D['h77']['hit'] >= D['h77n3']['hit'] else 3
au = dict(rem_on=0, rem_off=0)
for s in ('tw', 'simdev'):
    a = json.load(open(f'res/devau_{s}.json'))['audit'][2]          # dirs: h77, q0, q1 -> index 2 = q1 vs h77
    au['rem_on'] += a['rem_on']; au['rem_off'] += a['rem_off']
off = au['rem_off'] / max(au['rem_on'] + au['rem_off'], 1)
TCW = 1 if off >= 0.6 and D['q1']['fm'] <= D['q0']['fm'] else 0
json.dump(dict(TN=TN, TCW=TCW, dev=D, q1_audit=au, q1_off_frac=round(off, 3)), open('res/dev_decision.json', 'w'), indent=1)
print(json.dumps(dict(TN=TN, TCW=TCW, dev=D, q1_audit=au, q1_off_frac=round(off, 3))))
