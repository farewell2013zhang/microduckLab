"""t77/gate77.py: SCV option (a) acceptance on dev (parent decision 2026-12-31): T77 full config (q0n3 = TN=3 + post TCW=0, SCV with the
surrounding-plane static law) vs T76 (b76): dY false <= b76 + 1; tw / simdev / dP false and major spill <= b76. Exit 1 if not met."""
import re, sys
def dev(v):
    out = {}
    for l in open(f'res/dev_{v}.txt'):
        w = l.split()
        if w and w[0] in ('tw', 'simdev', 'dP'):
            a = [int(x) for x in w[w.index(v) + 1].split('/')]; out[w[0]] = dict(false=a[0], major=a[1], minor=a[2], hit=a[3])
        if w and w[0] == 'dY':
            g = lambda k: int(re.search(rf"'{k}': (\d+)", l).group(1))
            out['dY'] = dict(false=g('false_frames'), major=g('spill_major'), minor=g('spill_minor'), hit=g('vm_hit'))
    return out
B, Q = dev('b76'), dev('q0n3'); ok = True
for s in ('tw', 'simdev', 'dP', 'dY'):
    print(s, 'b76', B[s], 'q0n3', Q[s])
    if s == 'dY': ok &= Q[s]['false'] <= B[s]['false'] + 1
    else: ok &= Q[s]['false'] <= B[s]['false'] and Q[s]['major'] <= B[s]['major']
print('GATE', 'PASS' if ok else 'FAIL'); sys.exit(0 if ok else 1)
