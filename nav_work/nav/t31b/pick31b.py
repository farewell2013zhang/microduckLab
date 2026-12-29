"""t31b/pick31b.py ARM...: T31b rule (fixed before any result) on res/j_ARM.json.
PASS if twin kept3 diff CI lower > 0 AND twin AW/trk diff mean < 0 AND its CI upper < +1, AND in every sim domain and the pooled ALL row,
for both step settings E and S: kept3 diff CI lower > -2 AND AW/trk diff CI upper < +2. BEST = passing arm with the largest twin kept3 mean gain.
TOP2 (stage-2 fb30 versions): passing arms by twin kept3 gain; filled with arms with twin AW mean < 0 by kept3 gain; then the rest by kept3 gain."""
import sys, json
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t31b'
res = []
for a in sys.argv[1:]:
    J = json.load(open(f'{N}/res/j_{a}.json')); t = J['twin']; why = []
    if not t['kept3']['lo'] > 0: why.append(f"twin kept3 lo {t['kept3']['lo']:+.2f}")
    if not t['aw']['d'] < 0: why.append(f"twin AW mean {t['aw']['d']:+.2f}")
    if not t['aw']['hi'] < 1: why.append(f"twin AW hi {t['aw']['hi']:+.2f}")
    worst = {}
    for st in ('E', 'S'):
        S = J['sim'].get(st)
        if not S: why.append(f'no sim {st}'); continue
        for dom, c in S.items():
            if dom == 'ms': continue
            if not c['kept3'][1] > -2: why.append(f"sim {st} {dom} kept3 lo {c['kept3'][1]:+.2f}")
            if not c['aw'][2] < 2: why.append(f"sim {st} {dom} AW hi {c['aw'][2]:+.2f}")
        doms = [d for d in S if d not in ('ms', 'ALL')]
        worst[st] = (min(doms, key=lambda d: S[d]['kept3'][1]), min(S[d]['kept3'][1] for d in doms), max(doms, key=lambda d: S[d]['aw'][2]), max(S[d]['aw'][2] for d in doms))
    ok = not why; res.append((a, ok, t['kept3']['d'], t['aw']['d']))
    ws = ' '.join(f"{st}: kept3lo {w[1]:+.2f} ({w[0]}) AWhi {w[3]:+.2f} ({w[2]})" for st, w in worst.items())
    print(f"{a:10s} {'PASS' if ok else 'fail'}  twin kept3 {t['kept3']['d']:+.2f} [{t['kept3']['lo']:+.2f},{t['kept3']['hi']:+.2f}] AW {t['aw']['d']:+.2f} [{t['aw']['lo']:+.2f},{t['aw']['hi']:+.2f}] | sim worst {ws} | {'; '.join(why)}")
P = sorted([r for r in res if r[1]], key=lambda r: -r[2])
print('BEST', P[0][0] if P else 'NONE')
top = [r[0] for r in P]
top += [r[0] for r in sorted([r for r in res if not r[1] and r[3] < 0], key=lambda r: -r[2])]
top += [r[0] for r in sorted([r for r in res if r[0] not in top], key=lambda r: -r[2])]
print('TOP2', ' '.join(top[:2]))
print('MAXK3', max(res, key=lambda r: r[2])[0])
