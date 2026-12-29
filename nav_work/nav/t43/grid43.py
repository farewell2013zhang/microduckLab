"""t43/grid43.py SET: selection grid (HANDOFF rule, amended): verdict MF x NMIN x LAGREE x NBG; per setting the proxy arms of ana43;
prints births evidence summary + best arms; json res/grid43_SET.json."""
import sys, json, itertools, numpy as np
s = sys.argv[1]; sys.argv = ['x']; sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t43'); import ana43 as A, gate43 as G
res = []; rng = np.random.default_rng(0)
arms = []
for B in (5, 8, 15):
    for KM in (1, 2):
        for pend in ('strict', 'lean'): arms.append(dict(B=B, KM=KM, pend=pend))
for T in (15, 30, 45, 75):
    for NST in (3, 5, 10): arms.append(dict(T=T, NST=NST))
for B in (8, 15):
    for KM in (1, 2):
        for pend in ('strict', 'lean'):
            for T in (30, 45, 75):
                for NST in (3, 5): arms.append(dict(B=B, KM=KM, pend=pend, T=T, NST=NST))
for MF, NMIN, LAG, NBG in itertools.product((0.2, 0.3, 0.4), (2, 3), (1, 2), (0, 20)):
    p = dict(G.P_DEF, MF=MF, NMIN=NMIN, LAGREE=LAG, NBG=NBG)
    SS = [A.load(t, 'log', p) for t in A.tags(s)]
    # birth evidence summary @1 s
    ev = {True: [], False: []}
    for S in SS:
        for l, f in S['locks'].items():
            on = S['on'][f]; ev[bool(on.sum() > (~on).sum())].append(bool((S['V'][f[:16]] == 1).any()))
    fr = {k: [0, 0, 0] for k in ('on', 'W')}
    for S in SS:
        for k, m in (('on', S['trk'] & S['on']), ('W', S['trk'] & ~S['on'])):
            v = S['V'][m]; fr[k][0] += (v == 1).sum(); fr[k][1] += (v == -1).sum(); fr[k][2] += (v == 0).sum()
    head = dict(MF=MF, NMIN=NMIN, LAGREE=LAG, NBG=NBG, right_move1s=float(np.mean(ev[True])), wrong_move1s=float(np.mean(ev[False])),
                on_frames=[x / sum(fr['on']) for x in fr['on']], W_frames=[x / sum(fr['W']) for x in fr['W']])
    for kw in arms:
        R = [A.policy(S, **kw) for S in SS]; reps = [r[0] for r in R]; m = A.metr(SS, reps); rm = A.recmean(SS, reps, rng)
        res.append(dict(head, arm=kw, m=m, rm=rm, st={k: sum(r[1][k] for r in R) for k in R[0][1]}))
    print(f"MF {MF} NMIN {NMIN} LAGREE {LAG} NBG {NBG}: births move@1s right {100*head['right_move1s']:.0f}% wrong {100*head['wrong_move1s']:.0f}% | on m/s/ct "
          + '/'.join(f'{100*x:.0f}' for x in head['on_frames']) + ' | W ' + '/'.join(f'{100*x:.0f}' for x in head['W_frames']), flush=True)
json.dump(res, open(f'/Users/samsung-pc/MicroduckLab/nav_work/nav/t43/res/grid43_{s}.json', 'w'), default=float)
ok = [r for r in res if r['rm']['fk'][0] >= -2.0]
ok.sort(key=lambda r: (round(r['rm']['aw'][0], 1), r['arm'].get('B', 99), -r['arm'].get('T', 0), -r['MF']))
print('\nTop 12 by rec-mean AW diff with proxy fk >= -2.0:')
for r in ok[:12]:
    print(f"{r['MF']} {r['NMIN']} L{r['LAGREE']} nbg{r['NBG']} {r['arm']}: AW {r['rm']['aw'][0]:+.2f} [{r['rm']['aw'][1]:+.2f},{r['rm']['aw'][2]:+.2f}] fk {r['rm']['fk'][0]:+.2f} "
          f"Wcut {r['m']['Wcut']:.1f}% on lost {r['m']['onrm']} fk lost {r['m']['fklost']} st {r['st']}")
