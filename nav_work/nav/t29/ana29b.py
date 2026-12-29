"""t29/ana29b.py SUF: grid of combined rules on the step-1 locks (open loop, increments over the c3m3 baseline-blocked set).
lam: moved -> -TM; flat (nf >= FN, nh == 0) -> +TF; still (ns >= 1, ns >= nh - ns) -> +TS. thr = max(TE, a q99 [only when rot > R]) exp(lam)."""
import sys, json, math, collections, numpy as np
L = json.load(open(f'/Users/samsung-pc/MicroduckLab/nav_work/nav/t29/res/ana29_{sys.argv[1]}.json')); TE = 4.0


def lam(ev, P):
    if not ev or ev.get('nc', 0) == 0: return 0.0
    if ev['nm'] > 0: return -P['TM']
    if ev['nf'] >= P['FN'] and ev['nh'] == 0: return P['TF']
    if ev['ns'] > 0 and ev['ns'] >= ev['nh'] - ev['ns']: return P['TS']
    return 0.0


def ok(e, q, rot, ev, P):
    if e is None: return None
    base = TE
    if P['a'] > 0 and (rot is None or rot > P['R']): base = max(TE, P['a'] * q)
    return e >= base * math.exp(lam(ev, P))


def surv(o, P):
    if o['kind'] == 'chain' and o['ch']:
        hs = [ok(h.get('e0'), h.get('q') or 0.0, h.get('rt'), (dict(nc=h['tf'][0], nf=h['tf'][1], nh=h['tf'][2], ns=h['tf'][3], nm=h['tf'][4]) if h.get('tf') else None), P) for h in o['ch']['h']]
        if sum(1 for x in hs if x) < 2: return False
    ps = [ok(w[1], w[2], w[3], w[4], P) for w in o['win'][:3]]
    return any(ps) if any(x is not None for x in ps) else True


B = dict(a=0, R=0, TF=0, TS=0, TM=0, FN=1)
base = {id(o): surv(o, B) for o in L}


def run(P, name):
    S = collections.defaultdict(lambda: [0, 0]); tw = tr = 0
    for o in L:
        if not base[id(o)] or surv(o, P): continue
        k = o['kind'] if o['kind'] in ('net', 'chain', 'mem') else 'oth'
        if o['right']: S[k][1] += o['ON']; tr += o['ON']
        else: S[k][0] += o['W']; tw += o['W']
    print(f"{name:34s} +wrongW {tw:5d}  +rightON {tr:5d}  ratio {tw / max(tr, 1):5.1f} | " + ' '.join(f"{k} {v[0]}/{v[1]}" for k, v in sorted(S.items())))


L2, L4, L8 = math.log(2), math.log(4), math.log(8)
for TS in (L2, L4, L8, 3.0): run(dict(B, TS=TS), f'still TS={TS:.2f}')
for FN in (1, 2, 3, 4):
    for TF in (L2, L4): run(dict(B, TF=TF, FN=FN), f'flat FN={FN} TF={TF:.2f}')
for a in (0.25, 0.35, 0.5):
    for R in (0, 2, 3, 5): run(dict(B, a=a, R=R), f'noise a={a} rot>{R}')
for a in (0.35, 0.5):
    for R in (2, 3):
        for TM in (L2, L4): run(dict(B, a=a, R=R, TS=L8, TM=TM), f'noise a={a} rot>{R} TS=ln8 TM={TM:.2f}')
print('--- combos')
for a in (0.35, 0.5):
    for R in (3, 4):
        run(dict(B, a=a, R=R, TS=L2, TF=L2, FN=3), f'noise a={a} rot>{R} + still ln2 flat3 ln2')
run(dict(B, TS=L2, TF=L2, FN=3), 'still ln2 + flat3 ln2')
run(dict(B, TS=L2, TF=L4, FN=4), 'still ln2 + flat4 ln4')
