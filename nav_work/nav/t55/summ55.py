"""t55/summ55.py: phase-1 table res/phase1.md + res/phase1_gate.json from out/probe_*.jsonl (modes n = T53n, i = T55 'img', f = T55 'fit2')."""
import json, glob, numpy as np
D = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t55'
R = {}
for fn in glob.glob(f'{D}/out/probe_*.jsonl'):
    for l in open(fn):
        d = json.loads(l); R[(d['tag'][-4:], d['f'])] = d
WIN = [('s217', 3925, 3965), ('s217', 3944, 3955), ('s233', 2280, 2390), ('s233', 2357, 2368), ('s233', 2357, 2360), ('s233', 2361, 2368),
       ('s270', 5746, 5756), ('s217', 140, 170), ('s217', 7440, 7500), ('s217', 8826, 8880), ('s218', 2612, 2678), ('s218', 5255, 5320), ('s218', 7278, 7353)]
GATE = [('s217', 3944, 3955), ('s233', 2357, 2368)]
def agg(t, a, b):
    fr = [R[(t, f)] for f in range(a, b + 1) if (t, f) in R]
    mv = [d for d in fr if d['mov'] and d['n_m'].get('n', 0) > 0]
    o = dict(frames=len(fr), mov=len(mv))
    for md in 'nif':
        n = sum(d[f'{md}_m']['n'] for d in mv); s = lambda k: sum(d[f'{md}_m'].get(k, 0) for d in mv)
        o[md] = dict(mpx=n, inf=s('inf') / max(n, 1), con=s('con') / max(n, 1), infcon=s('infcon') / max(n, 1),
                     tol_m=float(np.median([d[f'{md}_m']['tolmed'] for d in mv])) if mv else None)
        rr = [d for d in fr if d.get(f'{md}_r', {}).get('n', 0) > 0]; nr = sum(d[f'{md}_r']['n'] for d in rr)
        o[md].update(rpx=nr, rcon=sum(d[f'{md}_r']['con'] for d in rr) / max(nr, 1),
                     tol_r=float(np.median([d[f'{md}_r']['tolmed'] for d in rr])) if rr else None)
        ra = [d for d in fr if d.get(f'{md}_a', {}).get('n', 0) > 0]; na = sum(d[f'{md}_a']['n'] for d in ra)
        o[md].update(apx=na, acon=sum(d[f'{md}_a']['con'] for d in ra) / max(na, 1))
    tm = [d['m_terms'] for d in mv if 'm_terms' in d]
    o['terms_m'] = np.round(np.median(tm, 0), 2).tolist() if tm else None
    o['fm_m'] = [round(float(np.median([d[k] for d in mv if d.get(k) is not None])), 2) if mv else None for k in ('m_FM', 'm_FM55i', 'm_FM55f', 'm_RFmag', 'm_R2mag')]
    return o
L = ['# T55 phase 1: tolerance probe (T53n n | T55 img i | T55 fit2 f)', '',
     'mover = truth mover textured px on moving frames; ring = static px 2-15 px around truth; rest = px > 15 px from truth (all frames).',
     'tol = 3 tau median over valid lags (px median, then median over frames); inf = informative (>= 3 lags |n.U_k| >= max(3 tau, 2)); con = contradicting; inf|con.',
     'terms (T53n, mover px, median): sig_k | REL |fl| | KAP parallax. |flow| medians on mover px: FM | FM55 img | FM55 fit2 | |RF(om)| | |R2 fit|.', '',
     '| window | frames/mov | tol mover n/i/f | tol ring n/i/f | mover inf n/i/f | mover con n/i/f | mover inf|con n/i/f | ring con n/i/f | rest con n/i/f | terms | flow FM/i/f/RF/R2 |',
     '|---|---|---|---|---|---|---|---|---|---|---|']
G = {}
f2 = lambda x: '-' if x is None else f'{x:.1f}'
p = lambda x: f'{100 * x:.1f}'
for t, a, b in WIN:
    o = agg(t, a, b); G[f'{t} {a}-{b}'] = o
    L.append(f"| {t} {a}-{b} | {o['frames']}/{o['mov']} | " + ' | '.join('/'.join((f2 if k.startswith('tol') else p)(o[md][k]) if o[md][k] is not None else '-' for md in 'nif')
             for k in ('tol_m', 'tol_r', 'inf', 'con', 'infcon', 'rcon', 'acon')) + f" | {o['terms_m']} | {o['fm_m']} |")
L += ['', '## Gate (informative / contradicting mover px rise clearly at both gate windows; ring contradiction about the same)']
ok = True
for t, a, b in GATE:
    o = G[f'{t} {a}-{b}']
    for md in 'if':
        rise = o[md]['infcon'] >= max(1.25 * o['n']['infcon'], o['n']['infcon'] + 0.05)
        ring = o[md]['rcon'] <= max(1.2 * o['n']['rcon'], o['n']['rcon'] + 0.02)
        L.append(f"- {t} {a}-{b} mode {md}: mover inf|con {p(o['n']['infcon'])} -> {p(o[md]['infcon'])} % ({'RISE' if rise else 'no clear rise'}), "
                 f"ring con {p(o['n']['rcon'])} -> {p(o[md]['rcon'])} % ({'ok' if ring else 'RISES'})")
        G.setdefault('gate', {})[f'{t} {a}-{b} {md}'] = bool(rise and ring)
for md in 'if':
    G.setdefault('gate_mode', {})[md] = all(G['gate'][f'{t} {a}-{b} {md}'] for t, a, b in GATE)
L.append(f"- verdict: img {'PASS' if G['gate_mode']['i'] else 'FAIL'}, fit2 {'PASS' if G['gate_mode']['f'] else 'FAIL'}")
open(f'{D}/res/phase1.md', 'w').write('\n'.join(L) + '\n'); json.dump(G, open(f'{D}/res/phase1_gate.json', 'w'), indent=1)
print('\n'.join(L))
