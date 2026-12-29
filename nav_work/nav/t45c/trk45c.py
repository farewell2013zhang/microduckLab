"""t45c/trk45c.py W (from t45b/trk45b.py; + T45b column, still shares): (1) tracker level vs c3m3 on the c3m3 births (births45b.py lists, verdicts out/bv45b_SET.json) for the new test
(COMB, window W = G5 | G10), E4 and R4: tracker45b.summarize (standing births only = as now) + ceiling 'robot stops for every birth'
(T42-style: every non-standing birth gets the verdict rates of the standing births of the same label, expected-value drop model) +
oracle rows; depth split of births. (2) look-test level on vision-sim standing lock frames (out/sim45b_DOM.npz): move % right / wrong
per domain and pooled, by foot depth. Writes res/trk45b.md, prints the summary lines."""
import sys, os, json, numpy as np
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; sys.path.insert(0, f'{N}/t45b')
import tracker45b as TK
W = sys.argv[1] if len(sys.argv) > 1 else 'G10'
SETS = ['twin_new', 'twin_old', 'sim_photo', 'sim_simreal', 'sim_simrec', 'sim_style', 'sim_t13c', 'sim_long']
DOMS = ['photo', 'simreal', 'simrec', 'style', 't13c', 'long']
def dbin(z): return 'n/a' if z is None or z != z else ('<0.6' if z < 0.6 else ('0.6-1.5' if z < 1.5 else ('1.5-3' if z < 3 else '>3')))
BINS = ['<0.6', '0.6-1.5', '1.5-3', '>3', 'n/a']
out = [f'# T45c tracker level vs c3m3 and sim look level (new = COMB {W})\n']


def expected(births, V, recs, rates):
    """pooled + rec-mean change when standing births use V and non-standing births are dropped with probability rates[label]"""
    D = {s: dict(k3on=0., fkon=0., fk2on=0., trk=0., aw=0.) for s in recs}
    for b in births:
        if b['seq'] not in D or b['label'] not in ('right', 'wrong'): continue
        w = (1.0 if V.get(b['key']) == 'rej' else 0.0) if b['standing'] else rates[b['label']]
        d = D[b['seq']]; d['k3on'] += w * b['n_k3_on']; d['fkon'] += w * b['n_fk_on']; d['fk2on'] += w * b['n_fk2_on']; d['trk'] += w * b['n_trk']; d['aw'] += w * b['n_aw']
    keys = list(recs); sr = {k: sum(recs[s][k] for s in keys) for k in ('k3', 'k3on', 'fk', 'fkon', 'fk2', 'fk2on', 'trk', 'aw')}
    sd = {k: sum(D[s][k] for s in keys) for k in ('k3on', 'fkon', 'fk2on', 'trk', 'aw')}
    pb, pa = TK._metrics(sr), TK._metrics(sr, sd); res = {}
    for m in ('fk', 'aw'):
        dd = np.array([TK._metrics(recs[s], D[s])[m] - TK._metrics(recs[s])[m] for s in keys], float); dd = dd[~np.isnan(dd)]
        res[m] = (float(dd.mean()) if len(dd) else np.nan, pa[m] - pb[m])
    return res


out.append('## (1) tracker level: standing births tested (as now) and the stop-for-every-birth ceiling\n')
out.append('| set | test | births R/W | standing tested R/W | wrong rejected % | right rejected % | right unk % | fk change rec-mean / pooled | AW/trk change rec-mean / pooled | CEIL all births: fk | CEIL AW/trk |\n|---|---|---|---|---|---|---|---|---|---|---|')
BYD = {}
for SET in SETS:
    f = f'{N}/t45c/out/bv45c_{SET}.json'
    if not os.path.exists(f): continue
    BL, RC = TK.load(SET); BV = json.load(open(f))
    for tn in ('new', 'E4', 'R4', 'T45b', 'oracle'):
        V = {}
        for b in BL:
            r = BV.get(b['key'])
            if r is None: continue
            v = r[W]['comb'] if tn == 'new' else r['T45b'] if tn == 'T45b' else (('rej' if b['label'] == 'wrong' else 'ok') if tn == 'oracle' else r[tn])
            V[b['key']] = 'none' if v == 'timeout' else v
        s = TK.summarize(BL, V, RC, f'{SET} {tn}', quiet=True)
        St = [b for b in BL if b['key'] in BV]
        rates = {}
        for lab in ('right', 'wrong'):
            L = [b for b in St if b['label'] == lab]; rates[lab] = sum(V[b['key']] == 'rej' for b in L) / max(len(L), 1)
        ce = expected(BL, V, RC, rates)
        nR = sum(b['label'] == 'right' for b in St); nW = sum(b['label'] == 'wrong' for b in St)
        out.append(f"| {SET} | {tn} | {s['n_right']}/{s['n_wrong']} | {nR}/{nW} | {100 * rates['wrong']:.1f} | {100 * rates['right']:.1f} | "
                   f"{100 * sum(V[b['key']] == 'unk' for b in St if b['label'] == 'right') / max(nR, 1):.1f} | "
                   f"{s['fk']['rec_mean']:+.2f} / {s['fk']['pooled_diff']:+.2f} | {s['aw']['rec_mean']:+.2f} / {s['aw']['pooled_diff']:+.2f} | "
                   f"{ce['fk'][0]:+.2f} / {ce['fk'][1]:+.2f} | {ce['aw'][0]:+.2f} / {ce['aw'][1]:+.2f} |")
        if tn != 'oracle':
            for b in St:
                k = (SET.startswith('twin'), tn, b['label'], dbin(BV[b['key']].get('dep'))); BYD.setdefault(k, []).append(V[b['key']])
    ms = [r['ms'] for r in BV.values() if r.get('ms')]
    if ms: out.append(f"| {SET} | ms/frame new (median) {np.median(ms):.1f} | | | | | | | | | |")
out.append('\nfk = fair keep (fair36 fk), AW/trk = wrong-tracked share of tracked frames; changes in points vs c3m3 (drop-only model, no relock). '
           'CEIL = robot stops for every birth: non-standing births get the standing verdict rates of the same label (stop time not modelled).\n')
out.append('\n### births by foot depth: rejected (still) % / move % / n (standing tested)\n\n| domain | test | label | ' + ' | '.join(BINS) + ' |\n|---|---|---|' + '---|' * len(BINS))
for tw in (True, False):
    for tn in ('new', 'E4', 'R4', 'T45b'):
        for lab in ('right', 'wrong'):
            cells = []
            for bn in BINS:
                v = BYD.get((tw, tn, lab, bn), [])
                cells.append(f"{100 * v.count('rej') / len(v):.0f} / {100 * v.count('ok') / len(v):.0f} / {len(v)}" if v else '-')
            out.append(f"| {'twin' if tw else 'sim'} | {tn} | {lab} | " + ' | '.join(cells) + ' |')

out.append(f'\n## (2) vision-sim standing lock frames: move % (right higher = better, wrong lower = better)\n')
out.append('| domain | right n | new COMB G5 | new COMB G10 | new LOOK G10 | new TILE G10 | E4 | R4 | T45b | still% new G5 / E4 | wrong n | new COMB G5 | new COMB G10 | new LOOK G10 | new TILE G10 | E4 | R4 | T45b | still% new G5 / E4 |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|')
ALL = []
for d in DOMS:
    f = f'{N}/t45c/out/sim45c_{d}.npz'
    if not os.path.exists(f): continue
    X = np.load(f)['X']
    if len(X): ALL.append(np.c_[X, np.full(len(X), DOMS.index(d))])
def row(nm, X):
    cells = []
    for c in (1, 0):
        s = X[:, 2] == c; n = int(s.sum())
        cells.append(f"{n} | " + ' | '.join(f"{100 * (X[s, col] == 1).mean():.1f}" if n else '-' for col in (6, 9, 7, 8, 10, 11, 13)) + (f" | {100 * (X[s, 6] == 2).mean():.1f} / {100 * (X[s, 10] == 2).mean():.1f}" if n else ' | -'))
    return f"| {nm} | " + ' | '.join(cells) + ' |'
for X in ALL: out.append(row(DOMS[int(X[0, -1])], X))
if ALL:
    XA = np.concatenate(ALL); out.append(row('POOLED', XA))
    cw = 6 if W == 'G5' else 9
    pr = lambda c, col: 100 * (XA[XA[:, 2] == c, col] == 1).mean()
    out.append(f"\nrule 5 (pooled, new COMB {W}): right move {pr(1, cw):.1f} vs E4 {pr(1, 10):.1f}; wrong move {pr(0, cw):.1f} vs E4 {pr(0, 10):.1f} -> "
               f"{'MET' if pr(1, cw) >= pr(1, 10) and pr(0, cw) <= pr(0, 10) else 'NOT met'}")
    out.append('\n### sim by foot depth: move % right / wrong (n); still % new / E4\n\n| depth | new right | E4 right | R4 right | T45b right | new wrong | E4 wrong | R4 wrong | T45b wrong | still right new/E4 | still wrong new/E4 |\n|---|---|---|---|---|---|---|---|---|---|---|')
    for bn in BINS:
        s = np.array([dbin(z) == bn for z in XA[:, 3]])
        f_ = lambda c, col: (lambda m: f"{100 * (XA[m, col] == 1).mean():.0f} ({int(m.sum())})" if m.sum() else '-')(s & (XA[:, 2] == c))
        g_ = lambda c, col: (lambda m: f"{100 * (XA[m, col] == 2).mean():.0f}" if m.sum() else '-')(s & (XA[:, 2] == c))
        out.append(f"| {bn} | {f_(1, cw)} | {f_(1, 10)} | {f_(1, 11)} | {f_(1, (13 if cw == 6 else 14))} | {f_(0, cw)} | {f_(0, 10)} | {f_(0, 11)} | {f_(0, (13 if cw == 6 else 14))} | {g_(1, cw)}/{g_(1, 10)} | {g_(0, cw)}/{g_(0, 10)} |")
    ms = XA[:, 12]; ms = ms[~np.isnan(ms)]
    if len(ms): out.append(f'\nsim ms/frame new (median / p90): {np.median(ms):.1f} / {np.percentile(ms, 90):.1f}')
open(f'{N}/t45c/res/trk45c.md', 'w').write('\n'.join(out) + '\n')
print('\n'.join(l for l in out if l.startswith('| twin') or l.startswith('| POOLED') or l.startswith('rule 5') or l.startswith('| sim_long')))
