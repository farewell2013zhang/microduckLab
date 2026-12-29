"""t11/boot_11.py SEEDS BASE ARM [EXCL]: design 055 T11 - pooled visible-wrong (frames) BASE vs ARM over seeds (t11/why_13l_live.json),
seed-level bootstrap (resample seeds with replacement, pooled frames per arm, 10000 draws) for each arm and the paired
difference ARM - BASE; EXCL = comma list of seeds left out (stall outliers) for a second pass. Also slide frames."""
import sys, json, numpy as np
W = json.load(open('/Users/samsung-pc/MicroduckLab/nav_work/nav/t13a/why_13l_live.json'))
S0 = [int(x) for x in sys.argv[1].split(',')]; A0, A1 = sys.argv[2], sys.argv[3]
EX = [int(x) for x in sys.argv[4].split(',')] if len(sys.argv) > 4 and sys.argv[4] else []


def run(S, title):
    print(f'== {title}: seeds {S}')
    tv = {a: np.array([W[f'{a}_l_s{s}']['base']['tv'] for s in S]) for a in (A0, A1)}
    vw = {a: np.array([W[f'{a}_l_s{s}']['base']['vw'] for s in S]) for a in (A0, A1)}
    sl = {a: np.array([sum(x['nvw'] for x in W[f'{a}_l_s{s}']['segs'] if x['ty'] == 'slide') for s in S]) for a in (A0, A1)}
    for i, s in enumerate(S):
        print(f's{s}: {A0} {vw[A0][i]}/{tv[A0][i]} = {100*vw[A0][i]/max(tv[A0][i],1):.1f}% (slide {sl[A0][i]})   {A1} {vw[A1][i]}/{tv[A1][i]} = {100*vw[A1][i]/max(tv[A1][i],1):.1f}% (slide {sl[A1][i]})')
    rng = np.random.default_rng(0); B = rng.integers(0, len(S), (10000, len(S)))
    p = {a: 100 * vw[a][B].sum(1) / np.maximum(tv[a][B].sum(1), 1) for a in vw}
    d = p[A1] - p[A0]
    for a in p:
        print(f'{a}: pooled {100*vw[a].sum()/tv[a].sum():.1f}% ({vw[a].sum()}/{tv[a].sum()}), 95% CI {np.percentile(p[a],2.5):.1f}-{np.percentile(p[a],97.5):.1f}; slide {sl[a].sum()} frames = {100*sl[a].sum()/max(vw[a].sum(),1):.0f}% of vw, {100*sl[a].sum()/tv[a].sum():.1f}% of tracked-visible')
    print(f'diff {A1}-{A0} {100*vw[A1].sum()/tv[A1].sum()-100*vw[A0].sum()/tv[A0].sum():+.1f} pts, 95% CI {np.percentile(d,2.5):+.1f} to {np.percentile(d,97.5):+.1f}, P(diff<0) {np.mean(d<0):.3f}')
    pr = [100*vw[A1][i]/max(tv[A1][i],1) - 100*vw[A0][i]/max(tv[A0][i],1) for i in range(len(S))]
    print('per-seed diff', ' '.join(f'{x:+.1f}' for x in pr), f' lower in {sum(x<0 for x in pr)}/{len(S)}')


run(S0, 'all')
if EX: run([s for s in S0 if s not in EX], f'without {EX}')
