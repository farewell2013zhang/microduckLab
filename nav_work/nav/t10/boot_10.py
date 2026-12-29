"""t10/boot_10.py SEEDS: design 055 T10 - pooled visible-wrong (frames) t9b vs t9f1 over seeds, with a seed-level bootstrap
(resample seeds with replacement, pooled frames per arm, 10000 draws) for each arm and the paired difference f1 - base."""
import sys, json, numpy as np
W = json.load(open('/Users/samsung-pc/MicroduckLab/nav_work/nav/t9/why_9_live.json'))
S = [int(x) for x in sys.argv[1].split(',')]
tv = {a: np.array([W[f'{a}_l_s{s}']['base']['tv'] for s in S]) for a in ('t9b', 't9f1')}
vw = {a: np.array([W[f'{a}_l_s{s}']['base']['vw'] for s in S]) for a in ('t9b', 't9f1')}
for s, i in zip(S, range(len(S))):
    print(f's{s}: base {vw["t9b"][i]}/{tv["t9b"][i]} = {100*vw["t9b"][i]/max(tv["t9b"][i],1):.1f}%   f1 {vw["t9f1"][i]}/{tv["t9f1"][i]} = {100*vw["t9f1"][i]/max(tv["t9f1"][i],1):.1f}%')
rng = np.random.default_rng(0); B = rng.integers(0, len(S), (10000, len(S)))
p = {a: 100 * vw[a][B].sum(1) / np.maximum(tv[a][B].sum(1), 1) for a in vw}
d = p['t9f1'] - p['t9b']
for a in p: print(f'{a}: pooled {100*vw[a].sum()/tv[a].sum():.1f}% ({vw[a].sum()}/{tv[a].sum()}), 95% CI {np.percentile(p[a],2.5):.1f}-{np.percentile(p[a],97.5):.1f}')
print(f'diff f1-base {100*vw["t9f1"].sum()/tv["t9f1"].sum()-100*vw["t9b"].sum()/tv["t9b"].sum():+.1f} pts, 95% CI {np.percentile(d,2.5):+.1f} to {np.percentile(d,97.5):+.1f}, P(diff<0) {np.mean(d<0):.3f}')
pr = [100*vw['t9f1'][i]/max(tv['t9f1'][i],1) - 100*vw['t9b'][i]/max(tv['t9b'][i],1) for i in range(len(S))]
print('per-seed diff', ' '.join(f'{x:+.1f}' for x in pr), f' lower in {sum(x<0 for x in pr)}/{len(S)}')
