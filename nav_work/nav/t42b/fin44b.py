"""t42b/fin44b.py ARM BASE: paired seed bootstrap (95 %, 10000 resamples, mean of per-seed differences ARM - BASE) of
kept3 / fk (fair keep) / awt (AW per tracked) / vw from seg44/res/rescore44_ARM.json, for truths old / oldL / mask / maskL.
Rule (user 2026-12-18): fk under mask CI lower > -5 AND awt under maskL CI upper < 0 (+ falls/pen from finl40)."""
import sys, json, numpy as np
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
A, B = sys.argv[1], sys.argv[2]
JA = json.load(open(f'{N}/seg44/res/rescore44_{A}.json')); JB = json.load(open(f'{N}/seg44/res/rescore44_{B}.json'))
seeds = sorted({k.split('_s')[-1] for k in JA} & {k.split('_s')[-1] for k in JB})
rng = np.random.default_rng(0); idx = rng.integers(0, len(seeds), (10000, len(seeds)))
print(f'{A} vs {B}: {len(seeds)} paired seeds')
print('| truth | metric | arm | base | diff | 95% CI |'); print('|---|---|---|---|---|---|')
for tr in ('old', 'oldL', 'mask', 'maskL'):
    for m in ('kept3', 'fk', 'awt', 'vw'):
        a = np.array([JA[f'{A}_l_s{s}'][tr][m] for s in seeds], float); b = np.array([JB[f'{B}_l_s{s}'][tr][m] for s in seeds], float)
        ok = np.isfinite(a) & np.isfinite(b); d = (a - b)[ok]; bs = d[idx[:, :len(d)] % len(d)].mean(1)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        print(f'| {tr} | {m} | {np.nanmean(a):.1f} | {np.nanmean(b):.1f} | {d.mean():+.1f} | [{lo:+.1f}, {hi:+.1f}] |')
