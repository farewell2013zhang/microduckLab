"""t80/cv80.py PKL x0 y0 x1 y1: recompute bnd80.edges with DBG on the dumped Lab; list candidate curves touching the window."""
import sys, pickle, numpy as np
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t80'); import bnd80 as BN
d = pickle.load(open(sys.argv[1], 'rb')); x0, y0, x1, y1 = map(int, sys.argv[2:6])
BN.P['DBG'] = 1; Ed = BN.edges(d['Lab'], None)
for r in Ed['DBG']:
    m = (r['xs'] >= x0) & (r['xs'] < x1) & (r['ys'] >= y0) & (r['ys'] < y1)
    if m.any():
        kept = Ed['Ev'][r['ys'], r['xs']].mean()
        print(f"{r['kind']} n={len(r['xs'])} x{r['xs'].min()}-{r['xs'].max()} y{r['ys'].min()}-{r['ys'].max()} m1={r['m1']:.2f} m2={r['m2'] if r['m2'] is None else round(r['m2'],2)} leff={r['leff']:.1f} sig={r['sig']:.2f} okm={r['okm']} c2ok={r['c2ok']} kept={kept:.2f}")
