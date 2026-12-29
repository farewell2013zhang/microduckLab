"""Calibration (truth used, declared): how likely an outline piece of SAM 2's OWN mask (its colour x depth part,
connected, on the outline, not the largest) is object, by its size relative to the mask. Unbiased: each such
piece is judged against the rest of SAM 2's mask, independent of other decisions. CAL lines with sam=1 from
complete_v3.py --calib --shrink-record. Same bins and Jeffreys counts as prior_size.py.

  python debug/design_033/sam_prior.py debug/design_033/calib_sam.txt
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
rows = [l.split() for l in open(sys.argv[1]) if l.startswith('CAL') and ' sam=1 ' in l]
cache = {}


def msize(w, k):
    if w not in cache:
        cache[w] = np.load(ROOT / f'debug/design_031/sam2_{w}.npz')['masks'].sum((1, 2))
    return cache[w][k]


x = np.array([np.log(int(r[3]) / msize(r[1], int(r[2]))) for r in rows])
y = np.array([float(r[4]) > 0.5 for r in rows], float)
print(f'SAM 2 outline pieces {len(y)}, object {int(y.sum())}')
edges = [0, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 1e9]
tab = []
for lo, hi in zip(edges[:-1], edges[1:]):
    m = (np.exp(x) >= lo) & (np.exp(x) < hi)
    if not m.any():
        continue
    r = (y[m].sum() + 0.5) / (m.sum() + 1)
    print(f'ratio {lo:>6}-{hi:<6} pieces {m.sum():5d} object {int(y[m].sum()):5d} rate {r:.4f}')
    tab.append((round(float(np.median(x[m])), 3), round(float(r), 5)))
print('SAM_PRIOR_TABLE =', tab)
