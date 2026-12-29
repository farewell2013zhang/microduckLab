"""Calibration (truth used, declared): how likely a judged piece is object, as a function of its size
relative to SAM 2's mask. Logistic fit of 'piece is >50% true' on log(n / |mask|) over the pieces in
calib_pieces.txt (10 runs). Prints the coefficients used by complete_v3.py and the fit per bin.

  python debug/design_033/prior_size.py
"""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
rows = [l.split() for l in open(ROOT / 'debug/design_033/calib_pieces.txt') if l.startswith('CAL')]
cache = {}


def msize(w, k):
    if w not in cache:
        cache[w] = np.load(ROOT / f'debug/design_031/sam2_{w}.npz')['masks'].sum((1, 2))
    return cache[w][k]


x = np.array([np.log(int(r[3]) / msize(r[1], int(r[2]))) for r in rows])
y = np.array([float(r[4]) > 0.5 for r in rows], float)
X = np.stack([np.ones_like(x), x], 1)
w = np.zeros(2)
for _ in range(50):  # Newton (IRLS)
    p = 1 / (1 + np.exp(-X @ w))
    H = X.T @ (X * (p * (1 - p))[:, None]) + 1e-6 * np.eye(2)
    w += np.linalg.solve(H, X.T @ (y - p))
print(f'PRIOR_SIZE = ({w[0]:.4f}, {w[1]:.4f})   # logit P(O) = a + b log(n/|mask|)')
p = 1 / (1 + np.exp(-X @ w))
for lo, hi in [(0, 0.003), (0.003, 0.01), (0.01, 0.03), (0.03, 0.1), (0.1, 0.3), (0.3, 1), (1, 3), (3, 1e9)]:
    m = (np.exp(x) >= lo) & (np.exp(x) < hi)
    print(f'ratio {lo:>6}-{hi:<9} pieces {m.sum():5d} observed {y[m].mean():.4f} fitted {p[m].mean():.4f}')

# the table used instead (the logistic is off in the tails): observed rate per bin, Jeffreys (k+1/2)/(n+1),
# at the bin's geometric centre (the first bin's centre at its median ratio); log-prior interpolated in log ratio
edges = [0, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 1e9]
tab = []
for lo, hi in zip(edges[:-1], edges[1:]):
    m = (np.exp(x) >= lo) & (np.exp(x) < hi)
    c = float(np.median(x[m])) if lo == 0 or hi == 1e9 else 0.5 * (np.log(lo) + np.log(hi))
    tab.append((round(c, 3), round(float((y[m].sum() + 0.5) / (m.sum() + 1)), 5)))
print('PRIOR_TABLE =', tab)
