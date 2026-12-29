"""Calibration (truth used, declared): how likely an enclosed hole of the (grown) mask is object, and how that
depends on the hole's size relative to the mask. CAL lines from complete_v3.py --calib with hole=1.

  python debug/design_033/hole_prior.py debug/design_033/calib_eps.txt
"""
import sys

import numpy as np

n, y = [], []
for l in open(sys.argv[1]):
    if l.startswith('CAL') and ' hole=1 ' in l:
        f = l.split()
        n.append(int(f[3]))
        y.append(float(f[4]) > 0.5)
n, y = np.array(n), np.array(y, float)
print(f'holes {len(n)}, object {int(y.sum())}, rate (Jeffreys) {(y.sum() + 0.5) / (len(n) + 1):.4f}')
for lo, hi in [(1, 3), (3, 10), (10, 30), (30, 100), (100, 1e9)]:
    m = (n >= lo) & (n < hi)
    if m.any():
        print(f'  size {lo}-{hi}: holes {m.sum()}, object {int(y[m].sum())}, rate {(y[m].sum() + 0.5) / (m.sum() + 1):.4f}')
