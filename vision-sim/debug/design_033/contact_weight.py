"""Calibration (truth used, declared): of the pieces that lie on the floor (truth: >50% floor, <50% target),
what share read depth-continuous with the object (contact line) rather than on the floor plane? EM on the
two per-piece depth log-likelihoods recorded by complete_v3.py --calib (dO = continuity with the object,
dSp = on the floor plane). Prints W_CONTACT.

  python debug/design_033/contact_weight.py debug/design_033/calib_contact.txt
"""
import re
import sys

import numpy as np

lc, lp = [], []
for l in open(sys.argv[1]):
    if not l.startswith('CAL'):
        continue
    f = l.split()
    true_share, floor_share = float(f[4]), float(f[5])
    if true_share >= 0.5 or floor_share <= 0.5:
        continue
    a = re.search(r'dO=([-+.\d]+)', l)
    b = re.search(r'dSp=([-+.\d]+)', l)
    if a and b:
        lc.append(float(a.group(1)))
        lp.append(float(b.group(1)))
lc, lp = np.array(lc), np.array(lp)
w = 0.5
for _ in range(200):
    r = 1 / (1 + np.exp(np.log(1 - w) + lp - np.log(w) - lc))
    w = float(r.mean())
print(f'floor pieces {len(lc)}; W_CONTACT = {w:.4f}; share read better by continuity {np.mean(lc > lp):.3f}')
