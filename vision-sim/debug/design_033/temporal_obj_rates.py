"""Calibration (truth used, declared), baseline fix for wood_fast s302 f68 (034): the temporal cue with each piece
followed back by the OBJECT's motion (hA > 1/2: mostly object in our previous result there), not by its own flow.
Rates P(hA > 1/2 | object), P(hA > 1/2 | not object) per thickness bin, SAM 2 pieces apart, from a full run of the
baseline system that recorded hA (calib_hist1b.txt).

  python debug/design_033/temporal_obj_rates.py debug/design_033/calib_hist1b.txt
"""
import re
import sys

import numpy as np

rows = {0: [], 1: []}
for l in open(sys.argv[1]):
    if not l.startswith('CAL'):
        continue
    a = re.search(r' hA=([-+]?[\d.]+)', l)
    if not a:
        continue
    th = float(re.search(r' th=([-+.\d]+)', l).group(1))
    rows[int(' sam=1 ' in l)].append((float(l.split()[4]) > 0.5, float(a.group(1)) > 0.5, th))
for sam in (0, 1):
    r = np.array(rows[sam], float)
    tab = []
    for lo, hi in [(0, 2.5), (2.5, 6.5), (6.5, 1e9)]:
        s_ = (r[:, 2] >= lo) & (r[:, 2] < hi)
        o, n = s_ & (r[:, 0] == 1), s_ & (r[:, 0] == 0)
        pO = (r[o, 1].sum() + .5) / (o.sum() + 1)
        pN = (r[n, 1].sum() + .5) / (n.sum() + 1)
        print(f'sam={sam} th {lo}-{hi}: object {int(o.sum())} (hA>1/2: {int(r[o, 1].sum())}), not {int(n.sum())} (hA>1/2: {int(r[n, 1].sum())})')
        tab.append((hi, round(float(pO), 4), round(float(pN), 4)))
    print(('TEMPORAL_OBJ_TABLE_SAM' if sam else 'TEMPORAL_OBJ_TABLE') + ' =', tab)
