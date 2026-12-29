"""Calibration (truth used, declared): how often a judged piece was MOSTLY (> half of its pixels, each followed
back by its own flow) inside our previous frame's result, for object pieces (>50 % target) and the others.
CAL lines (with T=) from complete_v3.py --calib --no-temporal on full runs (consecutive frames).

  python debug/design_033/temporal_rates.py debug/design_033/calib_temporal.txt
"""
import re
import sys

import numpy as np

rows = []
for l in open(sys.argv[1]):
    if not l.startswith('CAL') or ((' sam=1 ' in l) != ('--sam' in sys.argv)):
        continue
    m = re.search(r' T=([-+.\dnaif]+)', l)
    th = re.search(r' th=([-+.\d]+)', l)
    if not m or not th or not np.isfinite(float(m.group(1))):
        continue
    rows.append((float(l.split()[4]) > 0.5, float(m.group(1)) > 0.5, float(th.group(1))))
r = np.array(rows, float)
# the same thickness split as the depth tables (depth_eps.py): slivers under 2.5 px lie at the outline's own
# uncertainty; thicker pieces do not
tab = []
for lo, hi in [(0, 2.5), (2.5, 6.5), (6.5, 1e9)]:
    s_ = (r[:, 2] >= lo) & (r[:, 2] < hi)
    o, n = s_ & (r[:, 0] == 1), s_ & (r[:, 0] == 0)
    pO = (r[o, 1].sum() + 0.5) / (o.sum() + 1)
    pN = (r[n, 1].sum() + 0.5) / (n.sum() + 1)
    print(f'thickness {lo}-{hi}: object pieces {o.sum()}, mostly in previous result {int(r[o, 1].sum())}; others {n.sum()}: {int(r[n, 1].sum())}')
    tab.append((hi, round(float(pO), 4), round(float(pN), 4)))
print('TEMPORAL_TABLE =', tab, '  # (thickness upper bound, P(mostly in previous | object), same | not object)')
