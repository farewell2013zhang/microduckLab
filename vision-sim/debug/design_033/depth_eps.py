"""Calibration (truth used, declared): how often the depth network is off its model (> 3 spreads), as a
function of the piece's thickness. Pieces from complete_v3.py --calib (CAL lines with th, step, zf):
  object pieces (>50% target): off if the step to the object is > 3 s_c;
  floor pieces (>50% floor, <50% target): off if neither on the floor plane (|zf| > 3) nor continuous with the
  object at a contact (|step| > 3).
Prints the rate per thickness bin with a Jeffreys pseudo-count and the EPS_TABLE for complete_v3.py.

  python debug/design_033/depth_eps.py debug/design_033/calib_eps.txt
"""
import re
import sys

import numpy as np

rows = {'O': ([], []), 'S': ([], [])}
for l in open(sys.argv[1]):
    if not l.startswith('CAL'):
        continue
    f = l.split()
    tr, fl = float(f[4]), float(f[5])
    g = {k: float(v) for k, v in re.findall(r'(\w+)=([-+.\deinaf]+)', l)}
    if 'th' not in g:
        continue
    if tr > 0.5:
        rows['O'][0].append(g['th'])
        rows['O'][1].append(abs(g['step']) > 3)
    elif fl > 0.5 and np.isfinite(g.get('zf', np.nan)):
        rows['S'][0].append(g['th'])
        rows['S'][1].append(abs(g['zf']) > 3 and abs(g['step']) > 3)
# one table per model (the object's continuity, the floor's plane-or-contact): each model's own outlier rate.
# Bins of 2 px from 0.5 px; a bin with fewer than MIN_N pieces is merged with the next (MIN_N = 50: the rate's
# standard error then stays below ~0.07 at rates up to 0.5)
MIN_N = 50
edges = [0, 2.5, 4.5, 6.5, 9, 13, 20, 40, 1e9]
for name, (th, off) in rows.items():
    th, off = np.array(th), np.array(off, float)
    tab, lo = [], 0
    for hi in edges[1:]:
        m = (th >= lo) & (th < hi)
        if m.sum() < MIN_N and hi != edges[-1]:
            continue
        if m.sum() < MIN_N and tab:  # last bin too small: merge into the previous one
            lo = tab.pop()[2]
            m = (th >= lo) & (th < hi)
        r = (off[m].sum() + 0.5) / (m.sum() + 1)
        print(f'{name}: thickness {lo:>5}-{hi:<6} pieces {m.sum():6d} off {int(off[m].sum()):5d} rate {r:.4f}')
        tab.append((round(float(np.median(th[m])), 2), round(float(r), 4), lo))
        lo = hi
    print(f'EPS_TABLE_{name} =', [(a, b) for a, b, _ in tab])
