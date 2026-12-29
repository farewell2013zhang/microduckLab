"""Calibration (truth used, declared): SAM 2 as one cue (034). P(share of the judged surface inside SAM 2's mask, in
bins: 0 | (0, 1/2) | [1/2, 1) | 1  given object or not, thickness bin). Jeffreys per bin.
--init: from a run of the old units (no sin=): SAM 2 pieces count as share 1, others 0, and the two partial bins
(not seen then) get the same value for object and not object (no information) -- first pass only.

  python debug/design_033/sam_table.py calib_file [more] [--init]
"""
import re
import sys

import numpy as np

TH = (2.5, 6.5)
INIT = '--init' in sys.argv
cnt = {}
for f in [a for a in sys.argv[1:] if not a.startswith('--')]:
    for l in open(f):
        if not l.startswith('CAL'):
            continue
        obj = int(float(l.split()[4]) > 0.5)
        th = float(re.search(r' th=([-+.\d]+)', l).group(1))
        m = re.search(r' sin=([-+]?[\d.]+)', l)
        if INIT:
            s = 1.0 if ' sam=1 ' in l else 0.0
        elif m:
            s = float(m.group(1))
        else:
            continue
        sb = 0 if s <= 0 else 3 if s >= 1 else 1 if s < 0.5 else 2
        c = cnt.setdefault((obj, sum(th >= x for x in TH)), np.zeros(4))
        c[sb] += 1
tab = {}
for obj in (1, 0):
    for tb in range(len(TH) + 1):
        c = cnt.get((obj, tb), np.zeros(4))
        p = (c + 0.5) / (c.sum() + 2.0)
        if INIT:
            p[1] = p[2] = 0.01
            p[[0, 3]] *= 0.98 / p[[0, 3]].sum()
        tab[(obj, tb)] = [round(float(x), 5) for x in p]
        print(f'{"object" if obj else "not   "} th bin {tb}: n {int(c.sum()):6d} counts {c.astype(int).tolist()} P {tab[(obj, tb)]}')
print('SAM_TABLE =', tab)
