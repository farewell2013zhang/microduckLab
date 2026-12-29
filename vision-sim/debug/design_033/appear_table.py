"""Calibration (truth used, declared): P(share of chromaticity-changed pixels | object or not, sam, history cell),
the appearance-change node of the causal tree (033g). Bins of the share: [0, .25), [.25, .5), [.5, .75), [.75, 1].
Object piece = more than half of its pixels target. Jeffreys per bin: (k + 1/2) / (n + 4/2).

  python debug/design_033/appear_table.py debug/design_033/calib_hist2.txt [more files]
"""
import re
import sys

import numpy as np

BINS = (0.25, 0.5, 0.75)
cnt = {}
for f in sys.argv[1:]:
    for l in open(f):
        if not l.startswith('CAL'):
            continue
        fc = re.search(r' fc=([-+.\d]+)', l)
        a = re.search(r' hA=([-+.\dnaif]+)', l)
        b = re.search(r' hB=([-+.\dnaif]+)', l)
        if not (fc and a and b) or not (np.isfinite(float(a.group(1))) and np.isfinite(float(b.group(1)))):
            continue
        si = re.search(r' sin=([-+]?[\d.]+)', l)  # 034: SAM key = most of the surface inside the mask
        samk = int(float(si.group(1)) >= 0.5) if si else int(' sam=1 ' in l)
        key = (int(float(l.split()[4]) > 0.5), samk, int(float(a.group(1)) > 0.5), int(float(b.group(1)) > 0.5))
        c = cnt.setdefault(key, np.zeros(len(BINS) + 1))
        c[sum(float(fc.group(1)) >= x for x in BINS)] += 1
tab = {}
for obj in (1, 0):
    for sam in (0, 1):
        for a in (0, 1):
            for b in (0, 1):
                c = cnt.get((obj, sam, a, b), np.zeros(len(BINS) + 1))
                p = (c + 0.5) / (c.sum() + 0.5 * len(c))
                tab[(obj, sam, a, b)] = [round(float(x), 5) for x in p]
                print(f'{"object" if obj else "not   "} sam={sam} A{a}B{b}: n {int(c.sum()):6d}  counts {c.astype(int).tolist()}  P {tab[(obj, sam, a, b)]}')
print('APPEAR_TABLE =', tab)
