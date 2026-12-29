"""Calibration (truth used, declared): P(piece is object | its history), the prior of the causal tree (033g).

History of a piece = hA (mean previous probability of object where the OBJECT's motion puts its pixels in the
previous frame) and hB (the same where each pixel's own flow puts them), each split at 1/2; cells per SAM 2 piece
or not, and per thickness bin (flow and outlines are less sure on thin pieces). 'none': no previous frame.
Object piece = more than half of its pixels target. Jeffreys estimate (k + 1/2) / (n + 1).

  python debug/design_033/hist_prior.py debug/design_033/calib_hist1.txt [more files]
"""
import re
import sys

import numpy as np

TH = (2.5, 6.5)
cnt = {}
for f in sys.argv[1:]:
    for l in open(f):
        if not l.startswith('CAL'):
            continue
        obj = float(l.split()[4]) > 0.5
        sam = int(' sam=1 ' in l)
        th = float(re.search(r' th=([-+.\d]+)', l).group(1))
        a = re.search(r' hA=([-+.\dnaif]+)', l)
        b = re.search(r' hB=([-+.\dnaif]+)', l)
        if a and b and np.isfinite(float(a.group(1))) and np.isfinite(float(b.group(1))):
            key = (sam, sum(th >= x for x in TH), int(float(a.group(1)) > 0.5), int(float(b.group(1)) > 0.5))
        else:
            key = (sam, 'none')
        c = cnt.setdefault(key, [0, 0])
        c[0] += obj
        c[1] += 1
tab = {}
for key in sorted(cnt, key=str):
    k_, n_ = cnt[key]
    tab[key] = round((k_ + 0.5) / (n_ + 1), 5)
    print(f'{str(key):22s} pieces {n_:6d} object {k_:6d}  P(object) {tab[key]:.4f}')
# every cell the run-time lookup can ask for gets a value: an unseen cell is Jeffreys on nothing (1/2)
for sam in (0, 1):
    tab.setdefault((sam, 'none'), 0.5)
    for tb in range(len(TH) + 1):
        for a in (0, 1):
            for b in (0, 1):
                tab.setdefault((sam, tb, a, b), 0.5)
print('HIST_TABLE =', tab)
