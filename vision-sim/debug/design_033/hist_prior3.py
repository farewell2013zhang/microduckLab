"""Calibration (truth used, declared): P(object | history) with history in three levels per source (034):
< 0.1 sure not, 0.1-0.9 unsure, > 0.9 sure (hA: the object's motion, hB: own flow), per thickness bin; no SAM 2
key (SAM 2 is its own cue now). 'none': no previous frame. Jeffreys (k + 1/2) / (n + 1).

  python debug/design_033/hist_prior3.py calib_file [more]
"""
import re
import sys

import numpy as np

TH = (2.5, 6.5)


def level(p):
    return 0 if p < 0.1 else 2 if p > 0.9 else 1


cnt = {}
for f in sys.argv[1:]:
    for l in open(f):
        if not l.startswith('CAL'):
            continue
        obj = float(l.split()[4]) > 0.5
        th = float(re.search(r' th=([-+.\d]+)', l).group(1))
        a = re.search(r' hA=([-+]?[\d.]+|[-+]?nan)', l)
        b = re.search(r' hB=([-+]?[\d.]+|[-+]?nan)', l)
        if a and b and np.isfinite(float(a.group(1))) and np.isfinite(float(b.group(1))):
            key = (sum(th >= x for x in TH), level(float(a.group(1))), level(float(b.group(1))))
        else:
            key = 'none'
        c = cnt.setdefault(key, [0, 0])
        c[0] += obj
        c[1] += 1
tab = {}
for key in sorted(cnt, key=str):
    k_, n_ = cnt[key]
    tab[key] = round((k_ + 0.5) / (n_ + 1), 5)
    print(f'{str(key):12s} pieces {n_:6d} object {k_:6d}  P(object) {tab[key]:.4f}')
tab.setdefault('none', 0.5)
for tb in range(len(TH) + 1):
    for a in range(3):
        for b in range(3):
            tab.setdefault((tb, a, b), 0.5)
print('HIST3_TABLE =', tab)
