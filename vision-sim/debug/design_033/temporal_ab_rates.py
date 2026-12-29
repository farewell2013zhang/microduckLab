"""Calibration (truth used, declared), baseline temporal cue with BOTH back-trackings (034): each piece followed back
by the object's motion (hA) and by its own flow (hB); cell = (hA > 1/2, hB > 1/2). Neither source is always right:
own flow mixes two motions on a thin strip between them (wood_fast s302 f68), the object's motion misses a face that
turns or has parallax (pulsing s300 f109). P(cell | object), P(cell | not object) per thickness bin, SAM 2 pieces
apart, from calib_hist1b.txt (baseline decisions). Jeffreys over the 4 cells.

  python debug/design_033/temporal_ab_rates.py debug/design_033/calib_hist1b.txt
"""
import re
import sys

import numpy as np

TH = (2.5, 6.5)
cnt = {}
for l in open(sys.argv[1]):
    if not l.startswith('CAL'):
        continue
    a = re.search(r' hA=([-+]?[\d.]+)', l)
    b = re.search(r' hB=([-+]?[\d.]+)', l)
    if not (a and b):
        continue
    th = float(re.search(r' th=([-+.\d]+)', l).group(1))
    key = (int(float(l.split()[4]) > 0.5), int(' sam=1 ' in l), sum(th >= x for x in TH))
    c = cnt.setdefault(key, np.zeros(4))
    c[2 * int(float(a.group(1)) > 0.5) + int(float(b.group(1)) > 0.5)] += 1
tab = {}
for key in sorted(cnt):
    c = cnt[key]
    tab[key] = [round(float(x), 5) for x in (c + 0.5) / (c.sum() + 2)]
    print(f'{"object" if key[0] else "not   "} sam={key[1]} th bin {key[2]}: cells A0B0 A0B1 A1B0 A1B1 counts {c.astype(int).tolist()} P {tab[key]}')
for obj in (0, 1):
    for sam in (0, 1):
        for tb in range(3):
            tab.setdefault((obj, sam, tb), [0.25] * 4)
print('TEMPORAL_AB_TABLE =', tab)
