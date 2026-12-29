"""How big is the 'new face' problem (033g, step 1)? Truth used for evaluation only, declared.

For every judged piece with a previous frame: is it object (> 1/2 target), floor (> 1/2 of its pixels on the
floor's geometry) or other; its history cell (hA > 1/2, hB > 1/2). Prints counts and pixel totals per cell, and the
object pieces with both low by size and by whether the current system joined them.

  python debug/design_033/hist_cells.py debug/design_033/calib_hist1.txt
"""
import re
import sys
from collections import defaultdict

import numpy as np

st = defaultdict(lambda: [0, 0])
obj_low = []
for l in open(sys.argv[1]):
    if not l.startswith('CAL'):
        continue
    f = l.split()
    n, tsh, fsh = int(f[3]), float(f[4]), float(f[5])
    LO, LS, LB = float(f[6]), float(f[7]), float(f[8])
    a = re.search(r' hA=([-+.\dnaif]+)', l)
    b = re.search(r' hB=([-+.\dnaif]+)', l)
    po = float(re.search(r' po=([-+.\de]+)', l).group(1))
    if not (a and b) or not np.isfinite(float(a.group(1))) or not np.isfinite(float(b.group(1))):
        cell = 'none'
    else:
        cell = f'A{int(float(a.group(1)) > .5)}B{int(float(b.group(1)) > .5)}'
    kind = 'object' if tsh > 0.5 else ('floor' if fsh > 0.5 else 'other')
    sam = 'sam' if ' sam=1 ' in l else 'out'
    st[(sam, cell, kind)][0] += 1
    st[(sam, cell, kind)][1] += n
    if kind == 'object' and cell == 'A0B0':
        obj_low.append((n, sam, f[1], int(f[2])))
for sam in ('out', 'sam'):
    print(f'--- {"pieces outside SAM 2 mask" if sam == "out" else "SAM 2 outline pieces"}')
    for cell in ('A1B1', 'A1B0', 'A0B1', 'A0B0', 'none'):
        print(f'  {cell}: ' + '  '.join(f'{k} {st[(sam, cell, k)][0]:6d} ({st[(sam, cell, k)][1]:8d} px)' for k in ('object', 'floor', 'other')))
o = np.array([x[0] for x in obj_low])
print(f'object pieces with both low: {len(o)}; sizes: <10 px {int((o < 10).sum())}, 10-100 {int(((o >= 10) & (o < 100)).sum())}, '
      f'100-1000 {int(((o >= 100) & (o < 1000)).sum())}, >=1000 {int((o >= 1000).sum())}')
for n, sam, w, k in sorted(obj_low, reverse=True)[:15]:
    print(f'   {n:6d} px  {sam}  {w} f{k}')
