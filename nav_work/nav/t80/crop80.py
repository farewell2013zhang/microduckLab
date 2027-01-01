"""t80/crop80.py PKL x0 y0 x1 y1 Z OUT.png: zoomed crop panels (original | kept curves Ev (red) + completions (cyan) + short/SH | region boundaries)."""
import sys, pickle, numpy as np, cv2
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t80'); import bnd80 as BN
d = pickle.load(open(sys.argv[1], 'rb')); x0, y0, x1, y1, Z = map(int, sys.argv[2:7]); out = sys.argv[7]
im = d['im']; Ed = d['Ed']; s = d['seg3']; lab = d['lab']
c = lambda a: a[y0:y1, x0:x1]
big = lambda a: cv2.resize(a, ((x1 - x0) * Z, (y1 - y0) * Z), interpolation=cv2.INTER_NEAREST)
p0 = big(c(im))
p1 = (0.5 * c(im)).astype(np.uint8); p1[c(Ed['Ev'])] = (0, 0, 255); p1[c(Ed['comp'])] = (255, 255, 0); p1[c(Ed['SH'])] = (0, 160, 0); p1 = big(p1)
p2 = c(im).copy(); p2[c(BN.bmap(lab))] = (0, 0, 255); p2 = big(p2)
for p in (p0, p1, p2):
    for i in range(0, (x1 - x0), 5): cv2.line(p, (i * Z, 0), (i * Z, 3), (255, 255, 255), 1)
    for i in range(0, (y1 - y0), 5): cv2.line(p, (0, i * Z), (3, i * Z), (255, 255, 255), 1)
sep = np.full((p0.shape[0], 6, 3), 255, np.uint8)
o = np.concatenate([p0, sep, p1, sep, p2], 1); cv2.putText(o, f'x{x0}-{x1} y{y0}-{y1}', (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
cv2.imwrite(out, o)
