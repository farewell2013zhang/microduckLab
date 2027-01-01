"""t80/path80.py PKL xa ya xb yb: shortest 4-connected non-barrier path between two px (where regions connect)."""
import sys, pickle, numpy as np, collections
d = pickle.load(open(sys.argv[1], 'rb')); xa, ya, xb, yb = map(int, sys.argv[2:6])
bar = d['seg3']['bar']; H, W = bar.shape
print('bar at a/b', bar[ya, xa], bar[yb, xb], 'lab', d['lab'][ya, xa], d['lab'][yb, xb])
prev = -np.ones((H, W, 2), int); q = collections.deque([(ya, xa)]); prev[ya, xa] = (ya, xa)
while q:
    y, x = q.popleft()
    if (y, x) == (yb, xb): break
    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        v, u = y + dy, x + dx
        if 0 <= v < H and 0 <= u < W and not bar[v, u] and prev[v, u, 0] < 0: prev[v, u] = (y, x); q.append((v, u))
if prev[yb, xb, 0] < 0: print('not connected'); sys.exit()
p = [(yb, xb)]
while p[-1] != (ya, xa): p.append(tuple(prev[p[-1]]))
p = p[::-1]; print('len', len(p))
# print path px that have barrier px on both sides nearby (the gap)
for y, x in p:
    nb = bar[max(y-1,0):y+2, max(x-1,0):x+2].sum()
    if nb >= 2: print('gap-ish', x, y, nb)
