# owndrops.py RUN: drop cells of the robot's own final map (via RUN.h2w), connected clusters, distance to the
# true stair hole; also a picture OUT.png of the hole area.
import sys, json, numpy as np, cv2
T = np.load('/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053/truth_map.npz')
occ, drop, tr, tx0, ty0 = T['occ'].astype(bool), T['drop'].astype(bool), float(T['res']), float(T['x0']), float(T['y0'])
dtd = cv2.distanceTransform((~drop).astype(np.uint8), cv2.DIST_L2, 5) * tr
run = sys.argv[1]
b = open(run + '.slam.grid', 'rb').read(); nl = b.index(b'\n'); h = json.loads(b[:nl])
g = np.frombuffer(b[nl + 1:], np.uint8).reshape(h['h'], h['w'])
hx, hy, hd = [float(v) for v in open(run[:-6] + '.h2w').read().split(',')]; c, s = np.cos(np.radians(hd)), np.sin(np.radians(hd))
m = (g == 2).astype(np.uint8)
n, lb, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
print(run.split('/')[-1], 'drop cells', m.sum(), 'clusters', n - 1)
rows = []
for k in range(1, n):
    jj, ii = np.where(lb == k)
    mx = h['x0'] + (ii + .5) * h['res']; my = h['y0'] + (jj + .5) * h['res']
    wx, wy = c * mx - s * my + hx, s * mx + c * my + hy
    pi = np.clip(((wx - tx0) / tr).astype(int), 0, drop.shape[1] - 1); pj = np.clip(((wy - ty0) / tr).astype(int), 0, drop.shape[0] - 1)
    dd = dtd[pj, pi]
    rows.append((st[k, cv2.CC_STAT_AREA], (dd > 0.10).sum(), dd.max(), wx.mean(), wy.mean()))
for a, f, dm, x, y in sorted(rows, reverse=True):
    print(f'  cluster {a:3d} cells, >10 cm from true hole {f:3d}, farthest {dm*100:.0f} cm, centre ({x:.2f},{y:.2f})')
