"""posts_plot.py SEED i: world azimuth of every vertical edge per frame in the window (x = frame, y = azimuth),
tracks as coloured lines; plus the map-corner bearings from the true pose (magenta crosses)"""
import sys, os, math, numpy as np, cv2
MY = sys.argv[:]; sys.argv = [MY[0], MY[1]]
exec(open('/Users/samsung-pc/MicroduckLab/nav_work/nav/g7/posts.py').read().split("\nif __name__ == '__main__':")[0])
i = int(MY[2])
import builtins
cap = {}
orig = window_posts
posts, idx, ntr = window_posts(i)
# re-run the tracking part to get tracks: cheap hack - rebuild from posts + WHY is not enough, so recompute obs here
H, W = 700, 1000
img = np.full((H, W, 3), 255, np.uint8)
allaz = []
for f, k in enumerate(idx):
    C_, R_ = pose(fr[k][1] - LAT); im = cv2.imread(f'{CAM}/{fr[k][0]:05d}.jpg')
    for e in image_edges(im, R_):
        allaz.append((f, e[0], e[4]))
    Ct, Rt = pose(fr[k][1] - LAT, 'truth'); h = math.degrees(math.atan2(Rt[1, 0], Rt[0, 0]))
    v = visible(Ct, MV); dv = MV - Ct[:2]; az = np.degrees(np.arctan2(dv[:, 1], dv[:, 0])); rel = wrap(az - h)
    for a in az[v & (np.abs(rel) < HF)]:
        allaz.append((f, float(a), 'map'))
azs = np.array([a for _, a, _ in allaz]); c0 = np.median(azs)
lo, hi = c0 - 40, c0 + 40
def Y(a): return int(H - 20 - (wrap(a - c0) + 40) / 80 * (H - 40))
def X(f): return int(30 + f * (W - 60) / (len(idx) - 1))
for f, a, u in allaz:
    if u == 'map':
        cv2.drawMarker(img, (X(f), Y(a)), (255, 0, 255), cv2.MARKER_CROSS, 8, 1)
    else:
        cv2.circle(img, (X(f), Y(a)), 3, (0, 150, 0) if u else (0, 200, 255), -1)
rng_ = np.random.default_rng(1)
for t in TRK:
    if len(t) >= MINOBS:
        pts = [(X(f), Y(o[0])) for f, o in t]
        for a_, b_ in zip(pts[:-1], pts[1:]):
            cv2.line(img, a_, b_, (160, 160, 160), 1)
for p in posts:
    col = tuple(int(x) for x in rng_.integers(0, 200, 3))
    pts = [(X(f), Y(o[0])) for f, o in p['track']]
    for a_, b_ in zip(pts[:-1], pts[1:]):
        cv2.line(img, a_, b_, col, 2)
cv2.putText(img, f'f{fr[i][0]} window: dots = image vertical edges (green reaches above horizon), crosses = map corners (true pose), lines = posts', (5, 15), 0, 0.45, (0, 0, 0), 1)
cv2.imwrite(f'posts_plot_s{MY[1]}_f{fr[i][0]}.jpg', img)
