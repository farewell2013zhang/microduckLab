"""segcheck.py SEED [STEP]: offline check of vmh_live.floor_segs (17.43): saved frames + the logged head pose and ToF
obstacle points of the nearest row; segments placed with the truth pose; share of segment cells (2.5 cm steps) that lie
on a truth standing thing (truth_shapes, bottom < 3 cm, movables at the keyframe place), and within 5 cm of one."""
import sys, os, math, json, numpy as np, cv2, pickle
ARGS = sys.argv[1:]
os.environ['FLOOR_OUT'] = '/dev/null'
sys.argv = ['vmh_live.py', '/dev/null', '/dev/null', '/dev/null']
exec(open('/Users/samsung-pc/MicroduckLab/nav_work/nav/g11/vmh_live.py').read().split('\nsk = None')[0])
floor_fn = floor_segs
os.environ.setdefault('GDATA', '4')
src = open('/Users/samsung-pc/MicroduckLab/nav_work/nav/g7/con2.py').read().split('\nrows = []')[0]
src = src.replace("seed = int(sys.argv[1]); draw = [int(x) for x in sys.argv[2:]]", "seed = ARGS[0]; draw = []")
exec(src)
STEP = int(ARGS[1]) if len(ARGS) > 1 else 60
SH = pickle.load(open('/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053/truth_shapes.pkl', 'rb'))
HTS = json.load(open('/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053/truth_heights.json'))
FOOT = np.zeros(occ.shape, np.uint8)
for name, poly, mov in SH:
    if HTS.get(name, [0, 1])[0] < 0.03:
        cv2.fillPoly(FOOT, [np.round((np.asarray(poly) - [tx0, ty0]) / tres).astype(np.int32)], 1)
NEAR = cv2.dilate(FOOT, np.ones((11, 11), np.uint8))
DT = cv2.distanceTransform((1 - FOOT).astype(np.uint8), cv2.DIST_L2, 5)
TH = [[], [], [], []]
tot = np.zeros(4); onobs = np.zeros(4); near = np.zeros(4); bands = [0.5, 1.0, 1.5, 9]
for k in range(0, len(fr), STEP):
    n, w = fr[k]
    im = cv2.imread(f'{CAM}/{n:05d}.jpg')
    if im is None: continue
    kk = int(np.clip(np.searchsorted(wall, w), 1, len(R) - 1)); r = R[kk]
    tr = r['truth']; c, s = math.cos(tr[2]), math.sin(tr[2])
    hd = dict(r['head'])
    tz = r.get('tofz') or {}
    _sg, _th = floor_fn(im, hd, tz.get('zh', []), tz.get('zd', []))
    for x, y in _th:
        d = math.hypot(x, y); b = next(j for j, v in enumerate(bands) if d < v)
        X, Y = tr[0] + c * x - s * y, tr[1] + s * x + c * y
        I, J = int((X - tx0) / tres), int((Y - ty0) / tres)
        if not (0 <= J < FOOT.shape[0] and 0 <= I < FOOT.shape[1]): continue
        dist = DT[J, I] * tres
        TH[b].append(dist)
    for ax, ay, bx, by in _sg:
        L = math.hypot(bx - ax, by - ay); m = max(1, int(L / 0.025))
        for i in range(m + 1):
            x = ax + (bx - ax) * i / m; y = ay + (by - ay) * i / m
            d = math.hypot(x, y); b = next(j for j, v in enumerate(bands) if d < v)
            X, Y = tr[0] + c * x - s * y, tr[1] + s * x + c * y
            I, J = int((X - tx0) / tres), int((Y - ty0) / tres)
            if not (0 <= J < FOOT.shape[0] and 0 <= I < FOOT.shape[1]): continue
            tot[b] += 1; onobs[b] += FOOT[J, I]; near[b] += NEAR[J, I]
print(ARGS[0], 'segment points', int(tot.sum()))
for b, lab in enumerate(['<0.5', '0.5-1', '1-1.5', '>1.5']):
    if tot[b]: print(f'  {lab} m: n {int(tot[b]):6d}  on a standing thing {100*onobs[b]/tot[b]:5.2f}%  within 5 cm {100*near[b]/tot[b]:5.2f}%')

for b, lab in enumerate(['<0.5', '0.5-1', '1-1.5', '>1.5']):
    a = np.array(TH[b])
    if len(a): print(f'thing points {lab} m: n {len(a)}, within 3 cm of a truth standing thing {100*np.mean(a<=0.03):.1f}%, 5 cm {100*np.mean(a<=0.05):.1f}%, median {100*np.median(a):.1f} cm, >15 cm {100*np.mean(a>0.15):.1f}%')
