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

OCC = occ.astype(np.uint8)
ks = [int(x) for x in os.environ.get('KS', '600,1500,2400,3300').split(',')]
for k in ks:
    n, w = fr[k]
    im = cv2.imread(f'{CAM}/{n:05d}.jpg')
    if im is None: continue
    kk = int(np.clip(np.searchsorted(wall, w), 1, len(R) - 1)); r = R[kk]
    tr = r['truth']; c, s_ = math.cos(tr[2]), math.sin(tr[2])
    tz = r.get('tofz') or {}
    sg, th = floor_fn(im, dict(r['head']), tz.get('zh', []), tz.get('zd', []))
    S = 3; half = 1.8
    cx, cy = tr[0], tr[1]
    n_ = int(2 * half / tres)
    j0, i0 = int((cy - half - ty0) / tres), int((cx - half - tx0) / tres)
    sub = np.zeros((n_, n_), np.uint8); fo = np.zeros((n_, n_), np.uint8)
    a, b = max(j0, 0), max(i0, 0)
    sub[a - j0:min(j0 + n_, occ.shape[0]) - j0, b - i0:min(i0 + n_, occ.shape[1]) - i0] = OCC[a:j0 + n_, b:i0 + n_]
    fo[a - j0:min(j0 + n_, occ.shape[0]) - j0, b - i0:min(i0 + n_, occ.shape[1]) - i0] = FOOT[a:j0 + n_, b:i0 + n_]
    img = np.full((n_, n_, 3), 255, np.uint8); img[sub > 0] = (150, 150, 150); img[fo > 0] = (0, 0, 0)
    img = cv2.resize(img[::-1], None, fx=S, fy=S, interpolation=cv2.INTER_NEAREST)
    px = lambda X, Y: (int((X - (cx - half)) / tres * S), int(((cy + half) - Y) / tres * S))
    W = lambda x, y: (tr[0] + c * x - s_ * y, tr[1] + s_ * x + c * y)
    for ax, ay, bx, by in sg: cv2.line(img, px(*W(ax, ay)), px(*W(bx, by)), (0, 160, 255), 1)
    for x, y in th: cv2.circle(img, px(*W(x, y)), 4, (255, 0, 0), -1)
    for z in tz.get('zh', []): cv2.circle(img, px(*W(*z[:2])), 3, (0, 0, 255), 1)
    cv2.circle(img, px(cx, cy), 6, (0, 200, 0), 2)
    big = cv2.resize(im, (img.shape[0] * im.shape[1] // im.shape[0], img.shape[0]))
    cv2.imwrite(f'/Users/samsung-pc/MicroduckLab/nav_work/nav/g12/thing/s{ARGS[0]}_k{k}.jpg', np.hstack([big, img]))
    print('wrote', k, len(th))
raise SystemExit
