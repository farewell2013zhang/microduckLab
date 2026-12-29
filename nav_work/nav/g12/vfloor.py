"""vfloor.py SEED [STEP=60] [DRAW...]: camera free range per column (design 054 17.41, user 2026-11-30 "视觉也应该帮助判断近处有没有
障碍"). Saved twin head-camera frames (stepG_cam4/sSEED, render-time stamps) with the logged head pose (truth pose:
the test is whether the PICTURE tells floor from obstacles). The on-board net (motion_net Bb, 90x160 portrait, frame
before = same frame, carry identity: floor/still classes need no motion) -> per pixel class; per image column (every 4th
px), from the bottom up: the first pixel that is not floor (robot-body pixels at the bottom skipped) -> its floor
range (ground-plane projection); all floor up to the horizon or past MAXR -> 'open'. Truth: along the same ground
azimuth from the camera, the distance to the first occupied cell of the 1 cm truth map (design_053 truth_map.npz).
Writes vfloor_sSEED.npz rows (frame, column, net range or -1 open, true range, azimuth) and drawings for DRAW frames."""
import sys, os, math, json, numpy as np, cv2
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/vision-sim')
os.environ.setdefault('GDATA', '4')
src = open('/Users/samsung-pc/MicroduckLab/nav_work/nav/g7/con2.py').read().split('\nrows = []')[0]
src = src.replace("seed = int(sys.argv[1]); draw = [int(x) for x in sys.argv[2:]]", "seed = sys.argv[1]; draw = []")
exec(src)
from motion_net import Runner
STEP = int(sys.argv[2]) if len(sys.argv) > 2 else 60
DRAW = set(int(x) for x in sys.argv[3:])
MAXR = float(os.environ.get('MAXR', '3.0')); COLSTEP = 4
net = Runner(os.environ.get('NET', 'Bb'))
K = np.array([[F, 0, CX], [0, F, CY], [0, 0, 1.0]])
OUT = '/Users/samsung-pc/MicroduckLab/nav_work/nav/g12'


import pickle
SH = pickle.load(open('/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053/truth_shapes.pkl', 'rb'))
HT = json.load(open('/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053/truth_heights.json'))
# truth from the shapes (no rugs / floor patches): FOOT = things standing on the floor (bottom < 3 cm), OVER = overhangs
FOOT = np.zeros(occ.shape, np.uint8); OVER = np.zeros(occ.shape, np.uint8)
def raster(m, poly):
    q = np.round((np.asarray(poly) - [tx0, ty0]) / tres).astype(np.int32)
    cv2.fillPoly(m, [q], 1)
MOVK = {}
for name, poly, mov in SH:
    z0 = HT.get(name, [0, 1])[0]
    if mov:
        MOVK[name] = np.asarray(poly)
        continue
    raster(FOOT if z0 < 0.03 else OVER, poly)
MOVLOG = []
mp = f'/Users/samsung-pc/MicroduckLab/nav_work/nav/g/gx{GD}_s{seed}.mov.jsonl'
if os.path.exists(mp):
    MOVLOG = [json.loads(l) for l in open(mp)]
MOVT = np.array([r['sim_t'] for r in MOVLOG]) if MOVLOG else None


def foot_at(t):
    """static feet + movables where the log has them at sim time t (keyframe place if no log)"""
    m = FOOT.copy()
    pos = MOVLOG[int(np.clip(np.searchsorted(MOVT, t), 0, len(MOVT) - 1))]['movables'] if MOVLOG else {}
    for name, poly in MOVK.items():
        c0 = poly.mean(0)
        c1 = np.array(pos.get(name, c0))
        raster(m, poly - c0 + c1)
    return m


def first_hit(grid, C, az):
    c, s = math.cos(az), math.sin(az)
    for d in np.arange(0.02, MAXR + 0.2, 0.01):
        x, y = C[0] + c * d, C[1] + s * d
        i, j = int((x - tx0) / tres), int((y - ty0) / tres)
        if not (0 <= j < grid.shape[0] and 0 <= i < grid.shape[1]) or grid[j, i]:
            return d
    return MAXR + 0.2


def true_range(C, az):
    c, s = math.cos(az), math.sin(az)
    for d in np.arange(0.02, MAXR + 0.2, 0.01):
        x, y = C[0] + c * d, C[1] + s * d
        i, j = int((x - tx0) / tres), int((y - ty0) / tres)
        if not (0 <= j < occ.shape[0] and 0 <= i < occ.shape[1]) or occ[j, i]:
            return d
    return MAXR + 0.2


rows = []
for k in range(0, len(fr), STEP):
    n, w = fr[k]
    im = cv2.imread(f'{CAM}/{n:05d}.jpg')
    if im is None: continue
    C, Rw = pose(w - LAT, 'truth')
    rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    FT = foot_at(w)
    # ToF obstacle points of the log row nearest this frame (robot frame -> world bearings / ranges from the camera)
    kr = int(np.clip(np.searchsorted(wall, w), 0, len(R) - 1))
    rr = R[kr]; tz = (rr.get('tofz') or {}).get('zh', [])
    tyaw = rr['truth'][2]; tx, ty = rr['truth'][0], rr['truth'][1]
    TOFP = []
    for hx_, hy_ in tz:
        X = tx + math.cos(tyaw) * hx_ - math.sin(tyaw) * hy_; Y = ty + math.sin(tyaw) * hx_ + math.cos(tyaw) * hy_
        TOFP.append((math.atan2(Y - C[1], X - C[0]), math.hypot(X - C[0], Y - C[1])))
    TOFP = np.array(TOFP) if TOFP else np.zeros((0, 2))
    o = net(rgb, rgb, np.eye(3), np.zeros(3), np.array([0, 0, 1.0]), 1.0, K)
    # class map at the picture's size from the net's probabilities (argmax of the calibrated p)
    import torch
    h_, w_ = net.meta['h'], net.meta['w']
    a = cv2.resize(rgb, (w_, h_), interpolation=cv2.INTER_AREA)
    with torch.no_grad():
        from motion_net import inputs
        outs = net.net(inputs(a, a, np.ones((h_, w_), bool), net.flow))
    p = torch.softmax(outs[0], 1)[0].numpy() / net.cw[:, None, None]
    cls = cv2.resize(p.argmax(0).astype(np.uint8), (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST)
    H, W = cls.shape
    vis = im.copy() if n in DRAW else None
    for u in range(2, W, COLSTEP):
        vs = np.arange(H - 1, -1, -1, dtype=float)
        d = pix_dir(Rw, np.full(len(vs), float(u)), vs)
        below = d[:, 2] < -0.02
        tt = C[2] / np.maximum(-d[:, 2], 1e-6)   # ray parameter; pix_dir is not unit length (review 17.43)
        rng_ = np.where(below, tt * np.hypot(d[:, 0], d[:, 1]), np.inf)
        az = math.atan2(d[0, 1], d[0, 0])
        net_r = -1.0
        started = False
        for vi, v in enumerate(vs.astype(int)):
            c_ = cls[v, u]
            if not below[vi] or rng_[vi] > MAXR:
                break
            if c_ == 4 and not started:   # own body at the bottom
                continue
            started = True
            if c_ != 2:
                net_r = rng_[vi]; break
        tr = first_hit(FT, C, az); tov = first_hit(OVER, C, az)
        # gate (17.41): the camera range is capped at the nearest ToF obstacle within +-TOFW deg of this column
        gate = np.inf
        if len(TOFP):
            m_ = np.abs((TOFP[:, 0] - az + np.pi) % (2 * np.pi) - np.pi) <= np.radians(float(os.environ.get('TOFW', '4')))
            if m_.any(): gate = TOFP[m_, 1].min()
        rows.append((n, u, net_r, tr, az, tov, gate))
        if vis is not None:
            col = (0, 200, 0) if net_r < 0 else (0, 0, 255)
            if net_r > 0:
                vv = int(vs[np.argmin(np.abs(rng_ - net_r))]); cv2.circle(vis, (u, vv), 2, col, -1)
            # true foot
            if tr < MAXR:
                vt = vs[np.argmin(np.abs(rng_ - tr))]; cv2.circle(vis, (u, int(vt)), 1, (255, 255, 0), -1)
    if vis is not None:
        cm = np.zeros_like(im); cm[cls == 2] = (0, 160, 0); cm[cls == 3] = (0, 0, 200); cm[cls == 0] = (200, 120, 0); cm[cls == 4] = (128, 128, 128); cm[cls == 1] = (0, 200, 255)
        cv2.imwrite(f'{OUT}/vf_s{seed}_f{n}.jpg', np.hstack([vis, cv2.addWeighted(im, 0.5, cm, 0.5, 0)]))
np.savez(f'{OUT}/vfloor_s{seed}{os.environ.get("OTAG", "")}.npz', P=np.array(rows, float))
P = np.array(rows, float)
print(seed, len(set(P[:, 0])), 'frames', len(P), 'columns')
ov = P[:, 5] < P[:, 3]   # an overhang comes before the first standing thing: reported apart
print(f'  columns with an overhang first: {ov.sum()} (excluded below)')
P = P[~ov]
t = P[:, 3]; r = np.where(P[:, 2] < 0, np.inf, P[:, 2])
for lo, hi in [(0, 0.5), (0.5, 1.0), (1.0, 1.5), (1.5, 2.0), (2.0, 3.0)]:
    m = (t >= lo) & (t < hi)
    if m.sum() == 0: continue
    over = (r[m] > t[m] * 1.2 + 0.05).mean(); under = (r[m] < t[m] * 0.8 - 0.05).mean(); ok = 1 - over - under
    print(f'  true {lo}-{hi} m: n {m.sum():5d}  within 20%+5cm {100*ok:5.1f}%  says farther (danger) {100*over:5.1f}%  says nearer {100*under:5.1f}%')
m = t > MAXR
print(f'  true open (> {MAXR} m): n {m.sum()}  net open {100*np.mean(r[m] == np.inf):.1f}%')
# tolerant score: per frame, the true range as the MAX over columns within +-3 deg azimuth (edge alignment / bearing
# error) for "danger", the MIN for "nearer"
print('  tolerant (+-3 deg):')
D = np.radians(3)
tmax = np.empty(len(P)); tmin = np.empty(len(P))
for f in set(P[:, 0]):
    k = np.nonzero(P[:, 0] == f)[0]
    az = P[k, 4]
    for i in k:
        m = np.abs((az - P[i, 4] + np.pi) % (2 * np.pi) - np.pi) <= D
        tmax[i] = P[k[m], 3].max(); tmin[i] = P[k[m], 3].min()
for lo, hi in [(0, 0.5), (0.5, 1.0), (1.0, 1.5), (1.5, 2.0), (2.0, 3.0)]:
    m = (t >= lo) & (t < hi)
    if m.sum() == 0: continue
    over = (r[m] > tmax[m] * 1.2 + 0.05).mean(); under = (r[m] < tmin[m] * 0.8 - 0.05).mean()
    print(f'  true {lo}-{hi} m: n {m.sum():5d}  ok {100*(1-over-under):5.1f}%  danger {100*over:5.1f}%  nearer {100*under:5.1f}%')
bad = (t < 1.0) & (r > tmax * 1.2 + 0.05)
import collections
print('  danger < 1 m by frame:', collections.Counter(P[bad, 0].astype(int)).most_common(10))

g = np.minimum(r, P[:, 6])
print('  ToF-gated camera range (tolerant):')
for lo, hi in [(0, 0.5), (0.5, 1.0), (1.0, 1.5), (1.5, 2.0)]:
    m = (t >= lo) & (t < hi)
    if m.sum() == 0: continue
    over = (g[m] > tmax[m] * 1.2 + 0.05).mean(); under = (g[m] < tmin[m] * 0.8 - 0.05).mean()
    print(f'  true {lo}-{hi} m: n {m.sum():5d}  ok {100*(1-over-under):5.1f}%  danger {100*over:5.1f}%  nearer {100*under:5.1f}%')
bad = (t < 1.0) & (g > tmax * 1.2 + 0.05)
print('  gated danger < 1 m by frame:', collections.Counter(P[bad, 0].astype(int)).most_common(10))
