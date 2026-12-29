"""fov_geo.py SEED [NFRAMES=120]: focal lengths of the twin head camera from TRUTH scene geometry.
Model: every fixed box in design_053 truth_shapes.pkl (walls, furniture; 4-corner polygons, not movable) as a 3D prism
(heights from truth_heights.json): its vertical corner edges and its bottom/top outlines, sampled every 1.5 cm; hidden
points removed by ray tests against all fixed prisms (incl. round ones). Camera pose: truth trunk pose + logged head
quat + mount (g7/cam.py) at the frame's render sim time. Frames: camera turning < 10 deg/s, >= 150 visible model points.
Per frame and per candidate (F_h, F_v): project, chamfer = mean of min(distance to an image edge, 8 px) over points that
land inside the image; per frame the camera rotation is refined (yaw/pitch/roll offsets, coarse-to-fine) so that a
mount/timing error cannot be absorbed by the focal length. Sum over frames -> best (F_h, F_v).
Writes fov_geo_sSEED.npz (grid, cost per frame)."""
import sys, os, math, json, pickle, numpy as np, cv2
os.environ['GDATA'] = '4'; os.environ['POSE'] = 'truth'
OUT = '/Users/samsung-pc/MicroduckLab/nav_work/nav/fov'
SD = sys.argv[1]; NF = int(sys.argv[2]) if len(sys.argv) > 2 else 120
src = open('/Users/samsung-pc/MicroduckLab/nav_work/nav/g7/con2.py').read().split('\nrows = []')[0]
src = src.replace("seed = int(sys.argv[1]); draw = [int(x) for x in sys.argv[2:]]", f"seed = '{SD}'; draw = []")
exec(src)
D53 = '/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053'
SH = pickle.load(open(f'{D53}/truth_shapes.pkl', 'rb')); HT = json.load(open(f'{D53}/truth_heights.json'))
fixed = [(n, np.asarray(p, float), HT[n]) for n, p, mv in SH if not mv]
segs = []   # 3D model segments (a, b)
for n, p, (h0, h1) in fixed:
    if len(p) != 4: continue
    for k in range(4):
        a, b = p[k], p[(k + 1) % 4]
        segs.append(((a[0], a[1], h0), (a[0], a[1], h1)))       # vertical corner edge
        for h in (h0, h1):
            if h > 0.003 or True: segs.append(((a[0], a[1], h), (b[0], b[1], h)))   # bottom / top outline
MP = []
for a, b in segs:
    a, b = np.array(a), np.array(b); L = np.linalg.norm(b - a); k = max(2, int(L / 0.015))
    MP.append(a + (b - a) * np.linspace(0, 1, k)[:, None])
MP = np.concatenate(MP)
# prisms for occlusion: edges in xy + height range
PE = []
for n, p, (h0, h1) in fixed:
    for k in range(len(p)):
        PE.append((*p[k], *p[(k + 1) % len(p)], h0, h1))
PE = np.array(PE)   # (m, 6)
POLY = [(p, h0, h1) for n, p, (h0, h1) in fixed]
print(len(MP), 'model points,', len(PE), 'occluder edges')


def visible(C, Q):
    """Q (n,3) visible from C: no prism face crosses the segment C->Q strictly before Q (2D crossing + height at the
    crossing within the prism), and Q not strictly inside another prism"""
    d = Q[:, :2] - C[:2]   # (n,2)
    ax, ay, bx, by, h0, h1 = [PE[:, i][None] for i in range(6)]
    ex, ey = bx - ax, by - ay
    den = d[:, :1] * ey - d[:, 1:2] * ex
    wx, wy = ax - C[0], ay - C[1]
    with np.errstate(divide='ignore', invalid='ignore'):
        t = (wx * ey - wy * ex) / den          # along C->Q
        s = (wx * d[:, 1:2] - wy * d[:, :1]) / den   # along the face edge
    L = np.linalg.norm(d, axis=1)[:, None]
    z = C[2] + t * (Q[:, 2:3] - C[2])
    hit = (np.abs(den) > 1e-12) & (t > 0) & (t < 1 - 0.01 / np.maximum(L, 1e-6)) & (s >= 0) & (s <= 1) & (z > h0 + 1e-3) & (z < h1 - 1e-3)
    return ~hit.any(1)


def edge_dt(im):
    E = edges(im)
    return cv2.distanceTransform((~E).astype(np.uint8), cv2.DIST_L2, 3)


def proj(C, Rw, P, fh, fv):
    d = (P - C) @ Rw
    z = np.maximum(d[:, 0], 1e-6)
    return CX - fh * d[:, 1] / z, CY - fv * d[:, 2] / z


def rotc(a, b, c):
    return rot(a, b) @ rollm(c)


def frame_cost(C, Rw, P, DT, fh, fv):
    u, v = proj(C, Rw, P, fh, fv)
    ok = (u >= 5) & (u <= 354) & (v >= 5) & (v <= 634)
    if ok.sum() < 60: return 9.0
    return float(np.minimum(DT[v[ok].astype(int), u[ok].astype(int)], 8).mean())


def best_rot(C, Rw, P, DT, fh, fv):
    best = (1e9, 0, 0, 0)
    for step, span in ((1.0, 3), (0.25, 0.75)):
        a0, b0, c0 = best[1:]
        rng_ = np.arange(-span, span + 1e-6, step)
        for a in rng_:
            for b in rng_:
                for c in (rng_ if step < 1 else np.arange(-2, 2.01, 1.0)):
                    R2 = Rw @ rotc(math.radians(a0 + a), math.radians(b0 + b), math.radians(c0 + c))
                    v = frame_cost(C, R2, P, DT, fh, fv)
                    if v < best[0]: best = (v, a0 + a, b0 + b, c0 + c)
    return best


if __name__ == '__main__':
    poses = [pose(w, 'truth') for n, w in fr]
    yaws = np.array([math.atan2(r[1, 0], r[0, 0]) for c, r in poses]); ts = np.array([w for n, w in fr])
    rate = np.full(len(fr), 99.0)
    for i in range(1, len(fr) - 1):
        rate[i] = math.degrees(abs((yaws[i + 1] - yaws[i - 1] + math.pi) % (2 * math.pi) - math.pi)) / max(ts[i + 1] - ts[i - 1], 1e-3)
    cand = [i for i in range(len(fr)) if rate[i] < 10]
    rng = np.random.default_rng(int(''.join(ch for ch in SD if ch.isdigit())))
    rng.shuffle(cand)
    sel = []
    for i in cand:
        C, Rw = poses[i]
        dd = (MP - C) @ Rw
        rr = np.linalg.norm(MP - C, axis=1)
        front = (dd[:, 0] > 0.05) & (rr > 0.3) & (rr < 6)
        u = CX - 520 * dd[:, 1] / np.maximum(dd[:, 0], 1e-6); v = CY - 520 * dd[:, 2] / np.maximum(dd[:, 0], 1e-6)
        # generous frustum (F 300 would see |u-CX| < 216): keep points that could appear for any candidate F
        inview = front & (np.abs(CX - u) * 300 / 520 < 260) & (np.abs(CY - v) * 300 / 520 < 420)
        Q = MP[inview]
        if len(Q) < 150: continue
        Q = Q[visible(C, Q)]
        if len(Q) < 150: continue
        sel.append((i, Q))
        if len(sel) >= NF: break
    print(len(sel), 'frames selected', flush=True)
    FH = np.concatenate([np.arange(380, 521, 10.0), [560, 620, 680, 773]]); FV = np.arange(380, 521, 10.0)
    cost = np.zeros((len(sel), len(FH), len(FV))); cost0 = np.zeros_like(cost); rots = []
    for k, (i, Q) in enumerate(sel):
        n, w = fr[i]; DT = edge_dt(cv2.imread(f'{CAM}/{n:05d}.jpg')); C, Rw = poses[i]
        # rotation refined once at the nominal F (434.6), then the F grid with a small local refinement
        b0 = best_rot(C, Rw, Q, DT, 434.6, 434.6); rots.append(b0[1:])
        R0 = Rw @ rotc(*np.radians(b0[1:]))
        for a_, fh in enumerate(FH):
            for b_, fv in enumerate(FV):
                cost0[k, a_, b_] = frame_cost(C, Rw, Q, DT, fh, fv)
                bb = 9.0
                for da in (-0.5, 0, 0.5):
                    for db in (-0.5, 0, 0.5):
                        bb = min(bb, frame_cost(C, R0 @ rotc(math.radians(da), math.radians(db), 0), Q, DT, fh, fv))
                cost[k, a_, b_] = bb
        if k % 10 == 0: print(k, n, 'rot', np.round(b0[1:], 2), 'cost', round(b0[0], 2), flush=True)
    np.savez(f'{OUT}/fov_geo_s{SD}.npz', FH=FH, FV=FV, cost=cost, cost0=cost0, frames=[fr[i][0] for i, _ in sel], rots=np.array(rots))
    for name, cc in (('truth pose fixed', cost0), ('per-frame rotation refined', cost)):
        S = cc.sum(0); a_, b_ = np.unravel_index(S.argmin(), S.shape)
        print(f'{name}: best F_h {FH[a_]:.0f}  F_v {FV[b_]:.0f}  (mean chamfer {S.min() / len(cc):.2f} px; at 434.6-ish '
              f'{S[np.abs(FH - 430).argmin(), np.abs(FV - 430).argmin()] / len(cc):.2f})')
        # per-frame votes
        votes = np.array([np.unravel_index(c.argmin(), c.shape) for c in cc])
        print('   per-frame best F_h median', np.median(FH[votes[:, 0]]), ' F_v median', np.median(FV[votes[:, 1]]))
    print('mean refined rotation offsets yaw/pitch/roll deg', np.round(np.mean(rots, 0), 2), 'sd', np.round(np.std(rots, 0), 2))
