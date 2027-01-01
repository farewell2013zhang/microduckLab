"""t80/det80.py SET TAG [TAG ...]: T80 REGION-CORRESPONDENCE MOVER DETECTOR (design 055 §130, user rules 2027-01-01).
Env IN = chunk dir that defines the chunks (tag_a_b.pkl; only a / b are used, plus the old outputs as an extra candidate source when
SEED=1), OUT = output chunk dir (same pkl format: frames {f: [(obj id, packbits mask)]}; held frames carry id + 100000),
PR = 'K=V,...' overrides, DLOG = jsonl per object track, DBG80 = dir for per-frame debug pickles of WATCH frames, WATCH = 'tag:a-b;...'.

Per frame g (half res 180 x 320):
1. REGIONS (reg): colour-boundary regions = reg75 big-region hypotheses (tex69 texture-statistics atoms merged by large-scale texture
   statistics with the good-continuation veto), tiny pieces (< MINA px) joined to their most similar neighbour. Boundary strength per
   adjacent pair = median colour step across the shared boundary (2 px apart) in units of the two sides' own noise.
2. STATIC LAW per lag k in +-LAGS: frame g+k is pre-warped by the pose rotation; dense DIS flow g -> warped g+k; a planar homography per
   overlapping tile (RANSAC, textured px, previous frame's confirmed movers excluded) = the surrounding-background law (ground plane and
   walls, incl. forward-motion expansion). Noise unit tau(k) = robust spread of the colour residual of textured px under their tile law.
3. REGION CORRESPONDENCE: each region (its px plus a 1 px outside band, weighted by edge strength so countable boundaries dominate and a
   uniform interior is almost neutral) is matched into g+k as one piece. Laws tested: static (the surrounding tiles' homographies, +-1 px),
   translation (exhaustive integer search around the static position at |k| = 2, extrapolated + refined at longer lags, plus the region's
   median flow as a candidate), similarity (scale / rotation about the region centre, fitted to the region's flow, refined).
   Per lag: MOVING if the static cost is clearly worse than the best law (cost difference >= DM tau-units and best <= RB x static) and
   the best law's displacement relative to static >= DMIN px; STATIC if static is within DS of the best and distinguishable (shifting the
   static law by 2 px raises the cost by >= DSH, else aperture / uniform -> untestable).
4. REGION LAW over lags: relative displacement d(k) (translation), log-scale and rotation angle are fitted linearly in k over the lags
   where a law was measured. Moving = >= NMV moving lags on both sides of g (one side only at the clip borders), the linear fit explains
   the measurements (residual <= RF of their energy: displacement grows with lag in one direction, bounded sway fails) and the motion over
   the largest measured lag >= DMIN16 px (translation) / SMIN (log scale) / RMIN (rad). Static = >= 2 static lags and no moving lag.
   Else unknown (never evidence).
5. GROUPING: adjacent moving regions join when their velocities agree (|dv| <= VA px/frame or <= VR x the larger speed) or when their
   relative displacement stays bounded over the lags (deforming part, e.g. wings: connected and not drifting apart). Unknown regions join
   a moving neighbour only with positive evidence (their cost under the neighbour's law beats static by >= DJ at >= 2 lags) or when they
   are enclosed (>= ENC of their boundary on the group) and their matching does not contradict the group law. Static regions never join.
   Output outline = union of the group's regions (closed by 1 px): it follows colour boundaries.
6. PERSISTENCE (per chunk, offline): objects are linked frame to frame (IoU after the pose rotation warp and the object's own shift);
   a track is confirmed when it has moving evidence on >= NCF frames within CFW frames; unconfirmed tracks are dropped. After the last
   moving frame the track is HELD for HOLD s: its mask is carried by its regions (regions of the new frame covered >= HC by the warped
   mask whose colours match the object's colours) and the hold ends early when nothing matches (the hold slid off the object).
7. SEED (SEED=1): regions under an old-chain (T76 / T78b) output mask need only >= 1 moving lag per side (instead of NMV) - union with
   evidence, never without.
"""
import sys, os, glob, pickle, json, time
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
for p in (f'{N}/t66', f'{N}/t69', f'{N}/t78'):
    if p not in sys.path: sys.path.insert(0, p)
import common61b as C, tex69 as TX, reg75 as RG
import numpy as np, cv2
cv2.setNumThreads(1)
H, W = C.H, C.W
PR = dict(LAGS=(2, 4, 8, 16), MINA=8, GC=12.0, W0=0.08, BWO=0.0, NP=500, NPS=160, CAP=3.0, TY=5, TX=3, HMIN=30, HTH=1.0, HTHK=0.08,
          HINL=0.35, TAU0=2.0, R2=6, R4=3, RREF=2, DM=0.25, RB=0.7, DMIN=1.0, DS=0.08, DSH=0.12, VIS=0.5, NMV=2, RF=0.35, DMIN16=2.5,
          SMIN=0.06, RMIN=0.08, VA=0.12, VR=0.35, BND=0.5, DJ=0.15, ENC=0.6, IOU=0.2, NCF=3, CFW=8, HOLD=3.0, HC=0.5, HCOL=0.35,
          MAXA=0.35, SEED=0, SPK=2.0, SPA=0.4, VMAX=8.0, CAPS=40, MAXOBJA=0.5, SMINA=20, REF=1, SBA=120, SBE=0.6, WST=3.0, GWK=2.0, FSK=1.3, SPL=1, SPG=9, SPLMIN=6, SPLITA=0)
for kv in [x for x in os.environ.get('PR', '').split(',') if x]:
    k, v = kv.split('=')
    if k in PR and not isinstance(PR[k], tuple): PR[k] = type(PR[k])(float(v))
ST = dict(frames=0, t_reg=0.0, t_pair=0.0, t_match=0.0, t_grp=0.0)
_DIS = []
SHIFTS = [(dx, dy) for dy in (-1, 0, 1) for dx in (-1, 0, 1)] + [(2, 0), (-2, 0), (0, 2), (0, -2)]
REF = [(dx, dy) for dy in np.arange(-1, 1.01, 0.5) for dx in np.arange(-1, 1.01, 0.5)]


def dis():
    if not _DIS:
        d = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM); _DIS.append(d)
    return _DIS[0]


# ----------------------------------------------------------------------------------------------------------- per-frame image data
class Frames:
    def __init__(self, clip, pal):
        self.clip, self.pal, self.c = clip, pal, {}

    def get(self, f):
        if f not in self.c:
            if len(self.c) > 80: self.c.pop(next(iter(self.c)))
            im = self.clip.img(f); Lab = cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2LAB).astype(np.float32), (0, 0), 0.7)
            gm = cv2.magnitude(cv2.Sobel(Lab[..., 0], cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(Lab[..., 0], cv2.CV_32F, 0, 1, ksize=3)) / 8
            ga = cv2.magnitude(cv2.Sobel(Lab[..., 1], cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(Lab[..., 1], cv2.CV_32F, 0, 1, ksize=3)) / 8
            gb = cv2.magnitude(cv2.Sobel(Lab[..., 2], cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(Lab[..., 2], cv2.CV_32F, 0, 1, ksize=3)) / 8
            g = np.sqrt(gm * gm + ga * ga + gb * gb)
            self.c[f] = dict(im=im, Lab=Lab, L8=np.clip(Lab[..., 0], 0, 255).astype(np.uint8), g=g)
        return self.c[f]


def regions(F, g):
    """colour-boundary regions of frame g + per-region stats + adjacency (boundary length, step in noise units)."""
    d = F.get(g)
    if 'reg' in d: return d['reg']
    R = RG.hyp(d['im'], F.pal); lab = R['hyp'].astype(np.int32)
    n = int(lab.max()) + 1; Lab = d['Lab']
    # tiny pieces -> most similar adjacent region
    for _ in range(2):
        cnt = np.bincount(lab.ravel(), minlength=n)
        small = np.nonzero((cnt > 0) & (cnt < PR['MINA']))[0]
        if not len(small): break
        mu = np.stack([np.bincount(lab.ravel(), weights=Lab[..., j].ravel(), minlength=n) for j in range(3)], 1) / np.maximum(cnt, 1)[:, None]
        for r in small:
            m = lab == r; ring = cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0; nb = np.unique(lab[ring & ~m])
            if len(nb): lab[m] = nb[np.argmin(np.linalg.norm(mu[nb] - mu[r], axis=1))]
    lab0 = lab.copy()
    if PR['REF']: lab = refine(lab, Lab, d['g'])
    d['reg'] = stats(lab, Lab); d['reg']['atoms'] = R['atoms']['lab'].astype(np.int32); d['reg']['lab0'] = lab0
    return d['reg']


def mode3(lab, sel):
    """3x3 majority label at the selected px (ties keep the own label first)."""
    P = np.pad(lab, 1, mode='edge'); sh = [P[1 + dy:1 + dy + H, 1 + dx:1 + dx + W] for dy in (0, -1, 1) for dx in (0, -1, 1)]
    cnt = np.stack([sum((a == b).astype(np.int8) for b in sh) for a in sh]); bi = np.argmax(cnt, 0)
    best = np.take_along_axis(np.stack(sh), bi[None], 0)[0]
    return np.where(sel, best, lab)


def refine(lab, Lab, gm):
    """BOUNDARY REFINEMENT (parent / user 2027-01-01: outlines must follow the real colour edge smoothly).
    1. small blobs (< SBA px) whose boundary to their enclosing neighbour (>= SBE of their perimeter) is weak (median step < WST of the
       two sides' own noise) are merged into that neighbour (faint reflections / noise blobs on a uniform floor);
    2. edge snapping: every region keeps its core (px whose 5x5 window is all the region; thin regions their 3x3 core; else all px) and the
       band around the boundaries (<= 2 px) is re-flooded by a watershed on the colour image: the boundary moves onto the colour-step maximum;
    3. boundary px in weak gradient (< GWK x local noise) take the 3x3 majority label (2 passes): no wiggle inside a uniform face."""
    for _ in range(2):
        S = stats(lab, Lab); lab = S['lab']; n = S['n']; bl = {}
        for (i, j), (l, st) in S['adj'].items():
            for a, b in ((i, j), (j, i)):
                if l > bl.get(a, (0, 0, 0))[0]: bl[a] = (l, b, st)
        ch = False; nl = np.arange(n)
        for r in range(n):
            if S['cnt'][r] >= PR['SBA'] or r not in bl: continue
            l, b, st = bl[r]
            if l >= PR['SBE'] * max(S['per'][r], 1) and st < PR['WST'] and S['cnt'][b] > S['cnt'][r] and nl[b] == b: nl[r] = b; ch = True
        if not ch: break
        lab = nl[lab]
    lab1 = (lab + 1).astype(np.int32); f = lab1.astype(np.float32)
    c5 = cv2.erode(f, np.ones((5, 5), np.uint8)) == cv2.dilate(f, np.ones((5, 5), np.uint8))
    c3 = cv2.erode(f, np.ones((3, 3), np.uint8)) == cv2.dilate(f, np.ones((3, 3), np.uint8))
    n1 = int(lab1.max()) + 1
    h5 = np.bincount(lab1[c5], minlength=n1) > 0; h3 = np.bincount(lab1[c3], minlength=n1) > 0
    core = c5 | (c3 & ~h5[lab1]) | (~h5[lab1] & ~h3[lab1])
    mk = np.where(core, lab1, 0).astype(np.int32)
    img8 = np.clip(Lab, 0, 255).astype(np.uint8)
    cv2.watershed(img8, mk)
    mk = np.where(mk > 0, mk, lab1)
    rz = np.linalg.norm(Lab - cv2.blur(Lab, (3, 3)), axis=2); nz = cv2.blur(rz, (9, 9)) * 1.4826 + 0.5
    weak = gm < PR['GWK'] * nz
    for _ in range(2):
        b = np.zeros((H, W), bool); b[:, 1:] |= mk[:, 1:] != mk[:, :-1]; b[:, :-1] |= mk[:, 1:] != mk[:, :-1]
        b[1:] |= mk[1:] != mk[:-1]; b[:-1] |= mk[1:] != mk[:-1]
        mk = mode3(mk, b & weak)
    return mk - 1


def stats(lab, Lab):
    u, lab = np.unique(lab, return_inverse=True); lab = lab.reshape(H, W).astype(np.int32); n = len(u)
    cnt = np.bincount(lab.ravel(), minlength=n).astype(np.float64)
    mu = np.stack([np.bincount(lab.ravel(), weights=Lab[..., j].ravel(), minlength=n) for j in range(3)], 1) / cnt[:, None]
    # own noise per region: robust local residual |Lab - blur3(Lab)|
    rz = np.linalg.norm(Lab - cv2.blur(Lab, (3, 3)), axis=2)
    nz = np.array([np.median(rz[lab == r]) for r in range(n)]) * 1.4826 + 0.5
    # adjacency with boundary step measured 2 px apart (a step, not a smooth ramp)
    adj = {}
    for dy, dx in ((0, 2), (2, 0)):
        a = lab[:H - dy, :W - dx]; b = lab[dy:, dx:]; s = a != b
        if dy == 0: s &= (lab[:, 1:W - 1] == a) | (lab[:, 1:W - 1] == b)
        else: s &= (lab[1:H - 1, :] == a) | (lab[1:H - 1, :] == b)
        st = np.linalg.norm(Lab[:H - dy, :W - dx] - Lab[dy:, dx:], axis=2)[s]; pa, pb = a[s], b[s]
        for i, j, v in zip(np.minimum(pa, pb), np.maximum(pa, pb), st): adj.setdefault((int(i), int(j)), []).append(float(v))
    A = {}
    for (i, j), v in adj.items():
        if len(v) < 2: continue
        A[(i, j)] = (len(v), float(np.median(v)) / max(nz[i], nz[j]))
    per = np.zeros(n)
    for (i, j), (l, _) in A.items(): per[i] += l; per[j] += l
    ys, xs = np.mgrid[0:H, 0:W]
    cx = np.bincount(lab.ravel(), weights=xs.ravel(), minlength=n) / cnt; cy = np.bincount(lab.ravel(), weights=ys.ravel(), minlength=n) / cnt
    return dict(lab=lab, n=n, cnt=cnt, mu=mu, nz=nz, adj=A, per=per, cx=cx, cy=cy)


# ----------------------------------------------------------------------------------------------------------- static law per lag
def pair(F, g, k, excl):
    clip = F.clip; h = g + k
    if h < 0 or h >= clip.n: return None
    key = ('pair', k)
    dg = F.get(g)
    if key in dg: return dg[key]
    dh = F.get(h); Rr, _ = clip.rel(g, h); K = C.M.KH; Hr = K @ Rr @ np.linalg.inv(K)
    Lw = cv2.warpPerspective(dh['Lab'], Hr, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    vw = cv2.warpPerspective(np.ones((H, W), np.uint8), Hr, (W, H), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP) > 0
    fl = dis().calc(dg['L8'], np.clip(Lw[..., 0], 0, 255).astype(np.uint8), None)
    tex = (dg['g'] >= 2.0) & vw & ~excl
    tiles = []; thr = PR['HTH'] + PR['HTHK'] * abs(k); res_all = []
    ty, tx = PR['TY'], PR['TX']; hy, hx = H / (ty + 1), W / (tx + 1)
    for iy in range(ty):
        for ix in range(tx):
            y0, y1, x0, x1 = int(iy * hy), int((iy + 2) * hy), int(ix * hx), int((ix + 2) * hx)
            yy, xx = np.nonzero(tex[y0:y1, x0:x1]); yy = yy + y0; xx = xx + x0
            if len(yy) < PR['HMIN']: continue
            if len(yy) > 1500: i_ = np.linspace(0, len(yy) - 1, 1500).astype(int); yy, xx = yy[i_], xx[i_]
            src = np.stack([xx, yy], 1).astype(np.float32); dst = src + fl[yy, xx]
            Hm, inl = cv2.findHomography(src, dst, cv2.RANSAC, float(thr))
            if Hm is None or inl is None or inl.sum() < PR['HMIN'] or inl.mean() < PR['HINL']: continue
            tiles.append(((y0, y1, x0, x1), Hm, float(inl.mean())))
            q = Hm @ np.stack([xx, yy, np.ones(len(xx))]); v, ok = bil(Lw, q[0] / q[2], q[1] / q[2])
            r_ = np.linalg.norm(v - dg['Lab'][yy, xx], axis=1)[ok & inl.ravel().astype(bool)]; res_all.append(r_)
    # global fallback law (all textured px)
    yy, xx = np.nonzero(tex); Hg = None
    if len(yy) >= PR['HMIN']:
        if len(yy) > 4000: i_ = np.linspace(0, len(yy) - 1, 4000).astype(int); yy, xx = yy[i_], xx[i_]
        src = np.stack([xx, yy], 1).astype(np.float32); Hg, inl = cv2.findHomography(src, src + fl[yy, xx], cv2.RANSAC, float(thr))
    if Hg is None: Hg = np.eye(3)
    ra = np.concatenate(res_all) if res_all else np.zeros(0)
    tau = max(PR['TAU0'], float(np.median(ra)) * 1.4826) if len(ra) > 50 else 6.0
    P = dict(k=k, Lw=Lw, vw=vw, fl=fl, tiles=tiles, Hg=Hg, tau=tau, Hr=Hr)
    dg[key] = P
    return P


def bil(img, x, y):
    """bilinear sampling (cv2.remap, any 1-d / 2-d point layout) + inside flag."""
    x = np.asarray(x, np.float32); y = np.asarray(y, np.float32); sh = x.shape
    x2 = x.reshape(1, -1) if x.ndim == 1 else x; y2 = y.reshape(1, -1) if y.ndim == 1 else y
    v = cv2.remap(img, x2, y2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).reshape(sh + (img.shape[2],))
    ok = (x >= 0) & (x <= W - 1) & (y >= 0) & (y <= H - 1)
    return v, ok


# ----------------------------------------------------------------------------------------------------------- region matching
def crop(R, r, pad):
    """bbox slices of region r padded by pad px (cached find_objects)."""
    if 'sl' not in R:
        lab = R['lab']; n = R['n']; ys, xs = np.mgrid[0:H, 0:W]; BIG = 10 ** 6
        y0 = np.full(n, BIG); np.minimum.at(y0, lab.ravel(), ys.ravel()); y1 = np.zeros(n, int); np.maximum.at(y1, lab.ravel(), ys.ravel())
        x0 = np.full(n, BIG); np.minimum.at(x0, lab.ravel(), xs.ravel()); x1 = np.zeros(n, int); np.maximum.at(x1, lab.ravel(), xs.ravel())
        R['sl'] = (y0, y1 + 1, x0, x1 + 1)
    y0, y1, x0, x1 = (a[r] for a in R['sl'])
    return slice(max(y0 - pad, 0), min(y1 + pad, H)), slice(max(x0 - pad, 0), min(x1 + pad, W))


def region_pts(F, g, r, n):
    """px of region r + 1 px outside band, weights from edge strength (countable boundaries dominate)."""
    d = F.get(g); R = regions(F, g); key = ('pts', r, n)
    if key in d: return d[key]
    sy, sx = crop(R, r, 2); mc = R['lab'][sy, sx] == r
    band = (cv2.dilate(mc.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & ~mc
    ys, xs = np.nonzero(mc | band)
    bd = band[ys, xs]; ys = ys + sy.start; xs = xs + sx.start
    m = np.zeros((H, W), bool); m[sy, sx] = mc
    w = np.minimum(d['g'][ys, xs], PR['GC']) / PR['GC'] + PR['W0']; w[bd] *= PR['BWO']
    k_ = w > 0; ys, xs, w = ys[k_], xs[k_], w[k_]
    if len(ys) > n:
        rng = np.random.default_rng(int(r) * 7919 + g); i_ = rng.choice(len(ys), n, replace=False, p=w / w.sum()); ys, xs = ys[i_], xs[i_]; w = np.ones(n) * w.mean()
    out = (xs.astype(np.float64), ys.astype(np.float64), w.astype(np.float32), d['Lab'][ys, xs], m)
    d[key] = out
    return out


def cost_pts(P, xs, ys, w, c0, qx, qy):
    """region matching cost (edge-weighted, capped colour distance in noise units); qx, qy may be (ncand, npts) -> (ncand,) costs."""
    v, ok = bil(P['Lw'], qx, qy)
    D = np.sqrt(((v - c0) ** 2).sum(-1)) * np.float32(1.0 / P['tau']); c = np.minimum(D, np.float32(PR['CAP']))
    okw = ok * w; sw = okw.sum(-1); vis = sw / w.sum()
    cc = (c * okw).sum(-1) / np.maximum(sw, 1e-9)
    cc = np.where(vis >= PR['VIS'], cc, np.nan)
    return (cc, vis) if np.ndim(cc) else (float(cc), float(vis))


def happly(Hm, x, y):
    q = Hm @ np.stack([x, y, np.ones_like(x)]); return q[0] / q[2], q[1] / q[2]


def static_cands(P, R, r):
    x0, x1 = R['cx'][r] - 12, R['cx'][r] + 12; y0, y1 = R['cy'][r] - 12, R['cy'][r] + 12
    hs = [Hm for (ty0, ty1, tx0, tx1), Hm, _ in P['tiles'] if tx0 <= x1 and tx1 >= x0 and ty0 <= y1 and ty1 >= y0]
    return hs + [P['Hg']]


def ring_pts(F, g, r):
    """the region's surrounding RING (dilate 8 minus dilate 2), textured px, up to 300: the surroundings decide the static law."""
    d = F.get(g); key = ('ring', r)
    if key in d: return d[key]
    R = regions(F, g); sy, sx = crop(R, r, 9); mc = (R['lab'][sy, sx] == r).astype(np.uint8)
    rg = (cv2.dilate(mc, np.ones((17, 17), np.uint8)) > 0) & ~(cv2.dilate(mc, np.ones((5, 5), np.uint8)) > 0) & (d['g'][sy, sx] >= 2.0)
    ys, xs = np.nonzero(rg); ys = ys + sy.start; xs = xs + sx.start
    if len(ys) > 300: i_ = np.linspace(0, len(ys) - 1, 300).astype(int); ys, xs = ys[i_], xs[i_]
    w = (np.minimum(d['g'][ys, xs], PR['GC']) / PR['GC'] + PR['W0']).astype(np.float32)
    out = (xs.astype(np.float64), ys.astype(np.float64), w, d['Lab'][ys, xs]); d[key] = out
    return out


def static_law(F, g, r, P):
    """STATIC LAW of region r at lag P: candidates = overlapping tile homographies + global + an affine fitted (RANSAC) to the flow of the
    region's own ring; the candidate that best explains the RING is chosen (not the region itself: a mover cannot pick the law that
    explains it). Fallback (ring < 30 textured px): the old choice by the region's own cost."""
    d = F.get(g); key = ('slaw', r, P['k'])
    if key in d: return d[key]
    R = regions(F, g); HS = static_cands(P, R, r); rx, ry, rw, rc = ring_pts(F, g, r)
    if len(rx) >= 30:
        src = np.stack([rx, ry], 1).astype(np.float32); dst = src + P['fl'][ry.astype(int), rx.astype(int)]
        A, inl = cv2.estimateAffine2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=PR['HTH'] + PR['HTHK'] * abs(P['k']))
        if A is not None and inl is not None and inl.sum() >= 30 and inl.mean() >= 0.5: HS = HS + [np.vstack([A, [0, 0, 1.0]])]
        Q = [happly(Hm, rx, ry) for Hm in HS]
        cc, _ = cost_pts(P, rx, ry, rw, rc, np.stack([q[0] for q in Q]), np.stack([q[1] for q in Q]))
        if not np.all(np.isnan(cc)): d[key] = HS[int(np.nanargmin(cc))]; return d[key]
    xs, ys, w, c0, m = region_pts(F, g, r, PR['NP']); Q = [happly(Hm, xs, ys) for Hm in HS]
    cc, _ = cost_pts(P, xs, ys, w, c0, np.stack([q[0] for q in Q]), np.stack([q[1] for q in Q]))
    d[key] = None if np.all(np.isnan(cc)) else HS[int(np.nanargmin(cc))]
    return d[key]


def static_part(F, g, r, P):
    """static cost (+-1 px slack) under the ring-chosen law + distinguishability (cost 2 px away)."""
    Hs = static_law(F, g, r, P)
    if Hs is None: return None
    xs, ys, w, c0, m = region_pts(F, g, r, PR['NP']); qx0, qy0 = happly(Hs, xs, ys)
    SH = np.array(SHIFTS, float)
    cc, _ = cost_pts(P, xs, ys, w, c0, qx0[None] + SH[:, :1], qy0[None] + SH[:, 1:])
    if np.all(np.isnan(cc[:9])): return None
    cs = float(np.nanmin(cc[:9])); sep = float(np.nanmin(np.where(np.isnan(cc[9:]), PR['CAP'], cc[9:]))) - cs
    return dict(cs=cs, sep=sep, Hs=Hs, qx0=qx0, qy0=qy0)


def match_region(F, g, r, P, prev=None, sp=None, floor=None):
    """laws for region r at lag P['k']: returns dict(cs, cb, law, d (rel. displacement at centre), s, th, verdict, ...).
    prev = (dx, dy, kprev) of the same side's shorter lag. floor = frame median static cost at this lag: a region whose static cost is
    <= FSK x floor with a distinguishable static law is STATIC without the motion search (speed; a mover raises its static cost)."""
    R = regions(F, g); xs, ys, w, c0, m = region_pts(F, g, r, PR['NP'])
    cx, cy = R['cx'][r], R['cy'][r]
    if sp is None: sp = static_part(F, g, r, P)
    if sp is None: return dict(v='u', why='vis')
    cs, sep, Hs, qx0, qy0 = sp['cs'], sp['sep'], sp['Hs'], sp['qx0'], sp['qy0']
    if floor is not None and cs <= PR['FSK'] * floor:
        if sep >= PR['DSH']: return dict(v='s', cs=round(cs, 3), cb=round(cs, 3), sep=round(sep, 3), fast=1, d=(0.0, 0.0), s=1.0, th=0.0)
        return dict(v='u', why='flat', cs=round(cs, 3), sep=round(sep, 3))
    scx, scy = happly(Hs, np.array([cx]), np.array([cy])); scx, scy = float(scx[0]), float(scy[0])
    k = abs(P['k']); xs2, ys2, w2, c02, _ = region_pts(F, g, r, PR['NPS'])
    qx2, qy2 = happly(Hs, xs2, ys2)
    cands = []
    if prev is None:
        # exhaustive step-3 grid up to VMAX px/frame x |k| (declared assumption: image speed relative to static <= VMAX half px / frame),
        # capped at CAPS px; the best grid cell is refined at 1 px below
        Rs = int(min(PR['VMAX'] * k, PR['CAPS']))
        Rs = Rs - Rs % 3; cands += [(dx, dy) for dy in range(-Rs, Rs + 1, 3) for dx in range(-Rs, Rs + 1, 3)]
    else:
        sc = k / abs(prev[2]); px, py = prev[0] * sc, prev[1] * sc; Rr = int(PR['R4'] * max(1, sc / 2))
        cands += [(px + dx, py + dy) for dy in range(-Rr, Rr + 1) for dx in range(-Rr, Rr + 1)]
    ii = (m.ravel()[(ys.astype(int) * W + xs.astype(int))]) & (F.get(g)['g'][ys.astype(int), xs.astype(int)] >= 2.0)
    if ii.sum() >= 5:
        fx = np.median(P['fl'][ys[ii].astype(int), xs[ii].astype(int)], 0)
        fdx, fdy = float(fx[0]) - (scx - cx), float(fx[1]) - (scy - cy); cands.append((fdx, fdy))
    CD = np.array(cands, float)
    cc, _ = cost_pts(P, xs2, ys2, w2, c02, qx2[None] + CD[:, :1], qy2[None] + CD[:, 1:])
    if np.all(np.isnan(cc)): return dict(v='u', why='vis', cs=cs)
    ib = int(np.nanargmin(cc)); bx, by = CD[ib]
    if prev is None:
        C1 = np.array([(bx + dx, by + dy) for dy in (-1, 0, 1) for dx in (-1, 0, 1)], float)
        cc, _ = cost_pts(P, xs2, ys2, w2, c02, qx2[None] + C1[:, :1], qy2[None] + C1[:, 1:])
        if not np.all(np.isnan(cc)): bx, by = C1[int(np.nanargmin(cc))]
    RF_ = np.array(REF, float)
    cc, _ = cost_pts(P, xs, ys, w, c0, qx0[None] + bx + RF_[:, :1], qy0[None] + by + RF_[:, 1:])
    if np.all(np.isnan(cc)): return dict(v='u', why='vis', cs=cs)
    ib = int(np.nanargmin(cc)); ct = float(cc[ib]); tdx, tdy = bx + RF_[ib, 0], by + RF_[ib, 1]
    csim, s_, th_ = np.inf, 1.0, 0.0
    if ii.sum() >= 12:
        src = np.stack([xs[ii], ys[ii]], 1).astype(np.float32); dst = src + P['fl'][ys[ii].astype(int), xs[ii].astype(int)]
        A, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.LMEDS)
        if A is not None:
            s0 = float(np.hypot(A[0, 0], A[1, 0])); th0 = float(np.arctan2(A[1, 0], A[0, 0]))
            if abs(np.log(max(s0, 1e-3))) < 0.5:
                S1 = np.array([s0 * 0.97, s0, s0 * 1.03])[:, None]; co, si = S1 * np.cos(th0), S1 * np.sin(th0)
                qx = scx + tdx + co * (xs - cx) - si * (ys - cy); qy = scy + tdy + si * (xs - cx) + co * (ys - cy)
                cc, _ = cost_pts(P, xs, ys, w, c0, qx, qy)
                if not np.all(np.isnan(cc)):
                    ib = int(np.nanargmin(cc)); csim, s_, th_ = float(cc[ib]), float(S1[ib, 0]), th0
    law, cb = 't', ct
    if csim < ct - PR['DS']: law, cb = 'sim', csim
    else: s_, th_ = 1.0, 0.0
    dd = float(np.hypot(tdx, tdy))
    req = np.sqrt(R['cnt'][r] / np.pi); dsc = req * abs(s_ - 1) + req * abs(th_)
    if cs - min(cb, cs) >= PR['DM'] and cb <= PR['RB'] * cs and max(dd, dsc) >= PR['DMIN']: v = 'm'
    elif cs <= min(cb, cs) + PR['DS'] and sep >= PR['DSH']: v = 's'
    else: v = 'u'
    return dict(v=v, cs=round(cs, 3), cb=round(float(cb), 3), law=law, d=(round(tdx, 2), round(tdy, 2)), s=round(s_, 4), th=round(th_, 4),
                sep=round(float(sep), 3))


def law_cost(F, g, r, P, dx, dy):
    """cost of region r at lag P under a given translation relative to its static position (for joining a neighbour's law)."""
    Hs = static_law(F, g, r, P)
    if Hs is None: return np.nan, np.nan
    xs, ys, w, c0, m = region_pts(F, g, r, PR['NP']); qx, qy = happly(Hs, xs, ys); SH = np.array(SHIFTS[:9], float)
    c2, _ = cost_pts(P, xs, ys, w, c0, np.concatenate([qx[None] + SH[:, :1], qx[None] + dx + SH[:, :1]]), np.concatenate([qy[None] + SH[:, 1:], qy[None] + dy + SH[:, 1:]]))
    if np.all(np.isnan(c2[:9])) or np.all(np.isnan(c2[9:])): return np.nan, np.nan
    return float(np.nanmin(c2[9:])), float(np.nanmin(c2[:9]))


# ----------------------------------------------------------------------------------------------------------- per-region law over lags
def region_law(M):
    """M: {lag: match dict}. Returns (verdict, v (px/frame), a (log-scale / frame), b (rad / frame), info)."""
    ks = sorted(M); mv = [k for k in ks if M[k]['v'] == 'm']; stc = [k for k in ks if M[k]['v'] == 's']
    meas = [k for k in ks if M[k]['v'] in ('m', 's')]
    pos = [k for k in mv if k > 0]; neg = [k for k in mv if k < 0]
    haspos = any(k > 0 for k in ks); hasneg = any(k < 0 for k in ks)
    if len(stc) >= 2 and not mv: return 's', (0.0, 0.0), 0.0, 0.0, None
    if not mv: return 'u', (0.0, 0.0), 0.0, 0.0, None
    K = np.array(meas, float); D = np.array([M[k]['d'] if M[k]['v'] == 'm' else (0.0, 0.0) for k in meas])
    Ls = np.array([np.log(M[k]['s']) if M[k]['v'] == 'm' else 0.0 for k in meas]); Th = np.array([M[k]['th'] if M[k]['v'] == 'm' else 0.0 for k in meas])
    kk = (K * K).sum(); v = (K[:, None] * D).sum(0) / kk; a = float((K * Ls).sum() / kk); b = float((K * Th).sum() / kk)
    res = ((D - K[:, None] * v) ** 2).sum(); en = (D ** 2).sum() + 1e-9
    kmax = max(abs(K)); okT = res <= PR['RF'] * en and np.hypot(*v) * kmax >= PR['DMIN16']
    resS = ((Ls - K * a) ** 2).sum(); enS = (Ls ** 2).sum() + 1e-12; okS = resS <= PR['RF'] * enS and abs(a) * kmax >= PR['SMIN']
    resR = ((Th - K * b) ** 2).sum(); enR = (Th ** 2).sum() + 1e-12; okR = resR <= PR['RF'] * enR and abs(b) * kmax >= PR['RMIN']
    nmv = PR['NMV']
    sides = (len(pos) >= nmv or not haspos or (len(pos) >= 1 and len(neg) >= 1)) and (len(neg) >= nmv or not hasneg or (len(pos) >= 1 and len(neg) >= 1))
    enough = len(mv) >= nmv and sides and len(stc) <= len(mv) // 2
    if enough and (okT or okS or okR): return 'm', (float(v[0]), float(v[1])), a, b, dict(res=round(float(res / en), 2), okT=okT, okS=okS, okR=okR, mv=mv, st=stc)
    return 'u', (float(v[0]), float(v[1])), a, b, dict(res=round(float(res / en), 2), mv=mv, st=stc, weak=len(mv))


def match_pass(F, g, Ps, regs, lags, MM, fast):
    """match regions at the given lags (both sides); prev = the same side's longest shorter lag with a measured displacement."""
    for kk in lags:
        for sg in (1, -1):
            k = sg * kk
            if k not in Ps: continue
            sps = {r: static_part(F, g, r, Ps[k]) for r in regs}
            vals = [x['cs'] for x in sps.values() if x is not None and x['sep'] >= PR['DSH']]
            floor = float(np.median(vals)) if (fast and len(vals) >= 5) else None
            for r in regs:
                pv = [(abs(j), x) for j, x in MM[r].items() if j * sg > 0 and abs(j) < kk and 'd' in x and x['v'] != 'u']
                prev = None
                if pv: j, x = max(pv, key=lambda t: t[0]); prev = (x['d'][0], x['d'][1], j)
                MM[r][k] = match_region(F, g, r, Ps[k], prev, sps[r], floor)


def pieces(mask, img8, zone):
    """compact colour-edge-following pieces of a region inside zone: watershed seeds on a SPG px grid (inside mask & zone), the region's
    outside = one marker, the region's part outside the zone = one 'rest' piece. Returns label map (0 outside, 1 rest, 2.. pieces)."""
    ys, xs = np.nonzero(mask); y0, y1, x0, x1 = max(ys.min() - 1, 0), min(ys.max() + 2, H), max(xs.min() - 1, 0), min(xs.max() + 2, W)
    m = mask[y0:y1, x0:x1]; z = zone[y0:y1, x0:x1]; sp = PR['SPG']
    mk = np.zeros(m.shape, np.int32); mk[~m] = 1; mk[m & ~z] = 2; nx = 3
    for yy in range(sp // 2, m.shape[0], sp):
        for xx in range(sp // 2, m.shape[1], sp):
            if m[yy, xx] and z[yy, xx]: mk[yy, xx] = nx; nx += 1
    if nx <= 4: return None, (y0, x0)
    cv2.watershed(np.ascontiguousarray(img8[y0:y1, x0:x1]), mk)
    lab = np.where(m & (mk >= 2), mk, 0)
    for _ in range(12):
        un = m & (lab == 0)
        if not un.any(): break
        dl = cv2.dilate(lab.astype(np.float32), np.ones((3, 3), np.uint8)).astype(np.int32); lab[un] = dl[un]
    lab[m & (lab == 0)] = 2
    cnt = np.bincount(lab.ravel(), minlength=nx)
    for i in np.nonzero((cnt > 0) & (cnt < PR['MINA']))[0]:
        if i >= 3: lab[lab == i] = 0
    for _ in range(4):
        un = m & (lab == 0)
        if not un.any(): break
        dl = cv2.dilate(lab.astype(np.float32), np.ones((3, 3), np.uint8)).astype(np.int32); lab[un] = dl[un]
    lab[m & (lab == 0)] = 2
    return lab - 1, (y0, x0)


def piece_cost(F, g, mk, P, Hs, dx, dy):
    d = F.get(g); ys, xs = np.nonzero(mk)
    w = np.minimum(d['g'][ys, xs], PR['GC']) / PR['GC'] + PR['W0']
    if len(ys) > PR['NPS']: i_ = np.linspace(0, len(ys) - 1, PR['NPS']).astype(int); ys, xs, w = ys[i_], xs[i_], w[i_]
    c0 = d['Lab'][ys, xs]; qx, qy = happly(Hs, xs.astype(np.float64), ys.astype(np.float64)); SH = np.array(SHIFTS[:9], float)
    c2, _ = cost_pts(P, xs, ys, w, c0, np.concatenate([qx[None] + SH[:, :1], qx[None] + dx + SH[:, :1]]), np.concatenate([qy[None] + SH[:, 1:], qy[None] + dy + SH[:, 1:]]))
    if np.all(np.isnan(c2[:9])) or np.all(np.isnan(c2[9:])): return np.nan, np.nan
    return float(np.nanmin(c2[9:])), float(np.nanmin(c2[:9]))


def motion_split(F, g, R, Ps, LAW, MM):
    """MOTION-DRIVEN SPLIT (one-object rule: split adjacent regions that move differently). A region that is not moving but shares a
    boundary (>= SPLMIN px) with a moving region is cut, near the mover (zone = mover dilated by 2 SPG), into compact pieces that follow
    colour edges; each piece is matched under the neighbour's law and under the region's static law at every lag: pieces whose
    neighbour-law cost beats static by >= DJ at >= 2 lags (both sides when both exist) and never the reverse become MOVING regions with
    the neighbour's law; pieces with the reverse evidence are static; the others unknown (never evidence; may join by enclosure).
    Only done when at least one piece moves; the largest non-moving piece keeps the region id."""
    mov = [r for r, L in LAW.items() if L[0] == 'm']
    if not mov: return R, 0
    A = H * W; d = F.get(g); img8 = np.clip(d['Lab'], 0, 255).astype(np.uint8); lab = R['lab'].copy(); nxt = R['n']; done = set(); NL = {}
    for (i, j), (l, stp) in sorted(R['adj'].items(), key=lambda t: -t[1][0]):
        for u, mv in ((i, j), (j, i)):
            if mv not in mov or u in done or LAW.get(u, ('u',))[0] == 'm' or l < PR['SPLMIN']: continue
            if not (2 * PR['SMINA'] <= R['cnt'][u] <= PR['MAXOBJA'] * A): continue
            done.add(u); mu = R['lab'] == u
            zone = cv2.dilate((R['lab'] == mv).astype(np.uint8), np.ones((2 * PR['SPG'] + 1, 2 * PR['SPG'] + 1), np.uint8)) > 0
            pl, (y0, x0) = pieces(mu, img8, zone)
            if pl is None: continue
            HS = {k: static_law(F, g, u, P) for k, P in Ps.items()}; gv = LAW[mv][1]; cat = {}
            for p in range(2, int(pl.max()) + 1):
                pm = np.zeros((H, W), bool); pm[y0:y0 + pl.shape[0], x0:x0 + pl.shape[1]] = pl == p
                if not pm.any(): continue
                ev = []; co = []
                for k, P in Ps.items():
                    if HS[k] is None: continue
                    c, cs_ = piece_cost(F, g, pm, P, HS[k], gv[0] * k, gv[1] * k)
                    if not (c == c and cs_ == cs_): continue
                    if c <= cs_ - PR['DJ']: ev.append(k)
                    elif c > cs_ + PR['DJ']: co.append(k)
                sides = (any(k > 0 for k in ev) or not any(k > 0 for k in Ps)) and (any(k < 0 for k in ev) or not any(k < 0 for k in Ps))
                cat[p] = ('m' if (len(ev) >= 2 and not co and sides) else 's' if (len(co) >= 2 and not ev) else 'u', pm, len(ev), len(co))
            if not any(c[0] == 'm' for c in cat.values()): continue
            rest = np.zeros((H, W), bool); rest[y0:y0 + pl.shape[0], x0:x0 + pl.shape[1]] = pl == 1
            keep = None if rest.any() else max((p for p in cat if cat[p][0] != 'm'), key=lambda p: cat[p][1].sum(), default=None)
            if keep is None and not rest.any():
                keep = max(cat, key=lambda p: cat[p][1].sum())
            for p, (c, pm, ne, nc) in cat.items():
                if p == keep:
                    LAW[u] = (c, gv if c == 'm' else (0.0, 0.0), 0.0, 0.0, dict(split=int(u), ev=ne, co=nc)); continue
                lab[pm] = nxt; NL[nxt] = (c, gv if c == 'm' else (0.0, 0.0), 0.0, 0.0, dict(split=int(u), ev=ne, co=nc)); nxt += 1
            if rest.any() and keep is None:
                LAW[u] = ('u', (0.0, 0.0), 0.0, 0.0, dict(split=int(u), rest=1))
    if nxt == R['n']: return R, 0
    R2 = stats(lab, d['Lab']); R2['atoms'] = R['atoms']; R2['lab0'] = R.get('lab0')
    assert R2['n'] == nxt
    d['reg'] = R2
    for kk in [kk for kk in d if isinstance(kk, tuple) and kk[0] in ('pts', 'ring', 'slaw') and kk[1] in done]: d.pop(kk)
    LAW.update(NL)
    for r in NL: MM[r] = {}
    return R2, nxt - R['n']


# ----------------------------------------------------------------------------------------------------------- one frame
def frame(F, g, excl, seedm=None):
    t0 = time.time(); R = regions(F, g); ST['t_reg'] += time.time() - t0
    t0 = time.time(); Ps = {}
    for k in PR['LAGS']:
        for s in (1, -1):
            P = pair(F, g, s * k, excl)
            if P is not None: Ps[s * k] = P
    ST['t_pair'] += time.time() - t0; t0 = time.time()
    n = R['n']; A = H * W; MM = {r: {} for r in range(n) if R['cnt'][r] <= PR['MAXA'] * A}   # guard: > MAXA of the image = background
    L1, L2 = list(PR['LAGS'][0::2]), list(PR['LAGS'][1::2])
    match_pass(F, g, Ps, list(MM), L1, MM, True)
    # lags 4 / 16 only for regions not settled by lags 2 / 8 (any moving lag or a testable unknown)
    c2 = [r for r, M in MM.items() if any(x['v'] == 'm' or (x['v'] == 'u' and x.get('why') not in ('flat', 'vis')) for x in M.values())]
    match_pass(F, g, Ps, c2, L2, MM, False)
    ST['t_match'] += time.time() - t0; t0 = time.time()
    LAW = {}
    for r, M in MM.items():
        vv = region_law(M)
        if vv[0] == 'u' and seedm is not None and vv[4] is not None:
            # SEED: under an old-chain mask one moving lag per side suffices (union with evidence)
            frac = seedm[R['lab'] == r].mean()
            if frac >= 0.5:
                mv = vv[4]['mv']; ks = list(M)
                if (any(k > 0 for k in mv) or not any(k > 0 for k in ks)) and (any(k < 0 for k in mv) or not any(k < 0 for k in ks)) and len(vv[4]['st']) == 0 \
                        and np.hypot(*vv[1]) * max(abs(k) for k in ks) >= PR['DMIN16']:
                    vv = ('m',) + vv[1:4] + (dict(vv[4], seed=1),)
        LAW[r] = vv
    if PR['SPL']:
        R, nsp = motion_split(F, g, R, Ps, LAW, MM); n = R['n']
    # grouping (union-find)
    par = list(range(n))
    def fd(i):
        while par[i] != i: par[i] = par[par[i]]; i = par[i]
        return i
    mov = {r for r, L in LAW.items() if L[0] == 'm'}
    for (i, j), (l, stp) in R['adj'].items():
        if i in mov and j in mov:
            vi, vj = np.array(LAW[i][1]), np.array(LAW[j][1]); dv = np.linalg.norm(vi - vj); sp = max(np.linalg.norm(vi), np.linalg.norm(vj))
            same = dv <= PR['VA'] or dv <= PR['VR'] * sp
            if not same:
                # deforming part: relative displacement bounded over lags (does not grow with lag)
                ks = sorted(set(MM.get(i, {})) & set(MM.get(j, {}))); rel = []
                for k in ks:
                    if MM.get(i, {}).get(k, {}).get('v') == 'm' and MM.get(j, {}).get(k, {}).get('v') == 'm':
                        rel.append((abs(k), np.hypot(MM[i][k]['d'][0] - MM[j][k]['d'][0], MM[i][k]['d'][1] - MM[j][k]['d'][1])))
                if len(rel) >= 3:
                    rel.sort(); sm = np.mean([x for k, x in rel if k <= 4] or [rel[0][1]]); lg = np.mean([x for k, x in rel if k >= 8] or [rel[-1][1]])
                    same = lg <= max(1.5 * sm, 2.0) and l >= 4
            if same: par[fd(i)] = fd(j)
    # unknown regions joining a moving neighbour (evidence or enclosure)
    changed = True; it = 0; joined = {}
    while changed and it < 3:
        changed = False; it += 1
        grp = {}
        for r in range(n):
            if fd(r) in {fd(m_) for m_ in mov}: grp.setdefault(fd(r), set()).add(r)
        gof = {r: fd(r) for rs in grp.values() for r in rs}
        for (i, j), (l, stp) in R['adj'].items():
            for u_, m_ in ((i, j), (j, i)):
                if m_ not in gof or u_ in gof or u_ not in LAW or LAW[u_][0] != 'u': continue
                if R['cnt'][u_] > PR['MAXOBJA'] * A: continue
                gv = LAW[m_][1]; ev = 0; contra = 0
                for k, P in Ps.items():
                    c, cs_ = law_cost(F, g, u_, P, gv[0] * k, gv[1] * k)
                    if not (c == c and cs_ == cs_): continue
                    if c <= cs_ - PR['DJ']: ev += 1
                    elif c > cs_ + PR['DJ']: contra += 1
                onb = sum(ll for (a_, b_), (ll, _) in R['adj'].items() if (a_ == u_ and gof.get(b_) == gof[m_]) or (b_ == u_ and gof.get(a_) == gof[m_]))
                enc = onb / max(R['per'][u_], 1)
                if (ev >= 2 and contra == 0) or (enc >= PR['ENC'] and contra <= ev):
                    par[fd(u_)] = fd(m_); gof[u_] = gof[m_]; joined[u_] = (ev, contra, round(enc, 2)); changed = True
    objs = {}
    for r in range(n):
        rt = fd(r)
        if any(fd(m_) == rt for m_ in mov): objs.setdefault(rt, []).append(r)
    out = []
    for rt, rs in objs.items():
        m = np.isin(R['lab'], rs)
        nmv = sum(1 for r in rs if r in mov); amv = sum(R['cnt'][r] for r in rs if r in mov)
        if amv < PR['SMINA']: continue
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0
        vs = np.array([LAW[r][1] for r in rs if r in mov]); wts = np.array([R['cnt'][r] for r in rs if r in mov])
        v = (vs * wts[:, None]).sum(0) / wts.sum()
        la = [r for r in rs if r in mov]
        mode = 'translation'
        if any(LAW[r][4] and LAW[r][4].get('okS') and not LAW[r][4].get('okT') for r in la): mode = 'scale'
        elif any(LAW[r][4] and LAW[r][4].get('okR') and not LAW[r][4].get('okT') for r in la): mode = 'rotation'
        out.append(dict(mask=m, regs=rs, nmv=nmv, amv=float(amv), v=(float(v[0]), float(v[1])), mode=mode))
    ST['t_grp'] += time.time() - t0; ST['frames'] += 1
    return out, dict(LAW=LAW, MM=MM, joined=joined)


# ----------------------------------------------------------------------------------------------------------- tracks + hold
def warp_prev(F, m, f0, f1, v):
    Rr, _ = F.clip.rel(f0, f1); K = C.M.KH; Hr = K @ Rr @ np.linalg.inv(K)
    T = np.array([[1, 0, v[0] * (f1 - f0)], [0, 1, v[1] * (f1 - f0)], [0, 0, 1.0]])
    return cv2.warpPerspective(m.astype(np.uint8), Hr @ T, (W, H), flags=cv2.INTER_NEAREST) > 0


def colhist(Lab, m):
    q = np.clip((Lab[m] / np.array([256 / 8, 256 / 8, 256 / 8])).astype(int), 0, 7); h = np.bincount(q[:, 0] * 64 + q[:, 1] * 8 + q[:, 2], minlength=512).astype(float)
    return np.sqrt(h / max(h.sum(), 1))


def run_chunk(F, tag, a, b, seed=None, dbgw=None):
    """per-frame detection over a..b, then linking, confirmation and hold. Returns {f: [(id, mask)]}, track log, debug."""
    dets = {}; excl = np.zeros((H, W), bool); DB = {}
    for g in range(a, b + 1):
        sm = seed.get(g) if seed is not None else None
        objs, info = frame(F, g, excl, sm)
        dets[g] = objs; excl = np.zeros((H, W), bool)
        for o in objs: excl |= cv2.dilate(o['mask'].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        if dbgw is not None and dbgw(g): DB[g] = dict(lab=regions(F, g)['lab'], lab0=regions(F, g).get('lab0'), LAW={r: L[:4] for r, L in info['LAW'].items()}, objs=[(o['regs'], o['v'], o['mode']) for o in objs], joined=info['joined'])
        for k in [k for k in F.get(g) if isinstance(k, tuple) and k[0] in ('pts', 'pair', 'ring', 'slaw')]: F.get(g).pop(k)
    # link
    tracks = []; last = {}
    for g in range(a, b + 1):
        used = set()
        for o in dets[g]:
            best, bi = 0.0, None
            for ti, tr in enumerate(tracks):
                if ti in used or g - tr['lastf'] > 3: continue
                wm = warp_prev(F, tr['masks'][tr['lastf']], tr['lastf'], g, tr['v'])
                iou = (wm & o['mask']).sum() / max((wm | o['mask']).sum(), 1)
                if iou > best: best, bi = iou, ti
            if bi is not None and best >= PR['IOU']:
                tr = tracks[bi]; used.add(bi)
            else:
                tr = dict(masks={}, mov=[], lastf=g, v=o['v'], mode={}); tracks.append(tr); used.add(len(tracks) - 1)
            tr['masks'][g] = o['mask']; tr['mov'].append(g); tr['lastf'] = g; tr['v'] = o['v']; tr['mode'][g] = o['mode']
    out = {g: [] for g in range(a, b + 1)}; logs = []
    T = F.clip.T
    for ti, tr in enumerate(tracks):
        mv = sorted(tr['mov'])
        conf = any(sum(1 for x in mv if f0 <= x < f0 + PR['CFW']) >= PR['NCF'] for f0 in mv)
        if not conf: logs.append(dict(tag=tag, tr=ti, conf=0, f0=mv[0], n=len(mv))); continue
        for g in mv: out[g].append((ti, tr['masks'][g]))
        # hold after the last moving frame (and in gaps) carried by regions
        held = 0; why = 'end'
        gaps = [(mv[i], mv[i + 1]) for i in range(len(mv) - 1) if mv[i + 1] - mv[i] > 1] + [(mv[-1], b + 1)]
        for f0, f1 in gaps:
            m = tr['masks'][f0]; hc = colhist(F.get(f0)['Lab'], m); cur = m
            for g in range(f0 + 1, f1):
                if T[g] - T[f0] > PR['HOLD']: why = 'time'; break
                wm = warp_prev(F, cur, g - 1, g, (0.0, 0.0)); R = regions(F, g); lab = R['lab']
                cov = np.bincount(lab[wm], minlength=R['n']) / np.maximum(R['cnt'], 1)
                rs = [r for r in range(R['n']) if cov[r] >= PR['HC'] and R['cnt'][r] <= 2.5 * max(m.sum(), 1)]
                nm = np.isin(lab, rs) if rs else np.zeros((H, W), bool)
                if nm.sum() < PR['SMINA'] or np.linalg.norm(colhist(F.get(g)['Lab'], nm) - hc) / np.sqrt(2) > PR['HCOL']: why = 'slid'; break
                cur = nm; out[g].append((ti + 100000, nm)); held += 1
        modes = {}
        for x in tr['mode'].values(): modes[x] = modes.get(x, 0) + 1
        logs.append(dict(tag=tag, tr=ti, conf=1, f0=mv[0], f1=mv[-1], n=len(mv), held=held, why=why, modes=modes))
    return out, logs, DB


def watch_set():
    w = {}
    for it in [x for x in os.environ.get('WATCH', '').split(';') if x]:
        t, rg = it.split(':'); a, b = rg.split('-'); w.setdefault(t, []).append((int(a), int(b)))
    return w


def main():
    st, tags = sys.argv[1], sys.argv[2:]
    IN, OUT = os.environ['IN'], os.environ['OUT']; os.makedirs(OUT, exist_ok=True)
    dl = open(os.environ.get('DLOG', f'{OUT}/det80.jsonl'), 'a'); WS = watch_set(); DBD = os.environ.get('DBG80'); tt = time.time(); nfr = 0
    ONLY = os.environ.get('ONLY')      # 'a-b' restricts to chunks overlapping this frame range (dev drawings)
    for tag in tags:
        clip = C.clip_of(st, tag); pal = TX.palette(clip); F = Frames(clip, pal); t1 = time.time(); nf = 0
        for fn in sorted(glob.glob(f'{IN}/{tag}_*.pkl')):
            A = pickle.load(open(fn, 'rb')); a, b = A['a'], A['b']
            if ONLY:
                oa, ob = map(int, ONLY.split('-')); a, b = max(a, oa), min(b, ob)
                if a > b: continue
            seed = None
            if PR['SEED']:
                seed = {f: np.any([C.up(p) for _, p in v], 0) if v else np.zeros((H, W), bool) for f, v in A['frames'].items()}
            wf = (lambda g: any(a0 <= g <= b0 for a0, b0 in WS.get(tag, []))) if DBD else None
            out, logs, DB = run_chunk(F, tag, a, b, seed, wf)
            nf += b - a + 1
            for l in logs: dl.write(json.dumps(l) + '\n')
            fr = {g: [(int(i), np.packbits(m.ravel())) for i, m in v] for g, v in out.items()}
            Bd = dict(tag=A['tag'] if 'tag' in A else tag, a=a, b=b, frames=fr, objs={}, logs=[], det80=dict(PR))
            pickle.dump(Bd, open(f'{OUT}/{os.path.basename(fn)}', 'wb'))
            if DBD and DB:
                os.makedirs(DBD, exist_ok=True); pickle.dump(DB, open(f'{DBD}/{tag}_{a}_{b}.pkl', 'wb'))
            F.c.clear()
        nfr += nf
        with open(f'{OUT}/time80_{tag}.txt', 'w') as fh: fh.write(f'{time.time() - t1:.2f} {nf}\n')
        print(f'{tag} {nf} frames {time.time() - t1:.0f} s {json.dumps({k: round(v, 1) for k, v in ST.items()})}', flush=True)
    print(f'det80 {st} {len(tags)} tags {nfr} frames {time.time() - tt:.0f} s', flush=True)


if __name__ == '__main__':
    main()
