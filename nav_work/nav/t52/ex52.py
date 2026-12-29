"""t52/ex52.py: "explain the video" layer (design 055, T52). No NN, no depth, no rigid 3D; half res (320x180 portrait); offline.
A HYPOTHESIS = one candidate outline H (bool mask) at frame r. It is scored by how well a layered model predicts frame r from the
frames r+k (k in LAGS, both directions, every frame pre-warped by the sensor rotation):
  background pixels (outside H): predicted by the EGO field B_k = robust smooth field of the measured flow from the surroundings
      (normalised convolution, H excluded -> parallax handled locally, without depth); inside H it is extrapolated from around H;
  hypothesis pixels: predicted by H's OWN motion O_k (robust affine/quadratic fit of the flow on H's textured pixels, one fit per lag:
      smooth, not linear in the lag -> spinning / turning objects are fine);
  occlusion: H moved to frame k (forward splat by O_k) covers background; a background pixel covered at lag k is not judged at k
      (it is judged on the lags where it is visible: revealed background must match what was seen before it was covered);
      behind-consistency: the background behind H at r, seen at r-k and r+k where uncovered, must agree (static background).
  E(H) = sum robust photometric residual (per pixel mean over usable lags; no usable lag = U) + WBEH * behind residual
         + LAMB * contrast-weighted boundary length + MU.   gain = E(static: no H) - E(H).
Candidate outlines come from a graph cut on colour superpixels (zones x grid) with unary = own-motion cost - background cost and a
contrast-sensitive boundary term, for several seed motions (T51 bodies, carried outline, short-lag motion-evidence components).
Edge ownership is not decided a priori: it falls out of which hypothesis explains the frames best."""
import os, sys
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t51'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/seg44')
import numpy as np, cv2, networkx as nx
from networkx.algorithms.flow import boykov_kolmogorov
import ref46 as M, ref47 as Q, core51 as C
H, W = M.H, M.W
XP = dict(LAGS=(-8, -6, -4, -3, -2, -1, 1, 2, 3, 4, 6, 8), EVL=4, SB=28.0, RS=6.0, RG=0.6, U=0.25, LAMB=0.35, MU=20.0, WBEH=0.25,
          GRID=12, MINV=30, HP=4.0, ECCIT=40, ECCMIN=0.5, NBMAX=0.15, NFIT=60, SPREAD=0.4, OWN='nc', OWNS=12.0, OWNX=1, NITER=2, ZSN=0.5, ZMAX=0.4, EVZ=3.0, GTEX=4.0, CUTL=(0.5,), AREA=0.0, OCC=30.0, OCCF=0.1, ROI=41, G0=60.0, GREL=0.0)
XX, YY = M.XX, M.YY
_FD = {}


def frame_data(clip, r):
    """per frame: image, gradient, and per lag k: rotation-prewarped image of r+k, DIS flow r->r+k (prewarped), valid, in-bounds"""
    key = (clip.tag, r)
    if key in _FD: return _FD[key]
    Ir = clip.img(r); I = Ir.astype(np.float32); Gr = M.gray(Ir)
    gx = cv2.Sobel(I, cv2.CV_32F, 1, 0, ksize=3) / 8; gy = cv2.Sobel(I, cv2.CV_32F, 0, 1, ksize=3) / 8
    g = np.sqrt(gx ** 2 + gy ** 2).max(-1)
    fn = f'{C.CACHE48}/{clip.tag}_{r:06d}.raw.npz'; R = C._load(fn) if os.path.exists(fn) else None; ks = list(R['ks']) if R else []
    lags = {}
    for L in XP['LAGS']:
        k = r + L
        if not (0 <= k < clip.n): continue
        Hm = C._hom(clip, r, k)
        Ikw = cv2.warpPerspective(clip.img(k), Hm, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        inb = cv2.warpPerspective(np.ones((H, W), np.uint8), Hm, (W, H), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP) > 0
        if k in ks:
            i = ks.index(k); fl = R['fl'][i].astype(np.float32); v = C._valid(fl, R['ph'][i], R['inb'][i])
        else:
            fl, ph, inb2 = C._flow(clip, r, k, Ir, Gr); fl = fl.astype(np.float32); v = C._valid(fl, ph, inb2)
        Rk, tk = clip.rel(r, k); e = M.KH @ Rk.T @ tk
        sk = np.dstack([e[0] - XX * e[2], e[1] - YY * e[2]]).astype(np.float32)
        lags[L] = dict(fl=fl, v=v & (g >= XP['GTEX']), Ik=_hp(Ikw.astype(np.float32)), inb=inb, s=sk)
    lab, edge = Q.zones(dict(l1=M.struct(Ir)[0]))
    D = dict(r=r, I=_hp(I), I0=I, g=g, lags=lags, lab=lab, edge=edge)
    _FD[key] = D
    if len(_FD) > 24: _FD.pop(next(iter(_FD)))
    return D


def _hp(I):
    """high-pass image (local mean removed): shading / lighting changes of a turning face are low-frequency and not judged"""
    return I - cv2.GaussianBlur(I, (0, 0), XP['HP']) if XP['HP'] > 0 else I


# ---------------------------------------------------------------- fields
def _nc(fl, w, s):
    """normalised convolution at quarter res (fast), robust fallback to wider kernels / global median"""
    q = 4; h, ww = H // q, W // q
    fs = cv2.resize(fl * w[..., None], (ww, h), interpolation=cv2.INTER_AREA); ws = cv2.resize(w, (ww, h), interpolation=cv2.INTER_AREA)
    out = None
    for sc in (1, 3):
        sg = s * sc / q
        num = cv2.GaussianBlur(fs, (0, 0), sg); den = cv2.GaussianBlur(ws, (0, 0), sg)
        f = num / np.maximum(den, 1e-6)[..., None]
        if out is None: out = f; ok = den > 0.02
        else: out = np.where(ok[..., None], out, f); ok = ok | (den > 0.002)
    if not ok.all():
        med = np.array([np.median(fl[..., c][w > 0]) if (w > 0).any() else 0.0 for c in range(2)], np.float32)
        out = np.where(ok[..., None], out, med)
    return cv2.resize(out, (W, H), interpolation=cv2.INTER_LINEAR)


_RB = None


def _rotbasis():
    global _RB
    if _RB is None:
        f = M.KH[0, 0]; x = (XX - M.KH[0, 2]) / f; y = (YY - M.KH[1, 2]) / f
        _RB = np.stack([np.dstack([f * x * y, f * (1 + y * y)]), np.dstack([-f * (1 + x * x), -f * x * y]), np.dstack([f * y, -f * x])]).astype(np.float32)
    return _RB


def static_fit(D):
    """STATIC explanation of every pixel without depth: flow_k(p) = small rotation residual of lag k (3 params, robust, whole image)
    + a(p) * s_k(p), s_k = image direction of the sensor translation, a(p) >= 0 = the pixel's own nuisance gain shared by all lags
    (never used as a depth value). A static surface at any depth fits with one a(p); a mover generally does not (wrong direction or a
    lag profile that is not the camera's own rhythm)."""
    if 'a' in D: return
    Ls = list(D['lags']); RB = _rotbasis()
    FL = np.stack([D['lags'][L]['fl'] for L in Ls]); V = np.stack([D['lags'][L]['v'] for L in Ls]).astype(np.float32)
    SK = np.stack([D['lags'][L]['s'] for L in Ls]); SIG2 = M.P['SIG0'] ** 2 + (M.P['REL'] * np.hypot(FL[..., 0], FL[..., 1])) ** 2 + 0.1
    om = np.zeros((len(Ls), 3), np.float32); w = V.copy(); a = np.zeros((H, W), np.float32)
    sub = (slice(None), slice(2, H - 2, 3), slice(2, W - 2, 3))
    for it in range(4):
        rot = np.einsum('lc,chwd->lhwd', om, RB)
        R = FL - rot
        num = (w * (R * SK).sum(-1) / SIG2).sum(0); den = (w * (SK * SK).sum(-1) / SIG2).sum(0)
        a = np.maximum(num / np.maximum(den, 1e-9), 0) * (den > 1e-9)
        res = FL - rot - a[None, ..., None] * SK
        z = np.hypot(res[..., 0], res[..., 1]) / np.sqrt(SIG2)
        w = V / (1 + (z / 2.5) ** 2)
        # per-lag rotation residual from the remaining flow (robust, subsampled)
        R2 = FL - a[None, ..., None] * SK
        for i in range(len(Ls)):
            ww = w[i][sub[1:]].ravel(); 
            if ww.sum() < 50: continue
            A = RB[:, sub[1], sub[2]].reshape(3, -1, 2).transpose(1, 2, 0).reshape(-1, 3)
            bvec = R2[i][sub[1:]].reshape(-1); wv = np.repeat(ww, 2)
            sol, *_ = np.linalg.lstsq(A * wv[:, None], bvec * wv, rcond=None)
            om[i] = np.clip(sol, -0.05, 0.05)
    nval = V.sum(0)
    D['a'] = a; D['aw'] = (nval >= 3) & (den > 1e-9); D['om'] = dict(zip(Ls, om)); D['zst'] = dict(zip(Ls, z))


def _nc1(a, w, sig):
    num = cv2.GaussianBlur(a * w, (0, 0), sig); den = cv2.GaussianBlur(w, (0, 0), sig)
    return num / np.maximum(den, 1e-6), den


def bg_field(D, excl=None):
    """{k: STATIC background field}: rotation residual + a(p) s_k(p); a(p) from the pixel's own flows where it is textured (outside
    excl), elsewhere filled from the surroundings (normalised convolution, finest scale with support): parallax handled locally"""
    static_fit(D)
    key = None if excl is None or not excl.any() else excl.tobytes().__hash__()
    cache = D.setdefault('bgc', {})
    if key in cache: return cache[key]
    w = D['aw'].astype(np.float32)
    if key is not None: w[cv2.dilate(excl.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0] = 0
    af = D['a'] * (w > 0); done = w > 0; fsc = np.where(done, 0, 999).astype(np.float32)
    for sg in (3.0, 10.0, 30.0, 90.0):
        v, den = _nc1(D['a'], w, sg); u = ~done & (den > 0.02); af[u] = v[u]; done |= u; fsc[u] = sg
    RB = _rotbasis(); out = {}
    for L, d in D['lags'].items():
        out[L] = (np.einsum('c,chwd->hwd', D['om'][L], RB) + af[..., None] * d['s']).astype(np.float32)
    out['fsc'] = fsc
    if len(cache) > 40: cache.clear()
    cache[key] = out
    return out


def obj_field(D, Hm):
    """{k: own motion of H as a 3x3 homography r -> r+k} (a planar face under any motion is a homography; several faces / smooth
    deformation stay close at half res). Init per lag from the valid flow on H's textured pixels (RANSAC), else from the nearest
    lag that has one; then refined by ECC on the high-pass images inside H (dilated 2: its outline edges are part of it);
    kept if the ECC correlation >= ECCMIN. One fit per lag: smooth, not linear in the lag. None if no lag fits."""
    ys, xs = np.nonzero(Hm)
    if len(ys) < XP['MINV']: return None
    msk = (cv2.dilate(Hm.astype(np.uint8), np.ones((5, 5), np.uint8)) * 255)
    tpl = D.setdefault('gh', cv2.cvtColor(np.clip(D['I'] + 128, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32))
    init = {}
    for L, d in D['lags'].items():
        sel = d['v'][ys, xs]
        if sel.sum() < XP['MINV']: continue
        src = np.stack([xs[sel], ys[sel]], 1).astype(np.float32); dst = src + d['fl'][ys[sel], xs[sel]]
        Hh, inl = cv2.findHomography(src, dst, cv2.RANSAC, 1.5) if len(src) >= 12 else (None, None)
        if Hh is None or inl.mean() < 0.5 or sel.sum() < XP['NFIT']: continue
        ii = inl.ravel() > 0   # reliability (fixed before looking at the result): inliers spread over H, not one corner
        if np.ptp(src[ii, 0]) >= XP['SPREAD'] * np.ptp(xs) and np.ptp(src[ii, 1]) >= XP['SPREAD'] * np.ptp(ys): init[L] = Hh
    out = {}; cr = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, XP['ECCIT'], 1e-4)
    for L in sorted(D['lags'], key=abs):
        d = D['lags'][L]
        if L in init: w0 = init[L]
        else:
            nb = [l for l in list(out) + list(init) if np.sign(l) == np.sign(L)]
            if not nb: continue
            l = min(nb, key=lambda l: abs(abs(l) - abs(L))); w0 = out[l][0] if l in out else init[l]
        if 'gk' not in d: d['gk'] = cv2.cvtColor(np.clip(d['Ik'] + 128, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
        w = w0.astype(np.float32).copy()
        try:
            cc, w = cv2.findTransformECC(tpl, d['gk'], w, cv2.MOTION_HOMOGRAPHY, cr, msk, 3)
        except cv2.error:
            cc = 0.0
        # keep whichever explains H's own pixels best (ECC can drift on textureless faces): RANSAC init, ECC, neighbour-lag init
        opts = [w0] + ([w.astype(np.float64)] if cc >= XP['ECCMIN'] else [])
        best = None
        for o in opts:
            rho, ok, _ = lag_cost(D, L, eval_field((o, 'H')))
            c = float((rho * ok)[Hm].sum() + XP['U'] * (~ok)[Hm].sum()) / len(ys)
            if best is None or c < best[0]: best = (c, o)
        if L in init or best[0] <= XP['NBMAX']: out[L] = (best[1], 'H')
    return out or None


def obj_field_nc(D, Hm):
    """{k: own field of H}: smooth field of H's OWN measured flow only (normalised convolution restricted to H, robust, finest scale
    with support; H pixels without support filled from coarser scales of H's flow). A lag with < NFIT valid H pixels, or whose
    valid pixels cover < SPREAD of H's extent, is unknown (cannot tell)."""
    ys, xs = np.nonzero(Hm)
    if len(ys) < XP['MINV']: return None
    out = {}; hm = Hm.astype(np.float32)
    for L, d in D['lags'].items():
        v = d['v'] & Hm; n = int(v.sum())
        if n < XP['NFIT']: continue
        vy, vx = np.nonzero(v)
        if np.ptp(vx) < XP['SPREAD'] * np.ptp(xs) or np.ptp(vy) < XP['SPREAD'] * np.ptp(ys): continue
        w = v.astype(np.float32); fl = d['fl']; q = 4; sh = (W // q, H // q)
        for it in range(2):
            fq = cv2.resize(fl * w[..., None], sh, interpolation=cv2.INTER_AREA); wq = cv2.resize(w, sh, interpolation=cv2.INTER_AREA)
            fo = np.zeros((H // q, W // q, 2), np.float32); done = np.zeros((H // q, W // q), bool)
            for sg in (XP['OWNS'], 3 * XP['OWNS'], 9 * XP['OWNS']):
                num = cv2.GaussianBlur(fq, (0, 0), sg / q); den = cv2.GaussianBlur(wq, (0, 0), sg / q)
                u = ~done & (den > 0.002); fo[u] = num[u] / den[u][:, None]; done |= u
            fo[~done] = np.median(fl[v], 0)
            fo = cv2.resize(fo, (W, H), interpolation=cv2.INTER_LINEAR)
            if it == 0:
                sig = np.sqrt(M.P['SIG0'] ** 2 + (M.P['REL'] * np.hypot(fl[..., 0], fl[..., 1])) ** 2)
                rr = np.hypot(*(fl - fo).transpose(2, 0, 1)) / sig; w = v / (1 + (rr / 3) ** 2)
        if XP['OWNX']:
            # outside H (dilated) the own field is extrapolated by H's robust AFFINE motion (a turning body keeps turning across its
            # other faces), not by the nearest flow
            A = np.stack([np.ones(n, np.float32), (vx - W / 2) / 100.0, (vy - H / 2) / 100.0], 1); ww = w[vy, vx]
            p_, *_ = np.linalg.lstsq(A * ww[:, None], fl[vy, vx] * ww[:, None], rcond=None)
            fa = (p_[0][None, None] + p_[1][None, None] * ((XX - W / 2) / 100.0)[..., None] + p_[2][None, None] * ((YY - H / 2) / 100.0)[..., None]).astype(np.float32)
            near = cv2.dilate(Hm.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
            fo = np.where(near[..., None], fo, fa)
        out[L] = (fo, 'F')
    return out or None


def eval_field(pq, shape_mask=None):
    if pq[1] == 'F': return pq[0]
    Hh = pq[0]
    q0 = Hh[0, 0] * XX + Hh[0, 1] * YY + Hh[0, 2]; q1 = Hh[1, 0] * XX + Hh[1, 1] * YY + Hh[1, 2]; q2 = Hh[2, 0] * XX + Hh[2, 1] * YY + Hh[2, 2]
    q2 = np.where(np.abs(q2) < 1e-6, 1e-6, q2)
    return np.dstack([q0 / q2 - XX, q1 / q2 - YY]).astype(np.float32)


# ---------------------------------------------------------------- photometric cost
def lag_cost(D, L, fld):
    d = D['lags'][L]; mx = XX + fld[..., 0]; my = YY + fld[..., 1]
    pred = cv2.remap(d['Ik'], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    inb = cv2.remap(d['inb'].astype(np.uint8), mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
    ok = inb & (mx >= 1) & (mx <= W - 2) & (my >= 1) & (my <= H - 2)
    dd = np.abs(D['I'] - pred).max(-1); s = XP['RS'] + XP['RG'] * D['g']
    return np.minimum((dd / s) ** 2, 9.0) / 9.0, ok, pred


def splat(Hm, fld):
    ys, xs = np.nonzero(Hm)
    x = np.round(xs + fld[ys, xs, 0]).astype(int); y = np.round(ys + fld[ys, xs, 1]).astype(int)
    k = (x >= 0) & (x < W) & (y >= 0) & (y < H); m = np.zeros((H, W), np.uint8); m[y[k], x[k]] = 1
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0


def boundary_cost(D, Hm):
    I = D['I0']; beta = D.setdefault('beta', float(np.mean(np.abs(I[1:] - I[:-1]).max(-1) ** 2)) + 1e-3)
    m = Hm.astype(np.int8); c = 0.0
    dv = np.abs(I[1:] - I[:-1]).max(-1); cv = (m[1:] != m[:-1]); c += float(np.exp(-dv[cv] ** 2 / (2 * beta)).sum())
    dh = np.abs(I[:, 1:] - I[:, :-1]).max(-1); ch = (m[:, 1:] != m[:, :-1]); c += float(np.exp(-dh[ch] ** 2 / (2 * beta)).sum())
    return c


def null_energy(D):
    if 'E0' in D: return D['E0']
    bg = bg_field(D, None); S = np.zeros((H, W), np.float32); N = np.zeros((H, W), np.float32)
    D['r0'] = {}
    for L in D['lags']:
        if L == 'fsc': continue
        rho, ok, _ = lag_cost(D, L, bg[L]); S += rho * ok; N += ok; D['r0'][L] = (rho, ok)
    cost = np.where(N > 0, S / np.maximum(N, 1), XP['U'])
    D['E0'] = float(cost.sum()); D['c0'] = cost; D['bg0'] = bg
    return D['E0']


def energy(D, Hm, info=False):
    """full layered explanation energy of hypothesis Hm (occlusion-aware). returns dict(E, gain, ...) or None (no own motion)"""
    E0 = null_energy(D)
    if Hm is None or Hm.sum() < XP['MINV']: return None
    ob = (obj_field_nc if XP['OWN'] == 'nc' else obj_field)(D, Hm)
    if ob is None: return None
    bg = bg_field(D, Hm)
    Sb = np.zeros((H, W), np.float32); Nb = np.zeros((H, W), np.float32); So = np.zeros((H, W), np.float32); No = np.zeros((H, W), np.float32)
    covs = {}; preds = {}; rel = []
    for L in D['lags']:
        rb, okb, pb = lag_cost(D, L, bg[L])
        if L in ob:
            fo = eval_field(ob[L]); ro, oko, _ = lag_cost(D, L, fo)
            Hk = splat(Hm, fo)
            cov = cv2.remap(Hk.astype(np.uint8), XX + bg[L][..., 0], YY + bg[L][..., 1], cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
            So += ro * oko * Hm; No += oko & Hm
            rel.append(float(np.median(np.hypot(*(fo - bg[L])[Hm].T))))
        else:
            # own motion unknown at this lag (no reliable fit): cannot tell -> H's pixels keep the static prediction's cost at this
            # lag (no evidence either way), occlusion unknown, background judged as usual
            cov = np.zeros((H, W), bool); r0, ok0 = D['r0'][L]; So += r0 * ok0 * Hm; No += ok0 & Hm
        use = okb & ~cov & ~Hm; Sb += rb * use; Nb += use
        covs[L] = cov; preds[L] = (pb, okb)
    # behind consistency: background behind H seen at r-k and r+k (both uncovered) must agree
    Sh = np.zeros((H, W), np.float32); Nh = np.zeros((H, W), np.float32); s = XP['RS'] + XP['RG'] * D['g']
    for L in D['lags']:
        if L <= 0 or -L not in D['lags']: continue
        (pa, oa), (pb2, ob2) = preds[L], preds[-L]
        ok = Hm & oa & ob2 & ~covs[L] & ~covs[-L] & (bg['fsc'] <= 3)   # only where the background gain is known from close by
        dd = np.abs(pa - pb2).max(-1); Sh += np.minimum((dd / s) ** 2, 9.0) / 9.0 * ok; Nh += ok
    cost = np.where(Hm, np.where(No > 0, So / np.maximum(No, 1), XP['U']), np.where(Nb > 0, Sb / np.maximum(Nb, 1), XP['U']))
    beh = float((Sh / np.maximum(Nh, 1))[Nh > 0].sum())
    bc = boundary_cost(D, Hm)
    E = float(cost.sum()) + XP['WBEH'] * beh + XP['LAMB'] * bc + XP['MU'] + XP['AREA'] * float(Hm.sum())
    out = dict(E=E, gain=E0 - E, area=int(Hm.sum()), beh=beh, bc=bc, rel=float(np.median(rel)) if rel else 0.0, nl=len(ob),
               unexp=float(((cost > 0.5) & ~Hm).sum()), ob=ob)
    if info: out['cost'] = cost; out['c0'] = D['c0']
    return out


# ---------------------------------------------------------------- motion evidence + candidates
def evidence(D):
    """short-lag motion evidence: per lag |L| <= EVL, the flow residual against the STATIC model (own gain a(p), sensor rhythm),
    each lag judged on its own (smooth, not linear in the lag), accumulated: rms z over valid lags"""
    if 'ev' in D: return D['ev']
    static_fit(D); S = np.zeros((H, W), np.float32); N = np.zeros((H, W), np.float32)
    for L, d in D['lags'].items():
        if abs(L) > XP['EVL']: continue
        S += np.minimum(D['zst'][L], 8) ** 2 * d['v']; N += d['v']
    ev = np.sqrt(S / np.maximum(N, 1)) * (N >= 2)
    D['ev'] = ev
    return ev


def superpixels(D):
    if 'sp' in D: return D['sp']
    lab = D['lab'].copy()
    if (lab == 0).any():
        _, idx = cv2.distanceTransformWithLabels((lab == 0).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        ys, xs = np.nonzero(lab != 0); lut = np.zeros(idx.max() + 1, np.int32); lut[idx[ys, xs]] = lab[ys, xs]; lab = lut[idx]
    g = XP['GRID']; cell = (YY.astype(np.int32) // g) * (W // g + 1) + XX.astype(np.int32) // g
    key = lab.astype(np.int64) * 100000 + cell
    _, sp = np.unique(key, return_inverse=True); sp = sp.reshape(H, W).astype(np.int32)
    n = sp.max() + 1
    I = D['I0']; beta = float(np.mean(np.abs(I[1:] - I[:-1]).max(-1) ** 2)) + 1e-3
    pairs = []
    for a, b, d in ((sp[1:], sp[:-1], np.abs(I[1:] - I[:-1]).max(-1)), (sp[:, 1:], sp[:, :-1], np.abs(I[:, 1:] - I[:, :-1]).max(-1))):
        k = a != b; pa, pb = np.minimum(a[k], b[k]), np.maximum(a[k], b[k]); w = np.exp(-d[k] ** 2 / (2 * beta))
        pairs.append((pa.astype(np.int64) * n + pb, w))
    keys = np.concatenate([p[0] for p in pairs]); ws = np.concatenate([p[1] for p in pairs])
    uk, inv = np.unique(keys, return_inverse=True); wsum = np.bincount(inv, ws)
    D['sp'] = (sp, n, uk // n, uk % n, wsum)
    return D['sp']


def unary(D, seed):
    """per pixel: own-motion cost (seed's field) - background cost (field without the seed), mean over lags; no data -> 0"""
    ob = (obj_field_nc if XP['OWN'] == 'nc' else obj_field)(D, seed)
    if ob is None: return None, None
    bg = bg_field(D, seed); So = np.zeros((H, W), np.float32); No = np.zeros((H, W), np.float32)
    Sb = np.zeros((H, W), np.float32); Nb = np.zeros((H, W), np.float32)
    for L in ob:
        fo = eval_field(ob[L]); ro, oko, _ = lag_cost(D, L, fo); rb, okb, _ = lag_cost(D, L, bg[L])
        # occlusion: a pixel covered at lag L by the seed moved with its own motion is not judged as background at that lag
        cov = cv2.remap(splat(seed, fo).astype(np.uint8), XX + bg[L][..., 0], YY + bg[L][..., 1], cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
        So += ro * oko; No += oko; ub = okb & ~cov; Sb += rb * ub; Nb += ub
    Sd = np.where((No > 0) & (Nb > 0), So / np.maximum(No, 1) - Sb / np.maximum(Nb, 1), 0).astype(np.float32); N = np.ones((H, W), np.float32)
    return Sd / np.maximum(N, 1), ob


def graph_cut(D, u, roi, lam):
    sp, n, pa, pb, wsum = superpixels(D)
    un = np.bincount(sp.ravel(), u.ravel(), minlength=n)
    inroi = np.bincount(sp.ravel(), roi.ravel().astype(float), minlength=n) > 0.5 * np.bincount(sp.ravel(), minlength=n)
    G = nx.DiGraph(); INF = 1e9
    for i in np.nonzero(inroi)[0]:
        if un[i] < 0: G.add_edge('s', i, capacity=float(-un[i]))
        elif un[i] > 0: G.add_edge(i, 't', capacity=float(un[i]))
    for a, b, w in zip(pa, pb, wsum):
        ia, ib = inroi[a], inroi[b]
        if not (ia or ib): continue
        c = float(lam * w)
        if ia and ib: G.add_edge(a, b, capacity=c); G.add_edge(b, a, capacity=c)
        else:   # boundary of the ROI: the outside is background
            i = a if ia else b; G.add_edge(i, 't', capacity=G[i]['t']['capacity'] + c if G.has_edge(i, 't') else c)
    if 's' not in G or 't' not in G: return None
    _, (S, T) = nx.minimum_cut(G, 's', 't', flow_func=boykov_kolmogorov)
    sel = np.zeros(n, bool); sel[[i for i in S if i != 's']] = True
    return sel[sp]


def one_region(m, near):
    """one object rule: keep the connected component that overlaps `near` most; fill holes (not border pockets)"""
    n, lb, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), 8)
    if n <= 1: return None
    ov = np.bincount(lb[near], minlength=n); ov[0] = 0
    k = int(np.argmax(ov)) if ov.max() > 0 else 1 + int(np.argmax(st[1:, 4]))
    m = lb == k
    inv = (~m).astype(np.uint8); nn, l2, s2, _ = cv2.connectedComponentsWithStats(inv, 4)
    for i in range(1, nn):
        x, y, w, h, a = s2[i]
        if not (x == 0 or y == 0 or x + w == W or y + h == H): m |= l2 == i
    return m


def zsnap(D, m):
    """snap a region to whole colour zones: zones >= ZSN covered by it (and not huge), edge pixels between them, one region"""
    lab = D['lab']; n = lab.max() + 1
    cov = np.bincount(lab[m], minlength=n); tot = np.bincount(lab.ravel(), minlength=n)
    keep = (cov >= XP['ZSN'] * tot) & (tot <= XP['ZMAX'] * H * W); keep[0] = False
    z = keep[lab]
    z = cv2.morphologyEx(z.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
    z |= m & (lab == 0) & (cv2.dilate(z.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
    return one_region(z, m) if z.sum() >= XP['MINV'] else None


def candidates(D, seeds, roi):
    """seeds: list of (name, mask). hypotheses = raw seeds + per seed motion and lambda: graph cut, one refit-and-cut iteration
    (GrabCut-like), and the zone-snapped versions of both"""
    out = [(nm, s) for nm, s in seeds if s is not None and s.sum() >= XP['MINV']]
    for nm, s in seeds:
        if s is None or s.sum() < XP['MINV']: continue
        u, ob = unary(D, s)
        if u is None: continue
        for lam in XP['CUTL']:
            m = graph_cut(D, u, roi, lam)
            if m is None or m.sum() < XP['MINV']: continue
            m = one_region(m, cv2.dilate(s.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)
            if m is None or m.sum() < XP['MINV']: continue
            out.append((f'{nm}/cut{lam}', m))
            mi = m
            for it in range(XP['NITER']):
                u2, _ = unary(D, mi)
                if u2 is None: break
                m2 = graph_cut(D, u2, roi, lam)
                if m2 is None or m2.sum() < XP['MINV']: break
                m2 = one_region(m2, mi)
                if m2 is None or m2.sum() < XP['MINV'] or Q.iou(m2, mi) >= 0.95: break
                mi = m2
            if mi is not m: out.append((f'{nm}/cut{lam}i', mi))
            for nm2, mm in list(out[-2:]):
                if not nm2.startswith(f'{nm}/cut{lam}'): continue
                z = zsnap(D, mm)
                if z is not None and Q.iou(z, mm) < 0.95: out.append((nm2 + 'z', z))
    return out


def ev_seeds(D, near, roi):
    """motion-evidence components (short lags) inside roi that touch `near`"""
    ev = evidence(D); mv = ((ev >= XP['EVZ']) & roi).astype(np.uint8)
    mv = cv2.dilate(mv, np.ones((5, 5), np.uint8))
    n, lb, st, _ = cv2.connectedComponentsWithStats(mv, 8)
    nd = cv2.dilate(near.astype(np.uint8), np.ones((31, 31), np.uint8)) > 0
    out = []
    ids = [i for i in range(1, n) if (lb[nd] == i).any() and st[i, 4] >= 40]
    if ids:
        m = np.isin(lb, ids); out.append(('ev', m))
        big = max(ids, key=lambda i: st[i, 4]); out.append(('evbig', lb == big))
    return out


def best_hyp(D, seeds, roi, keep=None):
    """score every candidate; best = among candidates within max(OCC, OCCF x |best gain|) of the best gain, the SMALLEST (Occam: the
    same explanation with fewer pixels; stops slightly larger outlines that only absorb occlusion-zone noise). keep: candidates must
    overlap it (IoU >= 0.2). returns (best, table)"""
    cs = candidates(D, seeds, roi); tab = []
    for nm, m in cs:
        if keep is not None and Q.iou(m, keep) < 0.2 and (m & keep).sum() < 0.5 * keep.sum(): continue   # may grow beyond the carried outline
        e = energy(D, m)
        if e is None: continue
        e['mask'] = m; e['name'] = nm; e['dgain'] = e['gain'] + XP['MU'] + XP['LAMB'] * e['bc']; tab.append(e)
    if not tab: return None, tab
    g = max(e['gain'] for e in tab); tol = max(XP['OCC'], XP['OCCF'] * abs(g))
    best = min([e for e in tab if e['gain'] >= g - tol], key=lambda e: e['area'])
    return best, tab
