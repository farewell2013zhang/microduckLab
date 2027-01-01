"""t79/cov79.py: region-level cover test (T78 item 1, user 2026-12-31) + colour-boundary segmentation + static-law homography.

The whole image changes with camera motion, so 'covered' means 'not explained by the LOCAL STATIC LAW'. The static law g -> g+k is a
homography fitted by RANSAC to DIS flow of textured px in a window around the candidate (candidate excluded, dilated), after the camera
rotation pre-warp (frame g+k resampled into g's coordinates). Then, for each BACKGROUND region R adjacent to the candidate:
  - far edges  = R's boundary px with other background regions, away (> DN px) from the candidate: 3x3 patch match under the static law
                 (+-1 px). R is 'static' when >= FS of them match; < NE far-edge px -> R untestable (uniform surroundings = unknown).
  - near side  = R's px within DN of the candidate. Covered if at g+k they no longer show R's colour but the candidate's colour
                 (the candidate's outline cut R); revealed if px of the candidate's inner band next to R show R's colour at g+k and
                 not the candidate's colours. R vs candidate colour contrast < CT -> cut untestable.
  - T-junction = a boundary line between two static background regions that ends at the candidate contour: its px beyond 2 DN follow the
                 static law while its px within DN are covered by the candidate colour (termination point sliding along the line).
Candidate verdict per lag: 'yes' if >= 2 regions cut or >= 1 sliding T-junction; 'no' if >= NT regions testable (static, contrast) and
none cut (all explained by the static law, nothing cut: e.g. near ground expanding with the camera); else 'unknown' (never evidence).
static_region(): the same law applied to a region INSIDE an output mask (spill rejection, item 1b)."""
import numpy as np, cv2
CP = dict(DN=3, FS=0.6, NE=6, CT=8.0, CUT=0.3, INT=0.1, NT=3, TAU=10.0, MINR=6, WIN=1.0, HMIN=30, HINL=0.3, HTH=1.0, HTHK=0.1, K=8)
_DIS = []
k3 = np.ones((3, 3), np.uint8)


def dil(m, r): return cv2.dilate(m.astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8)) > 0


def segment(L, box, K=None, minr=None):
    """colour-boundary regions of the Lab image L inside box (y0, y1, x0, x1): mean-shift flattening, k-means colour quantisation,
    4-connected components, components < MINR px absorbed by the neighbour sharing the longest boundary. Returns full-size label map
    (-1 outside box)."""
    K = K or CP['K']; minr = minr or CP['MINR']; y0, y1, x0, x1 = box
    c = L[y0:y1, x0:x1]; h, w = c.shape[:2]; lab = -np.ones(L.shape[:2], np.int32)
    if h < 3 or w < 3: return lab
    u8 = np.clip(c, 0, 255).astype(np.uint8)
    f = cv2.pyrMeanShiftFiltering(u8, 4, 10).reshape(-1, 3).astype(np.float32)
    kk = int(min(K, max(2, len(f) // 20)))
    _, q, _ = cv2.kmeans(f, kk, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0), 1, cv2.KMEANS_PP_CENTERS)
    q = q.reshape(h, w); out = np.zeros((h, w), np.int32); nl = 0
    for v in range(kk):
        n, cc = cv2.connectedComponents((q == v).astype(np.uint8), connectivity=4)
        sel = cc > 0; out[sel] = cc[sel] + nl; nl += n - 1
    out -= 1
    for _ in range(3):
        cnt = np.bincount(out.ravel(), minlength=nl); small = np.nonzero(cnt < minr)[0]
        if not len(small): break
        for s in small:
            ms = out == s
            if not ms.any(): continue
            ring = dil(ms, 1) & ~ms; nb = out[ring]
            if len(nb): out[ms] = np.bincount(nb).argmax()
    _, out = np.unique(out, return_inverse=True); lab[y0:y1, x0:x1] = out.reshape(h, w)
    return lab


def static_h(L0, L1w, excl, box, k=8):
    """RANSAC homography of the surroundings (DIS flow L0 -> L1w, textured px inside box, excl removed). Returns (H or None, info)."""
    if not _DIS: _DIS.append(cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM))
    a = np.clip(L0[..., 0], 0, 255).astype(np.uint8); b = np.clip(L1w[..., 0], 0, 255).astype(np.uint8)
    fl = _DIS[0].calc(a, b, None)
    gm = cv2.magnitude(cv2.Sobel(L0[..., 0], cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(L0[..., 0], cv2.CV_32F, 0, 1, ksize=3)) / 8
    y0, y1, x0, x1 = box; use = np.zeros(excl.shape, bool); use[y0:y1, x0:x1] = True; use &= ~excl & (gm >= 2.0)
    yy, xx = np.nonzero(use)
    if len(yy) < CP['HMIN']: return None, 'few'
    if len(yy) > 3000: i_ = np.linspace(0, len(yy) - 1, 3000).astype(int); yy, xx = yy[i_], xx[i_]
    src = np.stack([xx, yy], 1).astype(np.float32); dst = src + fl[yy, xx]
    Hm, inl = cv2.findHomography(src, dst, cv2.RANSAC, float(CP['HTH'] + CP['HTHK'] * abs(k)))
    if Hm is None or inl is None or inl.sum() < CP['HMIN'] or inl.mean() < CP['HINL']: return None, 'noinl'
    return Hm, round(float(inl.mean()), 2)


def hmap(Hm, ys, xs):
    q = Hm @ np.stack([xs.astype(np.float64), ys.astype(np.float64), np.ones(len(xs))]); return q[0] / q[2], q[1] / q[2]


def patch_match(L0, L1w, Hm, ys, xs, tau):
    """3x3 patch at (ys, xs) in L0 vs around H(p) in L1w, best of +-1 px; True where mean Lab distance < tau (None: outside)"""
    h, w = L0.shape[:2]; qx, qy = hmap(Hm, ys, xs); best = np.full(len(ys), np.inf)
    inb = (qx >= 2) & (qx < w - 2) & (qy >= 2) & (qy < h - 2) & (ys >= 1) & (ys < h - 1) & (xs >= 1) & (xs < w - 1)
    qxi = np.clip(np.rint(qx).astype(int), 2, w - 3); qyi = np.clip(np.rint(qy).astype(int), 2, h - 3)
    ysc = np.clip(ys, 1, h - 2); xsc = np.clip(xs, 1, w - 2)
    for sy in (-1, 0, 1):
        for sx in (-1, 0, 1):
            d = 0.0
            for py in (-1, 0, 1):
                for px in (-1, 0, 1):
                    dd = L0[ysc + py, xsc + px] - L1w[qyi + sy + py, qxi + sx + px]; d = d + np.sqrt((dd * dd).sum(-1))
            best = np.minimum(best, d / 9.0)
    return best < tau, inb


def colour_at(L1w, Hm, ys, xs):
    h, w = L1w.shape[:2]; qx, qy = hmap(Hm, ys, xs)
    return L1w[np.clip(np.rint(qy).astype(int), 0, h - 1), np.clip(np.rint(qx).astype(int), 0, w - 1)]


def cover_test(L0, L1w, m, lab, Hm=None, excl=None, tau=None, k=8):
    """candidate mask m (bool, L0 size), region labels lab (-1 = none) at g; L1w = frame g+k in g coordinates (rotation pre-warped).
    Returns (verdict 'yes' / 'no' / 'unknown', info)."""
    tau = tau or CP['TAU']; DN = CP['DN']; ys, xs = np.nonzero(m)
    if len(ys) < 8: return 'unknown', dict(why='small')
    hh, ww = ys.max() - ys.min() + 1, xs.max() - xs.min() + 1; H_, W_ = m.shape
    gy, gx = max(16, int(CP['WIN'] * hh)), max(16, int(CP['WIN'] * ww))
    box = (max(0, ys.min() - gy), min(H_, ys.max() + 1 + gy), max(0, xs.min() - gx), min(W_, xs.max() + 1 + gx))
    ex = dil(m, 3) | (excl if excl is not None else False)
    if Hm is None:
        Hm, hi = static_h(L0, L1w, ex, box, k)
        if Hm is None: return 'unknown', dict(why='nolaw ' + str(hi))
    near = dil(m, DN) & ~m; inner = m & ~(cv2.erode(m.astype(np.uint8), np.ones((2 * DN + 1,) * 2, np.uint8)) > 0)
    mcol = L0[m]; mo = mcol.mean(0)
    # candidate palette (4 k-means colours) for the 'candidate colour' test
    _, _, cen = cv2.kmeans(mcol.astype(np.float32), min(4, len(mcol)), None, (cv2.TERM_CRITERIA_MAX_ITER, 8, 1.0), 1, cv2.KMEANS_PP_CENTERS)
    def dpal(v): return np.sqrt(((v[:, None, :] - cen[None]) ** 2).sum(-1)).min(1)
    bl = lab.copy(); bl[m] = -1
    cand_regs = [r for r in np.unique(bl[near]) if r >= 0]
    # boundary px between background regions (4-neighbour label change, both labelled, both outside m)
    e = np.zeros(m.shape, bool); o = np.full(m.shape, -1, np.int32)
    for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):
        sh = np.full_like(bl, -1); ys0, ys1 = max(0, dy), H_ + min(0, dy); xs0, xs1 = max(0, dx), W_ + min(0, dx)
        sh[ys0:ys1, xs0:xs1] = bl[ys0 - dy:ys1 - dy, xs0 - dx:xs1 - dx]
        b_ = (bl >= 0) & (sh >= 0) & (sh != bl); e |= b_; o = np.where(b_ & (o < 0), sh, o)
    dist = cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 3)
    R = {}; ntest = ncut = ntj = 0
    for r in cand_regs:
        mr = bl == r; ar = int(mr.sum())
        if ar < CP['MINR']: continue
        far_e = mr & e & (dist > DN + 1)
        fy, fx = np.nonzero(far_e)
        if len(fy) < CP['NE']: R[int(r)] = 'uniform'; continue
        ok, inb = patch_match(L0, L1w, Hm, fy, fx, tau)
        if inb.sum() < CP['NE']: R[int(r)] = 'out'; continue
        fs = float(ok[inb].mean())
        if fs < CP['FS']: R[int(r)] = f'notstatic {fs:.2f}'; continue
        rc = L0[mr].mean(0); ny, nx = np.nonzero(mr & near)
        rin = inner & dil(mr, DN); iy, ix = np.nonzero(rin)
        if np.linalg.norm(rc - mo) < CP['CT'] or len(ny) < 4: R[int(r)] = 'nocontrast'; continue
        cn = colour_at(L1w, Hm, ny, nx); dR = np.linalg.norm(cn - rc, axis=1); dM = dpal(cn)
        cov = float(((dR > tau) & (dM < dR)).mean())
        rev = 0.0
        if len(iy) >= 4:
            ci = colour_at(L1w, Hm, iy, ix); rev = float(((np.linalg.norm(ci - rc, axis=1) < tau) & (dpal(ci) > tau)).mean())
        ntest += 1
        if cov >= CP['CUT'] or rev >= CP['CUT']: ncut += 1; R[int(r)] = f'cut c{cov:.2f} r{rev:.2f}'
        elif cov < CP['INT'] and rev < CP['INT']: R[int(r)] = f'intact c{cov:.2f} r{rev:.2f}'
        else: R[int(r)] = f'mixed c{cov:.2f} r{rev:.2f}'
    # T-junctions: boundary lines between two static tested regions that end at the contour
    st = {r for r, v in R.items() if v.startswith(('cut', 'intact', 'mixed'))}; TJ = []
    for r in st:
        for r2 in st:
            if r2 <= r: continue
            ln = (bl == r) & (o == r2) & e
            ly, lx = np.nonzero(ln & (dist <= 3 * DN + 2))
            if len(ly) < 4: continue
            dd_ = dist[ly, lx]; fa = dd_ > 2 * DN; ne = dd_ <= DN + 1
            if fa.sum() < 2 or ne.sum() < 1: continue
            okf, inf_ = patch_match(L0, L1w, Hm, ly[fa], lx[fa], tau)
            if inf_.sum() < 2 or okf[inf_].mean() < CP['FS']: continue
            okn, inn = patch_match(L0, L1w, Hm, ly[ne], lx[ne], tau)
            cn = colour_at(L1w, Hm, ly[ne], lx[ne])
            if inn.any() and ((~okn) & (dpal(cn) < tau)).mean() >= 0.5: TJ.append((r, r2)); ntj += 1
    v = 'yes' if (ncut >= 2 or ntj >= 1) else 'no' if (ntest >= CP['NT'] and ncut == 0) else 'unknown'
    return v, dict(ntest=ntest, ncut=ncut, ntj=ntj, R=R, TJ=TJ, H=Hm)


def static_region(L0, L1w, Hm, S, body, tau=None):
    """region S inside an output mask (bool), body = the rest of the mask. S static at this lag: its outer edges (to outside the mask)
    follow the static law, its interior colours stay at the static-law position, and its edge to the body is either intact or covered by
    the body (S is behind / beside the body, never moving with it); the body's outer outline must NOT follow the static law (else the
    whole object is still: cannot tell). Returns True / False / None (untestable)."""
    tau = tau or CP['TAU']; mk = S | body; H_, W_ = S.shape
    inner = mk & ~(cv2.erode(mk.astype(np.uint8), k3, borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0)
    so = S & inner; bo = body & inner & ~dil(S, 1)
    sy, sx = np.nonzero(so); by, bx = np.nonzero(bo)
    if len(sy) < CP['NE'] or len(by) < CP['NE']: return None
    oks, ins = patch_match(L0, L1w, Hm, sy, sx, tau); okb, inb = patch_match(L0, L1w, Hm, by, bx, tau)
    if ins.sum() < CP['NE'] or inb.sum() < CP['NE']: return None
    fs_, fb = float(oks[ins].mean()), float(okb[inb].mean())
    iy, ix = np.nonzero(S); ci = colour_at(L1w, Hm, iy, ix); fi = float((np.linalg.norm(ci - L0[iy, ix], axis=1) < tau).mean())
    if fb >= CP['FS']: return None                           # the body follows the static law too: still object, cannot tell
    return bool(fs_ >= CP['FS'] + 0.1 and fi >= CP['FS'] + 0.1 and fb < CP['FS'] - 0.1)


# ---------------------------------------------------------------- T79: plane + parallax static law (items 1, 2, 4)
# A static scene point at ANY depth (a wall behind the floor plane, a thin baseboard, the mirror image of a static object in a glossy floor,
# which is a static virtual point below the floor) moves g -> g+k as p' ~ H p + rho e' (H = homography of the dominant surround plane,
# e' = epipole, rho = the point's parallax relative to the plane). For one small region rho is ~ constant: a 1-parameter static law.
# The epipole comes from the surround's own parallax (flow residuals after H all point along lines through e'); no parallax in the
# surround (one plane, pure rotation) -> e' unknown -> plane law only.
_LAST = {}
PP = dict(FTH=0.6, RMIN=0.8, NPAR=20, ANG=0.17, EINL=0.6, R=10, TSTEP=0.5, CMAX=0.5, MARG=0.3)


def static_law(L0, L1w, excl, box, k=8):
    """-> (H, e) or (None, None): plane homography of the surround (as static_h) + epipole e' (homogeneous, unit norm) or None."""
    if not _DIS: _DIS.append(cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM))
    a = np.clip(L0[..., 0], 0, 255).astype(np.uint8); b = np.clip(L1w[..., 0], 0, 255).astype(np.uint8)
    fl = _DIS[0].calc(a, b, None)
    gm = cv2.magnitude(cv2.Sobel(L0[..., 0], cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(L0[..., 0], cv2.CV_32F, 0, 1, ksize=3)) / 8
    y0, y1, x0, x1 = box; use = np.zeros(excl.shape, bool); use[y0:y1, x0:x1] = True; use &= ~excl & (gm >= 2.0)
    yy, xx = np.nonzero(use)
    if len(yy) < CP['HMIN']: return None, None
    if len(yy) > 3000: i_ = np.linspace(0, len(yy) - 1, 3000).astype(int); yy, xx = yy[i_], xx[i_]
    src = np.stack([xx, yy], 1).astype(np.float32); dst = src + fl[yy, xx]
    Hm, inl = cv2.findHomography(src, dst, cv2.RANSAC, float(CP['HTH'] + CP['HTHK'] * abs(k)))
    if Hm is None or inl is None or inl.sum() < CP['HMIN'] or inl.mean() < CP['HINL']: return None, None
    # epipole: fundamental matrix of the surround flow (RANSAC; any number of planes / depths), e' = its left null vector; trusted only
    # when >= NPAR of its inliers show parallax (>= RMIN px off the plane homography) and it keeps >= EINL of the px
    qx, qy = hmap(Hm, yy, xx); rn = np.hypot(dst[:, 0] - qx, dst[:, 1] - qy)
    if (rn >= PP['RMIN']).sum() < PP['NPAR']: return Hm, None
    F, fi = cv2.findFundamentalMat(src, dst, cv2.FM_RANSAC, float(PP['FTH'] + 0.05 * abs(k)), 0.99)
    if F is None or fi is None or F.shape != (3, 3): return Hm, None
    fi = fi.ravel() > 0; _LAST['einl'] = round(float(fi.mean()), 2); _LAST['npar'] = int((fi & (rn >= PP['RMIN'])).sum())
    if fi.mean() < PP['EINL'] or _LAST['npar'] < PP['NPAR']: return Hm, None
    _, _, Vt = np.linalg.svd(F.T); e = Vt[-1]; return Hm, e / np.linalg.norm(e)


def _pp_pts(Hm, e, ys, xs, t, c):
    """static-law positions of (ys, xs) at parallax t (px at the region centre c = (cx, cy))"""
    qx, qy = hmap(Hm, ys, xs)
    if e is None or t == 0: return qx, qy
    qcx, qcy = hmap(Hm, np.array([c[1]]), np.array([c[0]])); dcx, dcy = e[0] - qcx[0] * e[2], e[1] - qcy[0] * e[2]; nc = np.hypot(dcx, dcy) + 1e-9
    dx, dy = e[0] - qx * e[2], e[1] - qy * e[2]
    return qx + t * dx / nc, qy + t * dy / nc


def _cost(L0, L1w, ys, xs, qx, qy):
    """mean truncated Lab distance of L0 at (ys, xs) vs L1w bilinearly sampled at (qx, qy)"""
    h, w = L1w.shape[:2]; ok = (qx >= 0) & (qx <= w - 1) & (qy >= 0) & (qy <= h - 1)
    if ok.sum() < 0.7 * len(ys): return 3.0
    qx, qy = qx[ok], qy[ok]; x0 = np.minimum(np.floor(qx).astype(int), w - 2); y0 = np.minimum(np.floor(qy).astype(int), h - 2)
    ax = (qx - x0)[:, None]; ay = (qy - y0)[:, None]
    v = (L1w[y0, x0] * (1 - ax) + L1w[y0, x0 + 1] * ax) * (1 - ay) + (L1w[y0 + 1, x0] * (1 - ax) + L1w[y0 + 1, x0 + 1] * ax) * ay
    d = v - L0[ys[ok], xs[ok]]; return float(np.minimum(np.sqrt((d * d).sum(-1)) / 10.0, 3.0).mean())


def region_pts(S, nmax=600):
    ys, xs = np.nonzero(S); ed = S & ~(cv2.erode(S.astype(np.uint8), k3) > 0); ey, ex = np.nonzero(ed)
    ys = np.concatenate([ys, ey]); xs = np.concatenate([xs, ex])
    if len(ys) > nmax: i_ = np.linspace(0, len(ys) - 1, nmax).astype(int); ys, xs = ys[i_], xs[i_]
    return ys, xs


def static_cost(L0, L1w, Hm, e, ys, xs):
    """best colour cost of the px (interior + boundary) over the static law family (plane, + parallax t if e known)"""
    c = (ys.mean(), xs.mean()); ts = [0.0] if e is None else np.arange(-PP['R'], PP['R'] + 1e-6, PP['TSTEP'])
    best = (9.0, 0.0)
    for t in ts:
        cc = _cost(L0, L1w, ys, xs, *_pp_pts(Hm, e, ys, xs, float(t), c))
        if cc < best[0] - 1e-9: best = (cc, float(t))
    return best


def body_law(L0, L1w, body, R=10):
    """translation + scale of the body g -> g+k (region correspondence: the body's colours at g matched in L1w; coarse step 2 then +-1 refine)
    -> (dx, dy, s, cx, cy, cost at own law, static cost placeholder) or None"""
    ys, xs = region_pts(body, 400)
    if len(ys) < 8: return None
    cy, cx = ys.mean(), xs.mean(); v0 = L0[ys, xs]; h, w = L1w.shape[:2]; best = None
    def ev(s, dx, dy):
        xx = np.rint(cx + s * (xs - cx) + dx).astype(int); yy = np.rint(cy + s * (ys - cy) + dy).astype(int)
        ok = (xx >= 0) & (xx < w) & (yy >= 0) & (yy < h)
        if ok.sum() < 0.7 * len(ys): return 9.0
        d = L1w[yy[ok], xx[ok]] - v0[ok]; return float(np.minimum(np.sqrt((d * d).sum(-1)) / 10.0, 3.0).mean())
    for s in (0.94, 1.0, 1.06):
        for dy in range(-R, R + 1, 2):
            for dx in range(-R, R + 1, 2):
                c = ev(s, dx, dy)
                if best is None or c < best[3] - 1e-9: best = (dx, dy, s, c)
    dx0, dy0, s0, _ = best
    for dy in (dy0 - 1, dy0, dy0 + 1):
        for dx in (dx0 - 1, dx0, dx0 + 1):
            c = ev(s0, dx, dy)
            if c < best[3] - 1e-9: best = (dx, dy, s0, c)
    return (best[0], best[1], best[2], cx, cy, best[3])


def body_laws(L0, L1w, Hm, e, body, R=10):
    """the body's own law + its best static-law cost (once per lag, shared by all candidate regions)"""
    bl = body_law(L0, L1w, body, R)
    if bl is None: return None
    by_, bx_ = region_pts(body, 400); cb_st, _ = static_cost(L0, L1w, Hm, e, by_, bx_)
    return bl + (cb_st,)


def static_region_pp(L0, L1w, Hm, e, S, BL):
    """region S inside an output mask; BL = body_laws() of the rest of the mask. Two motion laws compete for S: the static law family
    (plane + parallax) and the body's own law (translation + scale). True: S is explained by a static law (cost <= CMAX) clearly better
    than by the body law, and the body is explained by its own law clearly better than by any static law (the body really moves; else
    cannot tell). False: S follows the body law clearly better than any static law (S moves with the body). Else None (unknown)."""
    if BL is None: return None, None
    ys, xs = region_pts(S)
    if len(ys) < CP['NE']: return None, None
    dx, dy, s, cx, cy, cb_own, cb_st = BL
    cs_st, t = static_cost(L0, L1w, Hm, e, ys, xs)
    cs_bd = _cost(L0, L1w, ys, xs, cx + s * (xs - cx) + dx, cy + s * (ys - cy) + dy)
    info = (round(cs_st, 2), round(cs_bd, 2), round(cb_st, 2), round(cb_own, 2), t)
    if cb_st < cb_own + PP['MARG']: return None, info                       # body explained by a static law too: cannot tell
    if cs_st <= PP['CMAX'] and cs_st < cs_bd - PP['MARG']: return True, info
    if cs_bd <= PP['CMAX'] and cs_bd < cs_st - PP['MARG']: return False, info
    return None, info
