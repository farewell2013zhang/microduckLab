"""t78/cov78.py: region-level cover test (T78 item 1, user 2026-12-31) + colour-boundary segmentation + static-law homography.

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
