"""t65/bg65.py: per-pixel STATIC-BACKGROUND check of a region (design 055 §115 item 4; user 2026-12-29).

For region m at frame g of an object moving |v| px/frame (rotation-compensated) with size d (equivalent diameter, px):
- neighbour frames before AND after, at lags L0 = ceil((d + LMARG) / |v|) and L1 = round(1.5 L0) (each <= LMAX): at such a lag the mover has
  moved more than its own size, so a spot that the mover covers at g is NOT covered at g -/+ L (covered at the leading edge = before side
  shows the floor; revealed at the trailing edge = after side shows the floor). L0 > LMAX (slow / stopped object): untestable -> nothing
  changed (unknown is not evidence).
- static prediction of every ROI px in each neighbour: camera rotation (pose 'e') + static parallax along the epipolar line q(rho) =
  K (R K^-1 p + rho t), one inverse depth per zone: affine fit rho(x, y) on the textured ring outside the region (robust), evaluated in a band
  rho_fit +- max(DRB rho_fit, DR0) (3 samples) plus a +-1 px pose tolerance; colour = 3x3-blurred Lab.
- same-surface noise: tau_h = max(TAU0, TK x median residual of the ring px) per neighbour.
- per px: BG  = static-consistent on one side (all lags of that side within tau_h);  MOV = clearly different on both sides (> TH2 tau_h);
  else UNK. Textureless guard: a BG px whose colour is also within OBJT tau of the object's own colours (MOV px of the region, else the
  anchor's) cannot be told apart -> UNK (keeps its earlier label).
- removed = BG px of the region that connect (8-conn, through BG px) to >= CONN BG px OUTSIDE the region (a large zone moving with the
  camera only); isolated BG px inside are kept. Result = largest remaining piece (one-object rule; never grows)."""
import time
import numpy as np, cv2
import common61b as C
H, W = C.H, C.W
BP = dict(RG=12, LMAX=15, LMARG=4.0, RHOMAX=4.0, NRHO=9, DRB=0.35, DR0=0.25, TAU0=6.0, TK=2.5, TH2=1.6, CONN=30, OBJT=1.0, TEXR=3.0,
          RIN=3, MINV=0.15, KZ=6, ZOPEN=0.5, ZCORE=0.25, ZG=1, ZGO=0.3, ZBG=0.6, ZGF=0.6, ZGA=0.3)
_L = {}
STATS = dict(calls=0, t=0.0, untestable=0, unkframes=0)


def blab(clip, f):
    k = (clip.tag, f)
    if k not in _L:
        if len(_L) > 80: _L.pop(next(iter(_L)))
        _L[k] = cv2.cvtColor(cv2.blur(clip.img(f), (3, 3)), cv2.COLOR_BGR2LAB).astype(np.float32)
    return _L[k]


def kcent(X, k):
    X = np.asarray(X, np.float32)
    if len(X) <= k: return X.copy()
    _, _, c = cv2.kmeans(X, k, None, (cv2.TERM_CRITERIA_MAX_ITER + cv2.TERM_CRITERIA_EPS, 10, 0.5), 2, cv2.KMEANS_PP_CENTERS)
    return c


def lags_for(clip, g, d, v):
    sp = float(np.hypot(*v))
    if sp < BP['MINV']: return None
    L0 = int(np.ceil((d + BP['LMARG']) / sp))
    if L0 > BP['LMAX']: return None
    L0 = max(L0, 2); L1 = min(int(round(1.5 * L0)), BP['LMAX'] + 5)
    return sorted({L0, L1})


def check(clip, g, m, v, excl=None, objcols=None, info_maps=False, nbforce=None):
    """returns dict(keep (mask), why, nbg, nmov, nunk, nrem, lead, trail, lags, objcols, maps?)"""
    t0 = time.time(); STATS['calls'] += 1
    a0 = int(m.sum())
    if a0 < 4: return dict(keep=m, why='tiny')
    d = 2 * np.sqrt(a0 / np.pi); lags = lags_for(clip, g, d, v) if nbforce is None else [0]
    if lags is None: STATS['untestable'] += 1
    ys, xs = np.nonzero(m); R = max(BP['RG'], int(0.6 * d))
    y0, y1, x0, x1 = max(ys.min() - R, 0), min(ys.max() + R + 1, H), max(xs.min() - R, 0), min(xs.max() + R + 1, W)
    hh, ww = y1 - y0, x1 - x0
    mr = m[y0:y1, x0:x1]
    Lg = blab(clip, g)[y0:y1, x0:x1]
    gr = Lg[..., 0]; gm = np.hypot(cv2.Sobel(gr, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gr, cv2.CV_32F, 0, 1, ksize=3)) / 8
    exr = np.zeros_like(mr) if excl is None else excl[y0:y1, x0:x1]
    ring = ~(cv2.dilate(mr.astype(np.uint8), np.ones((2 * BP['RIN'] + 1,) * 2, np.uint8)) > 0) & ~exr
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float64)
    P = np.stack([xx.ravel(), yy.ravel(), np.ones(xx.size)])
    K = C.M.KH; Ki = np.linalg.inv(K)
    nb = []
    for s in (-1, 1):
        for L in (lags or []):
            h = g + s * L
            if 0 <= h < clip.n and nbforce is None: nb.append((s, h))
    if nbforce is not None: nb = [(s, h) for s, h in nbforce if 0 <= h < clip.n]
    if not nb: return zone_step(clip, g, m, mr, Lg, (y0, y1, x0, x1), exr, None, None, None, None, objcols, info_maps, t0, 'untestable' if lags is None else 'no neighbours')
    rhos = np.linspace(0, BP['RHOMAX'], BP['NRHO'])
    geo = {}
    for s, h in nb:
        Rr, t = clip.rel(g, h); A = K @ Rr @ Ki @ P; b = (K @ t)[:, None]
        geo[h] = (A, b)
    def sample(h, rho, dx=0, dy=0):
        A, b = geo[h]; q = A + rho * b
        qx = (q[0] / q[2]).reshape(hh, ww).astype(np.float32) + dx; qy = (q[1] / q[2]).reshape(hh, ww).astype(np.float32) + dy
        inb = (qx >= 0) & (qx <= W - 1) & (qy >= 0) & (qy <= H - 1)
        return cv2.remap(blab(clip, h), qx, qy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), inb
    # ---- one inverse depth per zone: affine rho(x, y) fitted on the textured ring
    rt = ring & (gm >= BP['TEXR'])
    rhofit = None; fitn = int(rt.sum())
    if fitn >= 15:
        cost = np.zeros((len(rhos), hh, ww), np.float32)
        for i, rho in enumerate(rhos):
            for s, h in nb:
                S_, _ = sample(h, rho); cost[i] += np.sqrt(((S_ - Lg) ** 2).sum(-1))
        best = np.argmin(cost, 0); cmin = cost.min(0); cmax = cost.max(0)
        sel = rt & (cmin < 0.8 * cmax)
        if sel.sum() >= 15:
            Y, X = np.nonzero(sel); z = rhos[best[sel]]; Am = np.stack([np.ones(len(X)), X / ww, Y / hh], 1); wgt = np.ones(len(X))
            for _ in range(3):
                c, *_ = np.linalg.lstsq(Am * wgt[:, None], z * wgt, rcond=None); r_ = np.abs(Am @ c - z); sc = max(np.median(r_) * 1.5, 0.2)
                wgt = 1.0 / np.maximum(1.0, r_ / sc)
            Yg, Xg = np.mgrid[0:hh, 0:ww]; rhofit = np.clip(c[0] + c[1] * Xg / ww + c[2] * Yg / hh, 0, BP['RHOMAX']).astype(np.float32)
    if rhofit is None: rhofit = np.full((hh, ww), np.median(rhos), np.float32); band = [rhos[0], rhos[len(rhos) // 2], rhos[-1]]
    # ---- per neighbour per px residual (min over the rho band and +-1 px pose tolerance)
    Dn = {}; inbn = {}; tau = {}
    for s, h in nb:
        Dm = np.full((hh, ww), np.inf, np.float32); ib = np.zeros((hh, ww), bool)
        db = np.maximum(BP['DRB'] * rhofit, BP['DR0'])
        for k in (-1, 0, 1):
            rho = np.clip(rhofit + k * db, 0, None)
            A, b = geo[h]; q = A + rho.ravel()[None] * b
            qx0 = (q[0] / q[2]).reshape(hh, ww).astype(np.float32); qy0 = (q[1] / q[2]).reshape(hh, ww).astype(np.float32)
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    qx, qy = qx0 + dx, qy0 + dy
                    S_ = cv2.remap(blab(clip, h), qx, qy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                    Dm = np.minimum(Dm, np.sqrt(((S_ - Lg) ** 2).sum(-1)))
                    if k == 0 and dx == 0 and dy == 0: ib = (qx >= 0) & (qx <= W - 1) & (qy >= 0) & (qy <= H - 1)
        Dn[h] = Dm; inbn[h] = ib
        rv = Dm[ring & ib]
        tau[h] = max(BP['TAU0'], BP['TK'] * float(np.median(rv))) if len(rv) >= 10 else np.inf
    side = {}
    for s in (-1, 1):
        hs = [h for s_, h in nb if s_ == s and np.isfinite(tau[h])]
        if not hs: side[s] = None; continue
        av = np.ones((hh, ww), bool); mt = np.ones((hh, ww), bool); ms = np.ones((hh, ww), bool)
        for h in hs:
            av &= inbn[h]; mt &= Dn[h] < tau[h]; ms &= Dn[h] > BP['TH2'] * tau[h]
        side[s] = (av, mt & av, ms & av)
    if side[-1] is None and side[1] is None:
        return zone_step(clip, g, m, mr, Lg, (y0, y1, x0, x1), exr, None, None, None, None, objcols, info_maps, t0, 'no baseline')
    z = np.zeros((hh, ww), bool)
    mb = side[-1][1] if side[-1] else z; ma = side[1][1] if side[1] else z
    BG = mb | ma
    MOV = (side[-1][2] if side[-1] else z) & (side[1][2] if side[1] else z)
    # textureless guard: BG px that also look like the object's own colours -> cannot tell (UNK)
    own = MOV & mr
    if own.sum() >= max(10, 0.05 * a0): objcols = kcent(Lg[own], 3)
    tl = np.zeros((hh, ww), bool)
    if objcols is not None and len(objcols):
        tg = float(np.median([tau[h] for h in tau if np.isfinite(tau[h])]))
        dd = np.sqrt(((Lg[..., None, :] - np.asarray(objcols)[None, None]) ** 2).sum(-1)).min(-1)
        tl = BG & (dd < BP['OBJT'] * tg)
    BGc = BG & ~tl
    return zone_step(clip, g, m, mr, Lg, (y0, y1, x0, x1), exr, BGc, MOV, mb, ma, objcols, info_maps, t0, 'ok', lags=lags, tl=tl, tau=tau, fitn=fitn)


def zones(Lg):
    """colour zones of the ROI: k-means (KZ) in Lab + 8-connected components of each colour class"""
    hh, ww = Lg.shape[:2]; X = Lg.reshape(-1, 3).astype(np.float32); k = min(BP['KZ'], max(2, len(X) // 50))
    _, lab_, _ = cv2.kmeans(X, k, None, (cv2.TERM_CRITERIA_MAX_ITER + cv2.TERM_CRITERIA_EPS, 15, 0.5), 2, cv2.KMEANS_PP_CENTERS)
    lab_ = lab_.reshape(hh, ww); Z = np.zeros((hh, ww), np.int32); nz = 0
    for c in range(k):
        n_, lb = cv2.connectedComponents((lab_ == c).astype(np.uint8), connectivity=8)
        Z[lb > 0] = lb[lb > 0] + nz; nz += n_ - 1
    return Z, nz


def zone_step(clip, g, m, mr, Lg, box, exr, BGc, MOV, mb, ma, objcols, info_maps, t0, why, lags=None, tl=None, tau=None, fitn=0):
    """colour-zone separation (user 2026-12-29): the object = the CLOSED colour zones of the region (they do not continue into the big
    outside surface); a zone of the region that continues into a large outside zone (open) and carries no own motion evidence is the
    surface = background, even on a textureless floor. Open zones WITH motion evidence (MOV px) = mover and surface share the colour ->
    unknown (kept). Applied only if a closed object core >= ZCORE of the region exists. ZG: closed zones already covered >= ZGO by the
    region are completed (snap to the closed outline; never into open / adjacent zones). + static-test BG px connected to >= CONN outside
    BG px (when testable)."""
    y0, y1, x0, x1 = box; hh, ww = mr.shape; a0 = int(mr.sum())
    testable = BGc is not None
    if not testable: BGc = np.zeros_like(mr); MOV = np.zeros_like(mr); mb = ma = BGc
    Z, nz = zones(Lg)
    md = cv2.dilate(mr.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    zin = np.bincount(Z[mr], minlength=nz + 1); zout = np.bincount(Z[~md], minlength=nz + 1); zall = np.bincount(Z.ravel(), minlength=nz + 1)
    zmov = np.bincount(Z[mr & MOV], minlength=nz + 1); zoutm = np.bincount(Z[~md & MOV], minlength=nz + 1)
    edge = np.zeros(nz + 1, bool); edge[np.unique(np.concatenate([Z[0], Z[-1], Z[:, 0], Z[:, -1]]))] = True
    zrem = np.zeros(nz + 1, bool); zamb = np.zeros(nz + 1, bool); zclosed = np.zeros(nz + 1, bool); zadd = np.zeros(nz + 1, bool)
    for z in np.nonzero(zin)[0]:
        if z == 0: continue
        opn = edge[z] and zout[z] >= max(BP['CONN'], BP['ZOPEN'] * zin[z])   # continues into the big outside surface
        if not opn: zclosed[z] = True; continue
        if testable and zmov[z] >= max(5, 0.1 * zin[z]): zamb[z] = True; continue        # same colour as the surface AND moving px: cannot separate
        if testable and zoutm[z] > 0.2 * zout[z]: zamb[z] = True; continue             # the zone outside moves too (mover continuation)
        zrem[z] = True
    core = mr & zclosed[Z]
    zr = mr & zrem[Z]
    if core.sum() < BP['ZCORE'] * a0: zr[:] = False; zstat = 'no closed core'
    else: zstat = 'zones'
    if BP['ZG'] and zstat == 'zones':
        for z in np.nonzero(zclosed)[0]:
            # complete a closed zone the region already covers in part, only with motion evidence in it (or mostly covered), small additions
            if not edge[z] and zin[z] >= BP['ZGO'] * zall[z] and zall[z] > zin[z] and (zmov[z] >= 3 or zin[z] >= BP['ZGF'] * zall[z]) \
                    and zall[z] - zin[z] <= BP['ZGA'] * a0: zadd[z] = True
    # static-test background connected to the big outside zone
    n_, lb, st, _ = cv2.connectedComponentsWithStats(BGc.astype(np.uint8), 8)
    outc = np.bincount(lb[BGc & ~mr], minlength=n_)
    big = np.nonzero(outc >= BP['CONN'])[0]; big = big[big > 0]
    zbg = np.bincount(Z[mr & BGc], minlength=nz + 1) / np.maximum(zin, 1)
    rs = np.isin(lb, big) & mr & ~(core & (zbg[Z] < BP['ZBG'])) if testable else np.zeros_like(mr)   # a closed zone goes only if mostly static
    rem = zr | rs
    keep_r = (mr & ~rem) | (zadd[Z] & ~exr)
    n2, lb2, st2, _ = cv2.connectedComponentsWithStats(keep_r.astype(np.uint8), 8)
    if n2 > 1: keep_r = lb2 == 1 + int(np.argmax(st2[1:, 4]))
    else: keep_r = np.zeros_like(mr)
    keep = np.zeros((H, W), bool); keep[y0:y1, x0:x1] = keep_r
    amb = mr & zamb[Z]
    UNK = mr & ~core & ~zr & ~(BGc & mr) & ~MOV if testable else mr & ~core & ~zr
    nunk = int(UNK.sum()); unkf = nunk + int(amb.sum()) > 0.5 * a0
    if unkf: STATS['unkframes'] += 1
    own = MOV & mr
    if own.sum() >= max(10, 0.05 * a0): objcols = kcent(Lg[own], 3)
    tg = float(np.median([tau[h] for h in tau if np.isfinite(tau[h])])) if tau else -1
    out = dict(keep=keep, why=why, zstat=zstat, lags=lags, nbg=int((BGc & mr).sum()), nbg2=int((mb & ma & mr).sum()), nmov=int(own.sum()), nunk=nunk, namb=int(amb.sum()),
               unkframe=bool(unkf), ncore=int(core.sum()), nzrem=int(zr.sum()), nsrem=int(rs.sum()), nadd=int((keep_r & ~mr).sum()),
               nrem=int((mr & ~keep_r).sum()), lead=int((rs & mb & ~ma).sum()), trail=int((rs & ma & ~mb).sum()), fitn=fitn, objcols=objcols, tau=round(tg, 1))
    if info_maps: out['maps'] = dict(box=box, BG=BGc, MOV=MOV, UNK=UNK, rem=rem, core=core, add=keep_r & ~mr, Z=Z)
    STATS['t'] += time.time() - t0
    return out
