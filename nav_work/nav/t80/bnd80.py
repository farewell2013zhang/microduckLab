"""t80/bnd80.py: VISIBLE COLOUR BOUNDARIES (user 2027-01-01: a boundary exists only where a human would see one).

1. SCALE SPACE. Lab (half res) smoothed at sigma s in SC (1, 2). Colour gradient (Di Zenzo structure tensor of the 3 channels) gives
   magnitude and normal n per px. Contrast-to-texture ratio at scale s:
       CTR_s(p) = |L_s(p + d n) - L_s(p - d n)| / (max(sd_s(p + d n), sd_s(p - d n)) + NF),   d = 2 s + 1,
   sd_s = local colour spread (texture / noise) of the surface in a Gaussian window of sigma 2 s + 1 around each side point = the
   surface's own repeatability next to the edge (texture-noise baseline idea: compared with the surface's own variation around it).
   NF = sensor noise floor (robust spread of Lab - blur3(Lab) over the image).
2. VISIBLE EDGES E. Thin edge px = non-maximum suppression of the s=1 magnitude (fine localisation on the gradient maximum) with
   CTR_1 >= TLO. Connected curves (8-neighbour) are kept when they persist at the coarse scale (median CTR_2 over the curve >= TV) or
   when they are long and coherent (length >= LLONG px and median CTR_1 >= TV): texture elements (grain, carpet, speckle) are short and
   vanish at the coarse scale; shading ramps have no step across d (CTR low).
3. REGIONS. Compact watershed superpixels (markers on an SPX px grid, not on visible edges) on the s=1 colour image, then greedy merging
   of adjacent pairs, weakest first: a pair is merged when its shared boundary is not visible (fraction of boundary px within 1 px of E
   < VF) or when its mean colours differ by less than KS x the larger internal spread (both regions >= 30 px). Stats by running sums.
   Regions < MINA px join their most similar neighbour. Boundaries therefore lie on watershed lines of the fine gradient (localised) and
   only where a visible edge supports them.
All thresholds declared here; no per-clip switches.
"""
import heapq
import numpy as np, cv2, os

P = dict(SC=(1.0, 2.0), TLO=1.5, TV=3.0, LLONG=20, SPX=4, VF=0.7, KS=1.0, MINA=8, NFMIN=0.8, RS=0.8, RLO=0.7, RD=2.0, L0=4.0, VFS=0.75, RW=8.0, RK=2.0, RWK=15, SEG=3, MR=3.0, MR2=1.5, BB=6, WLO=1.0, GT=5, GB=10, ZG=1.0,
         JND=2.3, CMIN=1.5, LCAP=4.0, LMIN=6.0, TVLO=0.7, PSUP=0.6, GBMAX=14, DEE=14, CEE=0.85, TW=9, TD=0.3, TAZ=120, TCL=5, LATT=0.5, TUE=7, WF=0.08, TGAP=8, TANG=0.87, CSTR=0.97, CCO=0.17, SOFT=0.45, JG=3.0, CMINL=1.0, LC1=16, LC2=40,
         V5=1, D0=1.5, THN=0.5, CLS=2.0, GCL=1.0, GPR=10, LFIT=10, DPT=1.0, FRMS=0.5, FMAX=1.1, LDROP=1.5, LDF=0.7, LSD=0.5,
         TUQ=0.5, BR=(1.5, 2.5, 3.5), BLS=4.0, BJ=4.0)
# CMINL/LC1/LC2: the minimum median contrast falls from CMIN (curves <= LC1 px) to CMINL (long straight curves >= LC2 px): a long
# straight contour is seen by integration along it (paving joints in noisy stone); LCAP 4 = length bonus up to 64 px.
# JG: junction gap: an end still open within JG px of another curve is joined to its nearest px ('T' type: junction where three
# contours meet - NMS drops px there); an end still open within BB px of the border is joined to the nearest border px ('border').
# WF: Weber fraction (ASSUMPTION): classical luminance Weber fraction 1-2 % is a detection threshold under ideal viewing; a clearly
# visible boundary in a small half-res camera frame is taken at ~4-8x that, WF = 8 % (dL* ~ 2.3 at L* 70, = the CIE76 JND 2.3 dE).
# Completion evidence (user 2027-01-01): TGAP/TANG T-junction (end within TGAP px of another curve, |cos| to it <= TANG);
# CORNER: two ends whose tangent rays meet within DEE px of both (polygon vertex, e.g. box corner) -> A-X-B ('line' type, shape);
# CSTR straight continuation (both tangents vs the connecting line cos >= CSTR); CCO smooth-curve continuation (cocircular: the two
# tangent angles to the connecting line equal within CCO rad, each <= 0.5 rad). SOFT: step curves whose fine/coarse contrast ratio is
# < SOFT (wide ramp) and whose coarse contrast is < 2 TV are SHADOW-EDGE CANDIDATES, not boundaries.
# LATT: thin lines are seen by their integrated contrast; the blurred line centre is attenuated ~0.4-0.5 -> line floor = LATT JND.
# session 5 (user bt4 feedback 2027-01-01), V5=1:
#  THIN STRUCTURES / SMALL OBJECTS: the side point d = 2s+1 = 3 px crosses the far edge of a structure narrower than ~6 px (table leg,
#   far ball) and then measures the colour BEYOND it (leg edge: blue vs carpet; ball: floor vs floor). Where the s=1 gradient at 3 px
#   is >= THN x the centre gradient on one side (another edge there) and the inner side point at D0 px is off the edge ramp (gradient
#   <= THN x centre) and the two OUTER sides (+-3 px) differ by >= LSD x the inner step, the contrast is also measured at D0 = 1.5 px on the unblurred image (C0) and C1 = max(C1, C0).
#  LINE CONTRAST = colour distance of the centre to the SEGMENT between the two side colours (a thin structure differs from both
#   sides; a ramp centre lies on the segment) - in 1D equal to the old |c - mid| - |A - B| / 2, in colour never smaller.
#  THIN OBJECT vs LINE: a kept line px whose both flanks are kept step px at >= LDROP px is the interior of a thin object (leg): the line
#   (per line curve: both flanks along >= LDF of its px; its two sides differ: side step >= LSD x centre contrast) is dropped so the object keeps its own region between its two outer edges; a 1-px line (grout) has no such flanks and stays a line.
#  CLOSURE: a candidate curve that is clearly visible (median contrast >= CLS x CMIN) and closes a contour (adds an enclosed pocket to the
#   kept curves) is kept whatever its length (small objects are not penalised for being small).
#  LOCALISATION: straight pieces (Douglas-Peucker tolerance DPT) of kept curves >= LFIT px are fitted by a line to their sub-pixel
#   positions (parabolic peak of the gradient along the normal); rasterised from the fit when rms <= FRMS and max <= FMAX px.
#  GAP CLOSURE (complete3): an end is open unless another curve / completion px touches it (the old neighbour count called staircase
#   tips closed); tangent rays test the supercover (a diagonal step can pass through an 8-connected curve); an end still open is joined
#   along the shortest 8-connected path of colour-step px (C >= GCL, a step too weak alone but present) to another curve within GPR
#   px ('path' type: evidence = the colour step continues to the junction).
#  TUQ: (V5) surface repeatability TU = RK x the TUQ quantile (not the median) of the fine spread over the RWK window: between
#   sparse clutter (table legs, box feet, a ball) more than half the window can be edge bands, which inflated the median (TU 8.5 next
#   to the far ball vs ~4 on the open floor); dense texture is high everywhere in the window, so its low quantile stays high.
#  SMALL CLOSED BLOBS (BR, BLS, BJ): a small object (radius ~BR px) whose centre colour differs from EVERY one of 8 surrounding ring
#   sectors (ring 1.3 r .. 2.1 r) by >= BLS x (median sector spread + floor) and by >= BJ x JND is a visible closed contour by closure
#   (centre-surround, no step scale involved); its outline = px within 1.6 r that are closer to the centre colour than to the nearest
#   sector colour, connected to the centre.
# TUE: the surface repeatability at a side point is the min of TU over TUE x TUE (a smooth side next to a texture keeps its own unit).
# session 4 (user bt3 feedback 2027-01-01): SEG=3 = regions only from visible curves + completions (connected components, no watershed
# meeting lines, no coarse-colour cuts); JND = perceptual floor of the texture unit in CIE Lab units (L rescaled to 0..100); CMIN =
# minimum median contrast of any curve (clearly above the surface's own variation); LCAP caps the length bonus; curves shorter than
# LMIN need 2 TV unless they continue a kept curve; TVLO: faint curves (sig >= TVLO TV) kept when the previous frame had a kept curve
# there (>= PSUP of px); GBMAX/DEE/CEE: tangent extension / endpoint pairing; TW/TD/TAZ/TCL: dense-edge texture zones.
for _kv in filter(None, os.environ.get('BNDP', '').split(',')):       # experiment overrides, e.g. BNDP="TUQ=0.25,V5=0"
    _k, _v = _kv.split('='); P[_k] = type(P[_k])(float(_v)) if not isinstance(P[_k], tuple) else P[_k]


def _tensor(L):
    gx = [cv2.Sobel(L[..., c], cv2.CV_32F, 1, 0, ksize=3) / 8 for c in range(3)]
    gy = [cv2.Sobel(L[..., c], cv2.CV_32F, 0, 1, ksize=3) / 8 for c in range(3)]
    jxx = sum(a * a for a in gx); jyy = sum(b * b for b in gy); jxy = sum(a * b for a, b in zip(gx, gy))
    tr = jxx + jyy; dt = np.sqrt((jxx - jyy) ** 2 + 4 * jxy * jxy)
    mag = np.sqrt(np.maximum(0.5 * (tr + dt), 0)); th = 0.5 * np.arctan2(2 * jxy, jxx - jyy)
    return mag, np.cos(th), np.sin(th)


def bigmed(x):
    """the surface's typical response in a large surrounding area: median in an RWK x RWK window (sparse edges / lines do not raise it,
    dense texture does). uint8 median at 4 x resolution of the Lab-unit response."""
    return cv2.medianBlur(np.clip(x * 4, 0, 255).astype(np.uint8), P['RWK']).astype(np.float32) / 4


def bigq(x, q):
    """q-quantile of x over an ~RWK window (computed on a 2x downsampled map, window RWK/2), upsampled."""
    h, w = x.shape; k = max(P['RWK'] // 2, 3) | 1; sm = cv2.resize(x, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    pd = np.pad(sm, k // 2, mode='reflect'); win = np.lib.stride_tricks.sliding_window_view(pd, (k, k)).reshape(sm.shape[0], sm.shape[1], -1)
    r = np.partition(win, int(q * (k * k - 1)), axis=2)[..., int(q * (k * k - 1))]
    return cv2.resize(r.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)


def maskmed(x, excl, fb):
    """median of x over an ~RWK window (2x downsampled, window RWK/2) ignoring px in excl; fb where < 1/4 of the window is usable."""
    h, w = x.shape; k = max(P['RWK'] // 2, 3) | 1
    sm = cv2.resize(x, (w // 2, h // 2), interpolation=cv2.INTER_AREA); ex = cv2.resize(excl.astype(np.float32), (w // 2, h // 2), interpolation=cv2.INTER_AREA) > 0.25
    sm = np.where(ex, np.inf, sm); pd = np.pad(sm, k // 2, mode='reflect')
    win = np.sort(np.lib.stride_tricks.sliding_window_view(pd, (k, k)).reshape(sm.shape[0], sm.shape[1], -1), axis=2)
    nv = np.isfinite(win).sum(2); med = np.take_along_axis(win, np.maximum((nv - 1) // 2, 0)[..., None], 2)[..., 0]
    med = np.where(nv >= k * k // 4, med, np.nan).astype(np.float32)
    up = cv2.resize(np.nan_to_num(med, nan=-1.0), (w, h), interpolation=cv2.INTER_NEAREST)
    return np.where(up >= 0, up, fb).astype(np.float32)


def blobs(Lab, nf, TU):
    """SMALL CLOSED BLOBS (V5): returns the outline px of small objects whose centre colour differs from every ring sector."""
    H, W = Lab.shape[:2]; out = np.zeros((H, W), bool); cands = []
    for r in P['BR']:
        # cheap centre-surround pre-filter (difference of Gaussians), then the sector test only at its local maxima
        dog = np.linalg.norm(cv2.GaussianBlur(Lab, (0, 0), 0.5 * r) - cv2.GaussianBlur(Lab, (0, 0), 1.7 * r), axis=2)
        pre = (dog >= 0.5 * P['BJ'] * P['JND']) & (dog >= cv2.dilate(dog, np.ones((3, 3), np.uint8)))
        R = int(np.ceil(2.1 * r)); yy, xx = np.mgrid[-R:R + 1, -R:R + 1]; rr = np.hypot(yy, xx); ang = np.arctan2(yy, xx)
        kc = rr <= max(0.6 * r, 0.75); sec = ((ang + np.pi) * 8 / (2 * np.pi)).astype(int) % 8; ring = (rr >= 1.3 * r) & (rr <= 2.1 * r)
        masks = [ring & (sec == k) for k in range(8) if (ring & (sec == k)).any()]
        Lp = np.pad(Lab, ((R, R), (R, R), (0, 0)), mode='reflect'); TUv = TU if np.ndim(TU) else np.full((H, W), TU, np.float32)
        nfv = nf if np.ndim(nf) else np.full((H, W), nf, np.float32)
        py, px = np.nonzero(pre)
        if not len(py): continue
        Wn = np.lib.stride_tricks.sliding_window_view(Lp, (2 * R + 1, 2 * R + 1), axis=(0, 1))[py, px]      # (N, 3, k, k)
        Wn = Wn.reshape(len(py), 3, -1); M = np.stack(masks).reshape(len(masks), -1).astype(np.float32); M /= M.sum(1, keepdims=True)
        c = Wn[:, :, kc.ravel()].mean(2)                                                    # (N, 3)
        mu = np.einsum('nck,sk->nsc', Wn, M); m2 = np.einsum('nck,sk->nsc', Wn * Wn, M)      # sector means / second moments
        sds = np.sqrt(np.maximum(m2 - mu * mu, 0).mean(2)); dm = np.linalg.norm(c[:, None] - mu, axis=2).min(1)
        sc = dm / (np.median(sds, 1) + TUv[py, px] + nfv[py, px])
        for i in np.nonzero((sc >= P['BLS']) & (dm >= P['BJ'] * P['JND']))[0]: cands.append((float(sc[i]), int(py[i]), int(px[i]), r, float(dm[i])))
    taken = np.zeros((H, W), bool)
    for sc_, y, x, r, dm in sorted(cands, reverse=True):
        if taken[y, x]: continue
        R = int(np.ceil(1.6 * r)); y0, y1, x0, x1 = max(y - R, 0), min(y + R + 1, H), max(x - R, 0), min(x + R + 1, W)
        c = Lab[max(y - 1, 0):y + 2, max(x - 1, 0):x + 2].reshape(-1, 3).mean(0)
        win = Lab[y0:y1, x0:x1]
        # sector colours at this centre: a px belongs to the object when it is closer to the centre colour than to every sector colour
        Rr = int(np.ceil(2.1 * r)); sy0, sy1, sx0, sx1 = max(y - Rr, 0), min(y + Rr + 1, H), max(x - Rr, 0), min(x + Rr + 1, W)
        gy, gx = np.mgrid[sy0:sy1, sx0:sx1]; rr_ = np.hypot(gy - y, gx - x); an_ = np.arctan2(gy - y, gx - x)
        sec = (((an_ + np.pi) * 8 / (2 * np.pi)).astype(int) % 8); ring_ = (rr_ >= 1.3 * r) & (rr_ <= 2.1 * r); sw = Lab[sy0:sy1, sx0:sx1]
        scol = np.array([sw[ring_ & (sec == k)].mean(0) for k in range(8) if (ring_ & (sec == k)).any()])
        dc = np.linalg.norm(win - c, axis=2); ds = np.min(np.linalg.norm(win[..., None, :] - scol[None, None], axis=3), axis=2)
        m = dc < ds
        yy, xx = np.mgrid[y0:y1, x0:x1]; m &= np.hypot(yy - y, xx - x) <= 1.6 * r
        n, cc = cv2.connectedComponents(m.astype(np.uint8), connectivity=4); lbl = cc[y - y0, x - x0]
        if lbl == 0: continue
        m = cc == lbl
        if m.sum() < 3: continue
        full = np.zeros((H, W), bool); full[y0:y1, x0:x1] = m
        if taken[full].any(): continue
        taken |= cv2.dilate(full.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        ring = (cv2.dilate(full.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & ~full
        out |= ring          # outline just outside the object (its contour px on the surround side)
    return out


def _samp(img, x, y):
    return cv2.remap(img, x.astype(np.float32), y.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def edges(Lab, prevE=None, _TU=None):
    if P['SEG'] == 3 and P.get('V5', 0) and _TU is None:
        # TWO PASSES (V5): the surface repeatability TU must not be raised by clutter. Pass 1 (TU = median of the fine spread over the
        # window, as before) finds the long kept curves (>= LC1 px: object outlines, not texture elements); pass 2 measures TU as the
        # median over the window of the fine spread EXCLUDING px within 2 px of those curves (dense texture has short elements only,
        # so it keeps its high TU; a flat face between table legs / box feet / a ball gets its own low spread back).
        E1 = edges(Lab, prevE, _TU='pass1')
        return edges(Lab, prevE, _TU=E1['Elong'])
    """returns dict(E visible thin edge map, C = max(CTR_1, CTR_2) per px, C1, C2, mag1, nf). SEG=3: E = kept curves + completions,
    comp = completion px, prevE = previous frame's kept curves warped into this frame (temporal support of faint curves) or None."""
    H, W = Lab.shape[:2]
    s3 = P['SEG'] == 3
    if s3:
        # CIE units (L 0..100): one perceptual scale for the floor; the floor of the texture unit is the colour JND (a step the eye
        # cannot see on a perfectly uniform rendered face never counts, whatever the measured spread there)
        Lab = Lab.copy(); Lab[..., 0] *= 100.0 / 255.0
    nf = max(float(np.median(np.linalg.norm(Lab - cv2.blur(Lab, (3, 3)), axis=2))) * 1.4826, P['JND'] if s3 else P['NFMIN'])
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
    # the surface's own repeatability: fine-scale colour spread (sigma 1 window) and its median over a large surrounding area; edge
    # bands are only ~2 px wide at this scale, so clutter does not raise it, dense texture (grain, carpet, speckle) does
    m1f = cv2.GaussianBlur(Lab, (0, 0), 1.0); sdf = np.sqrt(np.maximum(cv2.GaussianBlur(Lab * Lab, (0, 0), 1.0) - m1f * m1f, 0).mean(2)).astype(np.float32)
    TU = P['RK'] * (bigq(sdf, P['TUQ']) if (s3 and P.get('V5', 0) and P['TUQ'] != 0.5) else bigmed(sdf))
    if isinstance(_TU, np.ndarray): TU = P['RK'] * maskmed(sdf, cv2.dilate(_TU.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0, TU / P['RK'])
    if s3: TU = cv2.erode(TU, np.ones((P['TUE'], P['TUE']), np.uint8))
    nfm = nf; nfl = nf
    if s3:
        # floor of the noise unit = max(sensor noise, colour JND, Weber term): a step must exceed a few percent of the local luminance;
        # dY/Y = WF  <=>  dL* = WF (L* + 16) / 3 (L* ~ cube root of Y). Thin lines: LATT x floor (integrated line contrast).
        nfm = np.maximum(nf, P['WF'] * (cv2.GaussianBlur(Lab[..., 0], (0, 0), 2.0) + 16.0) / 3.0).astype(np.float32); nfl = nfm * P['LATT']
    out = {}
    for s in P['SC']:
        Ls = cv2.GaussianBlur(Lab, (0, 0), s); mag, nx, ny = _tensor(Ls)
        w = s; mu = cv2.GaussianBlur(Ls, (0, 0), w); m2 = cv2.GaussianBlur(Ls * Ls, (0, 0), w)
        sd = np.sqrt(np.maximum(m2 - mu * mu, 0).mean(2)).astype(np.float32)
        d = 2 * s + 1      # side points d px away; side spread window sigma s stays clear of the edge band
        if s == P['SC'][0]: n1 = (nx, ny, mag)
        else: nx, ny = n1[0], n1[1]      # the coarse scale is measured across the fine edge's normal (same curve)
        xa, ya, xb, yb = xs + d * nx, ys + d * ny, xs - d * nx, ys - d * ny
        A = _samp(Ls, xa, ya); B = _samp(Ls, xb, yb)
        # unit of the SMOOTHER side (user: a boundary differs clearly from at least one side): side spread + surface repeatability TU
        sdm = np.minimum(_samp(sd, xa, ya) + _samp(TU, xa, ya), _samp(sd, xb, yb) + _samp(TU, xb, yb))
        stp = np.linalg.norm(A - B, axis=2)
        # shading ramp is not a step: subtract what the slopes at the two side points predict over the 2d span
        # (a ramp has slope on BOTH sides: the smaller side slope, so a neighbouring edge under one side point does not cancel a step)
        stp = np.maximum(stp - 2 * d * np.minimum(_samp(mag, xa, ya), _samp(mag, xb, yb)), 0)
        # texture unit for steps: side spread + TU (the surface's fine spread, median over a large area, x RK)
        out[s] = (stp / (sdm + nfm), mag)
    C1, mag1 = out[P['SC'][0]]; C2 = out[P['SC'][1]][0]
    nx, ny = n1[0], n1[1]
    v5 = s3 and P.get('V5', 0)
    if v5:
        d0 = P['D0']; mg = n1[2]
        far = np.maximum(_samp(mg, xs + 3 * nx, ys + 3 * ny), _samp(mg, xs - 3 * nx, ys - 3 * ny))
        ina = _samp(mg, xs + d0 * nx, ys + d0 * ny); inb = _samp(mg, xs - d0 * nx, ys - d0 * ny)
        thin = (far >= P['THN'] * mg) & (np.minimum(ina, inb) <= P['THN'] * mg)
        A0 = _samp(Lab, xs + d0 * nx, ys + d0 * ny); B0 = _samp(Lab, xs - d0 * nx, ys - d0 * ny)
        st0 = np.maximum(np.linalg.norm(A0 - B0, axis=2) - 2 * d0 * np.minimum(ina, inb), 0)
        # only for an object in front of two DIFFERENT outer sides (leg on blue / carpet); a strip between equal outer sides (grout
        # between tiles) is a line for the ridge detector, no flank steps (they made sliver regions along grout)
        A3 = _samp(Lab, xs + 3 * nx, ys + 3 * ny); B3 = _samp(Lab, xs - 3 * nx, ys - 3 * ny)
        thin &= np.linalg.norm(A3 - B3, axis=2) >= P['LSD'] * np.linalg.norm(A0 - B0, axis=2)
        u0 = np.minimum(_samp(sdf, xs + d0 * nx, ys + d0 * ny) + _samp(TU, xs + d0 * nx, ys + d0 * ny),
                        _samp(sdf, xs - d0 * nx, ys - d0 * ny) + _samp(TU, xs - d0 * nx, ys - d0 * ny)) + nfm
        C0 = np.where(thin, st0 / u0, 0).astype(np.float32); C1 = np.maximum(C1, C0)
    ma = _samp(mag1, xs + nx, ys + ny); mb = _samp(mag1, xs - nx, ys - ny)
    nms = (mag1 >= ma) & (mag1 >= mb) & (mag1 > nf * 0.5)
    cand = nms & (C1 >= P['TLO'])
    # THIN LINES (ridges / valleys, e.g. grout): second-derivative line detector at scale RS on the colour image; line contrast =
    # centre vs the mean of both sides RD px away across the line, over the larger side spread (the same texture unit as steps).
    Lr = cv2.GaussianBlur(Lab, (0, 0), P['RS'])
    hxx = sum(cv2.Sobel(Lr[..., c], cv2.CV_32F, 2, 0, ksize=3) for c in range(3)); hyy = sum(cv2.Sobel(Lr[..., c], cv2.CV_32F, 0, 2, ksize=3) for c in range(3))
    hxy = sum(cv2.Sobel(Lr[..., c], cv2.CV_32F, 1, 1, ksize=3) for c in range(3))
    tr = hxx + hyy; dt = np.sqrt((hxx - hyy) ** 2 + 4 * hxy * hxy); l1 = 0.5 * (tr + dt); l2 = 0.5 * (tr - dt)
    big = np.where(np.abs(l1) >= np.abs(l2), l1, l2)
    th = 0.5 * np.arctan2(2 * hxy, hxx - hyy); m1 = np.abs(l1) >= np.abs(l2)       # normal = eigenvector of the larger |eigenvalue|
    rnx = np.where(m1, np.cos(th), -np.sin(th)).astype(np.float32); rny = np.where(m1, np.sin(th), np.cos(th)).astype(np.float32)
    d = P['RD']; xa, ya, xb, yb = xs + d * rnx, ys + d * rny, xs - d * rnx, ys - d * rny
    sd1 = np.sqrt(np.maximum(cv2.GaussianBlur(Lr * Lr, (0, 0), 2.0) - cv2.GaussianBlur(Lr, (0, 0), 2.0) ** 2, 0).mean(2)).astype(np.float32)
    A = _samp(Lr, xa, ya); B = _samp(Lr, xb, yb); side = np.linalg.norm(A - B, axis=2)
    cr = np.linalg.norm(Lr - 0.5 * (A + B), axis=2)
    crp = np.maximum(cr - 0.5 * side, 0)                                   # a line, not a step
    if s3 and P.get('V5', 0):
        AB = B - A; tt = np.clip(((Lr - A) * AB).sum(2) / np.maximum((AB * AB).sum(2), 1e-6), 0, 1)
        crp = np.linalg.norm(Lr - (A + tt[..., None] * AB), axis=2)       # distance of the centre colour to the segment A-B
    # texture unit for lines = the surface's own line response in a large surrounding area (Gaussian sigma RW mean): dense grain /
    # speckle raise it, sparse grout lines on a flat tile do not; plus the side spread (texture next to the line)
    CR = crp / (np.minimum(0.5 * _samp(sd1, xa, ya) + _samp(TU, xa, ya), 0.5 * _samp(sd1, xb, yb) + _samp(TU, xb, yb)) + nfl)
    ra = _samp(np.abs(big), xs + rnx, ys + rny); rb = _samp(np.abs(big), xs - rnx, ys - rny)
    rnms0 = (np.abs(big) >= ra) & (np.abs(big) >= rb) & (np.abs(big) > 0)
    rnms = rnms0 & (CR >= P['RLO'])
    # CONTOUR-INTEGRATED SIGNIFICANCE (one rule for steps and lines): connected curves of candidates; significance = median contrast x
    # sqrt(effective length / L0), effective length = min(px count, extent along the main axis) so wiggly curves count little. Kept when
    # significance >= TV (a short curve needs contrast TV, a long straight faint line much less), or for steps when the curve
    # persists at the coarse scale (median CTR_2 >= TV).
    short_ = []; soft_ = []; clos_ = []; ntemp = [0]; DBG = [] if P.get('DBG') else None
    pd_ = (cv2.dilate(prevE.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) if prevE is not None else None
    E = np.zeros((H, W), bool); Cl = np.zeros((H, W), np.float32); Es = np.zeros((H, W), bool); Elong = np.zeros((H, W), bool)
    for cand_, cf, c2f in ((cand, C1, C2), (rnms & ~cand, CR, None)):
        nc, cl = cv2.connectedComponents(cand_.astype(np.uint8), connectivity=8)
        if nc <= 1: continue
        idx = cl[cand_]; cnt = np.bincount(idx, minlength=nc)
        yy, xx = np.nonzero(cand_)
        o = np.argsort(idx, kind='stable'); cs_ = cf[cand_][o]; c2s = c2f[cand_][o] if c2f is not None else None
        yo, xo = yy[o].astype(float), xx[o].astype(float); st = np.r_[0, np.cumsum(cnt)]
        keep = np.zeros(nc, bool); sig = np.zeros(nc, np.float32)
        for i in range(1, nc):
            if cnt[i] < 3: continue
            a, b = st[i], st[i + 1]
            cov = np.cov(np.stack([xo[a:b], yo[a:b]])); ev = np.linalg.eigvalsh(cov)[-1]
            leff = min(float(cnt[i]), np.sqrt(12 * max(ev, 0)) + 1)
            m1_ = float(np.median(cs_[a:b]))
            if not s3:
                sig[i] = m1_ * np.sqrt(leff / P['L0'])
                keep[i] = sig[i] >= P['TV'] or (c2s is not None and np.median(c2s[a:b]) >= P['TV']); continue
            # SEG=3: clearly above the surface's own variation (median >= CMIN), contour-integrated with a capped length bonus;
            # short curves need 2 TV (or continue a kept curve, below); faint curves need temporal support
            sig[i] = m1_ * np.sqrt(min(leff / P['L0'], P['LCAP'] ** 2))
            c2ok = c2s is not None and np.median(c2s[a:b]) >= P['TV']
            okm = m1_ >= P['CMIN'] - (P['CMIN'] - P['CMINL']) * float(np.clip((leff - P['LC1']) / (P['LC2'] - P['LC1']), 0, 1))
            if c2s is not None:
                m2_ = float(np.median(c2s[a:b]))
                if m2_ > 0 and m1_ / m2_ < P['SOFT'] and m2_ < 2 * P['TV']:
                    if m2_ * np.sqrt(min(leff / P['L0'], P['LCAP'] ** 2)) >= P['TV'] and leff >= P['LMIN']: soft_.append((cl, i))
                    continue
            if DBG is not None: DBG.append(dict(kind='step' if c2s is not None else 'line', ys=yo[a:b].astype(int), xs=xo[a:b].astype(int), m1=m1_, m2=float(np.median(c2s[a:b])) if c2s is not None else None, leff=leff, sig=float(sig[i]), okm=bool(okm), c2ok=bool(c2ok)))
            if okm and (sig[i] >= P['TV'] or c2ok) and (leff >= P['LMIN'] or m1_ >= 2 * P['TV']): keep[i] = True
            elif okm and (sig[i] >= P['TV'] or c2ok): short_.append((cl, i))
            elif prevE is not None and m1_ >= P['TVLO'] * P['CMIN'] and sig[i] >= P['TVLO'] * P['TV'] and leff >= P['LMIN']:
                if pd_[yo[a:b].astype(int), xo[a:b].astype(int)].mean() >= P['PSUP']: keep[i] = True; ntemp[0] += 1
            if not keep[i] and P.get('V5', 0) and m1_ >= P['CLS'] * P['CMIN']: clos_.append((cl, i, c2s is not None))
        Elong |= (keep & (np.r_[0, [min(float(c_), 1e9) for c_ in cnt[1:]]] >= P['LC1']))[cl] & cand_
        E |= keep[cl] & cand_; Cl = np.maximum(Cl, np.where(cand_, sig[cl], 0))
        if c2f is not None: Es = E.copy()          # kept step px (lines added in the second pass)
    if s3:
        # short pieces kept only where they continue a kept curve (touch it within 2 px)
        En = cv2.dilate(E.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        for cl, i in short_:
            m = cl == i
            if (m & En).any(): E |= m
        SH = np.zeros((H, W), bool)
        for cl, i in soft_: SH |= cl == i
        if isinstance(_TU, str): return dict(Elong=Elong)
        nclos = 0; nblob = 0
        if P.get('V5', 0):
            Bo = blobs(Lab, nfm, TU); nblob = int(cv2.connectedComponents(Bo.astype(np.uint8), connectivity=8)[0] - 1)
            E |= Bo; Es |= Bo
            # closure: a clearly visible candidate that closes a contour (new enclosed pocket) is kept whatever its length
            for cl, i, isstep in clos_:
                m = cl == i
                if (m & E).all(): continue
                yy_, xx_ = np.nonzero(m); y0_, y1_, x0_, x1_ = max(yy_.min() - 8, 0), min(yy_.max() + 9, H), max(xx_.min() - 8, 0), min(xx_.max() + 9, W)
                e0 = E[y0_:y1_, x0_:x1_]; e1 = e0 | m[y0_:y1_, x0_:x1_]
                if _pockets(e1) > _pockets(e0):
                    E |= m; nclos += 1
                    if isstep: Es |= m
            # thin object vs line: a kept line px with kept step px on both flanks at >= LDROP px is a thin object's interior
            Ln = E & ~Es
            if Ln.any():
                yy_, xx_ = np.nonzero(Ln); hit = [np.full(len(yy_), np.inf), np.full(len(yy_), np.inf)]
                for k_, sg_ in enumerate((1, -1)):
                    for t in np.arange(1.0, 4.01, 0.5):
                        qy = np.clip(np.round(yy_ + sg_ * t * rny[yy_, xx_]).astype(int), 0, H - 1); qx = np.clip(np.round(xx_ + sg_ * t * rnx[yy_, xx_]).astype(int), 0, W - 1)
                        h_ = Es[qy, qx] & ~np.isfinite(hit[k_]); hit[k_][h_] = t
                drop = (np.minimum(hit[0], hit[1]) >= P['LDROP']) & np.isfinite(hit[0]) & np.isfinite(hit[1])
                # ... and only when its two sides differ (an object in front of two different backgrounds: table leg on blue / carpet);
                # a strip between two equal sides is a line in one surface (grout, seam) and stays a line, no sliver region
                drop &= side[yy_, xx_] >= P['LSD'] * cr[yy_, xx_]
                # decided per line curve: dropped only when both flanks are kept along >= LDF of it (a line whose flank steps are
                # fragmented, e.g. a dark bevel line on a pillar edge, stays one clean line)
                nl_, cll = cv2.connectedComponents(Ln.astype(np.uint8), connectivity=8); ci = cll[yy_, xx_]
                fr = np.bincount(ci, weights=drop.astype(float), minlength=nl_) / np.maximum(np.bincount(ci, minlength=nl_), 1)
                drop = fr[ci] >= P['LDF']
                E[yy_[drop], xx_[drop]] = False
            E = fit_straight(E, Es, mag1, nx, ny, np.abs(big), rnx, rny)
        Ev = E.copy(); E, comp, ctyp = complete3(E, np.maximum(C1, C2) if P.get('V5', 0) else None)
        G2 = out[P['SC'][1]][1] / (cv2.erode(TU, np.ones((7, 7), np.uint8)) + nf)
        return dict(nblob=nblob, nclos=nclos, DBG=DBG, E=E, Ev=Ev, comp=comp, ctyp=ctyp, SH=SH & ~E, C=np.maximum(np.maximum(C1, C2), Cl), C1=C1, C2=C2, CR=CR, mag1=mag1, nf=nf, G2=G2, ntemp=ntemp[0])
    E = complete(E, None)
    G2 = out[P['SC'][1]][1] / (cv2.erode(TU, np.ones((7, 7), np.uint8)) + nf)   # smoother side nearby          # coarse-scale colour gradient in texture units (zone cuts in segment())
    return dict(E=E, C=np.maximum(np.maximum(C1, C2), Cl), C1=C1, C2=C2, CR=CR, mag1=mag1, nf=nf, G2=G2)


def _pockets(e):
    """number of 4-connected non-curve components not touching the window border (enclosed pockets)."""
    n, cc = cv2.connectedComponents((~e).astype(np.uint8), connectivity=4)
    if n <= 1: return 0
    b = np.unique(np.r_[cc[0], cc[-1], cc[:, 0], cc[:, -1]]); return n - 1 - int(np.sum(b > 0))


def _branches(E):
    """ordered pixel chains of the 8-connected curve map E between junction px (>= 3 neighbours) / ends. Returns list of (N, 2) yx."""
    k = np.ones((3, 3), np.float32); nb = cv2.filter2D(E.astype(np.float32), -1, k, borderType=cv2.BORDER_CONSTANT) - E
    J = E & (nb >= 3); B = E & ~J
    n, cl = cv2.connectedComponents(B.astype(np.uint8), connectivity=8)
    out = []
    if n <= 1: return out
    yy, xx = np.nonzero(B); idx = cl[yy, xx]; o = np.argsort(idx, kind='stable'); cnt = np.bincount(idx, minlength=n); st = np.r_[0, np.cumsum(cnt)]
    yy, xx = yy[o], xx[o]
    for i in range(1, n):
        P_ = list(zip(yy[st[i]:st[i + 1]].tolist(), xx[st[i]:st[i + 1]].tolist()))
        if len(P_) < 2: continue
        S = set(P_); nbr = {p: [(p[0] + a, p[1] + b) for a in (-1, 0, 1) for b in (-1, 0, 1) if (a or b) and (p[0] + a, p[1] + b) in S] for p in P_}
        start = min(P_, key=lambda p: len(nbr[p])); chain = [start]; seen = {start}
        while True:
            nx_ = [q for q in nbr[chain[-1]] if q not in seen]
            if not nx_: break
            q = min(nx_, key=lambda q: abs(q[0] - chain[-1][0]) + abs(q[1] - chain[-1][1])); chain.append(q); seen.add(q)
        if len(chain) >= 2: out.append(np.array(chain))
    return out


def _dp(c, tol):
    """Douglas-Peucker split indices of an ordered chain c (N, 2)."""
    def rec(i, j):
        if j - i < 2: return []
        p, q = c[i].astype(float), c[j].astype(float); d = q - p; L = np.hypot(*d)
        seg = c[i + 1:j].astype(float) - p
        dist = np.abs(seg[:, 0] * d[1] - seg[:, 1] * d[0]) / L if L > 0 else np.hypot(seg[:, 0], seg[:, 1])
        k = int(np.argmax(dist))
        if dist[k] <= tol: return []
        m = i + 1 + k; return rec(i, m) + [m] + rec(m, j)
    return [0] + rec(0, len(c) - 1) + [len(c) - 1]


def fit_straight(E, Es, mag, nx, ny, rmag, rnx, rny):
    """LOCALISATION (V5): straight pieces (DP tolerance DPT) of kept curves >= LFIT px: sub-pixel positions (parabolic peak of the gradient
    magnitude - steps - or of the ridge response - lines - along the normal at -1, 0, +1) fitted by a total-least-squares line; when
    rms <= FRMS and max residual <= FMAX px the piece is rasterised from the fit (8-connected) between the projections of its ends, the
    original end px are kept and joined (junctions stay connected)."""
    H, W = E.shape; out = E.copy()
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
    def sub(m, ux, uy):
        a = _samp(m, xs + ux, ys + uy); b = _samp(m, xs - ux, ys - uy); den = a - 2 * m + b
        return np.where(den < -1e-6, np.clip(0.5 * (b - a) / den, -0.5, 0.5), 0)   # offset along +u (a at +u)
    with np.errstate(divide="ignore", invalid="ignore"): os_ = sub(mag, nx, ny); or_ = sub(rmag, rnx, rny)
    offy = np.where(Es, os_ * ny, or_ * rny); offx = np.where(Es, os_ * nx, or_ * rnx)
    for c in _branches(E):
        if len(c) < P['LFIT']: continue
        cf = np.stack([c[:, 0] + offy[c[:, 0], c[:, 1]], c[:, 1] + offx[c[:, 0], c[:, 1]]], 1)   # sub-pixel chain
        cut = _dp(cf, P['DPT'])                                                                  # split on the sub-pixel positions
        for i0, i1 in zip(cut[:-1], cut[1:]):
            seg = c[i0:i1 + 1]
            if len(seg) < P['LFIT']: continue
            py = cf[i0:i1 + 1, 0]; px = cf[i0:i1 + 1, 1]
            m_ = np.array([px.mean(), py.mean()]); Q = np.stack([px - m_[0], py - m_[1]], 1)
            ev, evec = np.linalg.eigh(Q.T @ Q); u = evec[:, 1]; nrm = evec[:, 0]
            r = Q @ nrm
            if np.sqrt((r * r).mean()) > P['FRMS'] or np.abs(r).max() > P['FMAX']: continue
            ta, tb = float(Q[0] @ u), float(Q[-1] @ u)
            pa = m_ + ta * u; pb = m_ + tb * u
            inner = seg[1:-1]; out[inner[:, 0], inner[:, 1]] = False
            ia = (int(round(pa[0])), int(round(pa[1]))); ib = (int(round(pb[0])), int(round(pb[1])))
            o8 = out.view(np.uint8)
            cv2.line(o8, ia, ib, 1, 1); cv2.line(o8, (int(seg[0, 1]), int(seg[0, 0])), ia, 1, 1); cv2.line(o8, (int(seg[-1, 1]), int(seg[-1, 0])), ib, 1, 1)
    return out


def complete(E, weak):
    """CONTOUR COMPLETION (good continuation). 1. hysteresis: weak edge / line px (NMS maxima above WLO) 8-connected to a kept curve
    continue it (a faint stretch of a significant contour). 2. endpoint bridging: from each curve end, the tangent over its last GT px
    is followed up to GB px; reaching another curve (not the own last GT px) draws the straight bridge."""
    H, W = E.shape
    if weak is not None:
        n, cl = cv2.connectedComponents((E | weak).astype(np.uint8), connectivity=8)
        if n > 1:
            ok = np.bincount(cl[E], minlength=n) > 0; ok[0] = False; E = ok[cl]
    k = np.ones((3, 3), np.float32); nb = cv2.filter2D(E.astype(np.float32), -1, k, borderType=cv2.BORDER_CONSTANT) - E
    ys, xs = np.nonzero(E & (nb <= 1.5))
    if not len(ys): return E
    _, cl = cv2.connectedComponents(E.astype(np.uint8), connectivity=8)
    out = E.copy(); gt, gb = P['GT'], P['GB']
    for y, x in zip(ys, xs):
        y0, y1, x0, x1 = max(y - gt, 0), min(y + gt + 1, H), max(x - gt, 0), min(x + gt + 1, W)
        py, px = np.nonzero(E[y0:y1, x0:x1] & (cl[y0:y1, x0:x1] == cl[y, x]))
        if len(py) < 3: continue
        dx, dy = x - (px + x0).mean(), y - (py + y0).mean(); L = np.hypot(dx, dy)
        if L < 1.0: continue
        dx, dy = dx / L, dy / L
        own = set(zip((py + y0).tolist(), (px + x0).tolist()))
        for t in range(2, gb + 1):
            qy, qx = int(round(y + dy * t)), int(round(x + dx * t))
            if not (0 <= qy < H and 0 <= qx < W): break
            if E[qy, qx] and (qy, qx) not in own:
                cv2.line(out.view(np.uint8), (int(x), int(y)), (qx, qy), 1, 1); break
    return out


def _ends(E):
    """curve endpoints (<= 1 8-neighbour) with the outward tangent over the last GT px of their own curve; also curve lengths."""
    H, W = E.shape
    k = np.ones((3, 3), np.float32); nb = cv2.filter2D(E.astype(np.float32), -1, k, borderType=cv2.BORDER_CONSTANT) - E
    # ends: <= 1 neighbour, or 2 neighbours touching each other (staircase tip of an 8-connected curve)
    e1 = E & (nb <= 1.5); ys2, xs2 = np.nonzero(E & (nb > 1.5) & (nb < 2.5)); Ep = np.pad(E, 1)
    for y, x in zip(ys2, xs2):
        q = np.argwhere(Ep[y:y + 3, x:x + 3]); q = q[~((q[:, 0] == 1) & (q[:, 1] == 1))]
        if len(q) == 2 and np.abs(q[0] - q[1]).max() <= 1: e1[y, x] = True
    ys, xs = np.nonzero(e1)
    n, cl = cv2.connectedComponents(E.astype(np.uint8), connectivity=8); ln = np.bincount(cl.ravel(), minlength=n)
    out = []; gt = P['GT']
    for y, x in zip(ys, xs):
        y0, y1, x0, x1 = max(y - gt, 0), min(y + gt + 1, H), max(x - gt, 0), min(x + gt + 1, W)
        py, px = np.nonzero(cl[y0:y1, x0:x1] == cl[y, x])
        if len(py) < 3: continue
        dx, dy = x - (px + x0).mean(), y - (py + y0).mean(); L = np.hypot(dx, dy)
        if L < 0.7: continue
        out.append((y, x, dy / L, dx / L, cl[y, x], ln[cl[y, x]]))
    return out, cl


def complete3(E, Cm=None):
    """CONTOUR COMPLETION ONLY WITH EVIDENCE (user 2027-01-01), straight segments, returned separately with their evidence type:
    'T'   occlusion: a curve end within TGAP px of another curve that it meets at an angle (|cos| <= TANG): T-junction / contact-cover
          break (the ending contour runs under an occluding contour or onto the ground-contact line);
    'line' shape regularity: two ends continue the same straight line (both tangents vs the connecting line cos >= CSTR) or the same
          smooth curve (cocircular, tangent angles to the connecting line equal within CCO, each <= 0.5 rad), within DEE px; also an
          end whose straight tangent extension (<= GBMAX, <= half its curve length) meets a curve running in the same direction;
    'border' the image frame occludes: an end within BB px of the border continued along its tangent.
    Any other gap stays open (both sides remain one region)."""
    H, W = E.shape; out = E.copy(); ends, cl = _ends(E)
    typ = {k: np.zeros((H, W), np.uint8) for k in ('T', 'line', 'border')}
    def cdir(qy, qx, c):
        y0, y1, x0, x1 = max(qy - 3, 0), min(qy + 4, H), max(qx - 3, 0), min(qx + 4, W)
        py, px = np.nonzero(cl[y0:y1, x0:x1] == c)
        if len(py) < 3: return None
        ev, evec = np.linalg.eigh(np.cov(np.stack([px, py]).astype(float)))
        return evec[1, 1], evec[0, 1]       # (dy, dx) of the main axis
    v5 = Cm is not None
    for y, x, dy, dx, c, ln in ends:
        reach = int(min(P['GBMAX'], max(P['TGAP'], 0.5 * ln))); py_, px_ = y, x
        for t in range(1, reach + 1):
            qy, qx = int(round(y + dy * t)), int(round(x + dx * t))
            if v5 and 0 <= qy < H and 0 <= qx < W and t >= 2 and abs(qy - py_) == 1 and abs(qx - px_) == 1 and not E[qy, qx]:
                # supercover: a diagonal ray step passes between two 4-neighbours; a curve px there is crossed
                for sy, sx in ((py_, qx), (qy, px_)):
                    if E[sy, sx] and (cl[sy, sx] != c or t > P['GT'] + 2): qy, qx = sy, sx; break
            py_, px_ = qy, qx
            if not (0 <= qy < H and 0 <= qx < W):
                if t <= P['BB'] + 1: cv2.line(typ['border'], (int(x), int(y)), (int(np.clip(qx, 0, W - 1)), int(np.clip(qy, 0, H - 1))), 1, 1)
                break
            if t >= 2 and E[qy, qx] and (cl[qy, qx] != c or t > P['GT'] + 2):
                dd = cdir(qy, qx, cl[qy, qx])
                if dd is None: break
                cs = abs(dd[0] * dy + dd[1] * dx)
                if cs <= P['TANG'] and t <= P['TGAP']: cv2.line(typ['T'], (int(x), int(y)), (qx, qy), 1, 1)
                elif cs >= P['CSTR']: cv2.line(typ['line'], (int(x), int(y)), (qx, qy), 1, 1)
                break
    if len(ends) > 1:
        A = np.array([(e[0], e[1], e[2], e[3], e[4]) for e in ends], float)
        dyy = A[None, :, 0] - A[:, None, 0]; dxx = A[None, :, 1] - A[:, None, 1]; d = np.hypot(dyy, dxx) + 1e-6
        ca = np.clip((A[:, None, 2] * dyy + A[:, None, 3] * dxx) / d, -1, 1)
        cb = np.clip(-(A[None, :, 2] * dyy + A[None, :, 3] * dxx) / d, -1, 1)
        aa, ab = np.arccos(ca), np.arccos(cb)
        ok = (d <= P['DEE']) & (d >= 1.5) & (A[:, None, 4] != A[None, :, 4]) & (
            ((ca >= P['CSTR']) & (cb >= P['CSTR'])) | ((np.abs(aa - ab) <= P['CCO']) & (aa <= 0.5) & (ab <= 0.5)))
        for i, j in zip(*np.nonzero(np.triu(ok))):
            cv2.line(typ['line'], (int(A[i, 1]), int(A[i, 0])), (int(A[j, 1]), int(A[j, 0])), 1, 1)
        # corner closure (regular shape): rays y_i + t_i u_i, t_i in (0, DEE], intersect; ends i and j on different curves
        den = A[:, None, 2] * A[None, :, 3] - A[:, None, 3] * A[None, :, 2]          # cross(u_i, u_j) in (dy, dx)
        with np.errstate(divide='ignore', invalid='ignore'):
            ti = (dyy * A[None, :, 3] - dxx * A[None, :, 2]) / den; tj = (dyy * A[:, None, 3] - dxx * A[:, None, 2]) / den
        okc = (np.abs(den) >= 0.5) & (ti > 0.5) & (ti <= P['DEE']) & (tj > 0.5) & (tj <= P['DEE']) & (A[:, None, 4] != A[None, :, 4]) & ~ok
        for i, j in zip(*np.nonzero(np.triu(okc))):
            X = (int(round(A[i, 1] + ti[i, j] * A[i, 3])), int(round(A[i, 0] + ti[i, j] * A[i, 2])))
            if not (0 <= X[0] < W and 0 <= X[1] < H): continue
            cv2.line(typ['line'], (int(A[i, 1]), int(A[i, 0])), X, 1, 1); cv2.line(typ['line'], (int(A[j, 1]), int(A[j, 0])), X, 1, 1)
    # junction gaps and border for ends still open
    cur = E | (sum(typ.values()) > 0)
    done = (cv2.filter2D(cur.astype(np.float32), -1, np.ones((3, 3), np.float32), borderType=cv2.BORDER_CONSTANT) - cur) > 1.5
    if v5:
        # an end is closed only when a px of ANOTHER curve or a completion touches it (staircase tips have 2 own neighbours)
        oth = cur & ~E
        def done_(y, x, c):
            w = (slice(max(y - 1, 0), y + 2), slice(max(x - 1, 0), x + 2))
            return bool((oth[w]).any() or (E[w] & (cl[w] != c)).any())
    r = int(np.ceil(P['JG'])); still = []
    for y, x, dy, dx, c, ln in ends:
        if (done_(y, x, c) if v5 else done[y, x]): continue
        y0, y1, x0, x1 = max(y - r, 0), min(y + r + 1, H), max(x - r, 0), min(x + r + 1, W)
        nbh = cl[max(y - 1, 0):y + 2, max(x - 1, 0):x + 2]
        py, px = np.nonzero(cur[y0:y1, x0:x1] & (cl[y0:y1, x0:x1] != c))
        if len(py):
            dd = np.hypot(py + y0 - y, px + x0 - x); k = int(np.argmin(dd))
            if dd[k] <= P['JG']: cv2.line(typ['T'], (int(x), int(y)), (int(px[k] + x0), int(py[k] + y0)), 1, 1); continue
        db = [y, H - 1 - y, x, W - 1 - x]; k = int(np.argmin(db))
        if db[k] <= P['BB']:
            q = [(x, 0), (x, H - 1), (0, y), (W - 1, y)][k]; cv2.line(typ['border'], (int(x), int(y)), q, 1, 1); continue
        still.append((y, x, c, ln, dy, dx))
    if v5:
        # GAP CLOSURE ALONG THE COLOUR STEP: an end still open is joined along the shortest 8-connected path of colour-step px
        # (Cm >= GCL) to a px of another curve / completion within GPR steps (own curve only beyond GT + 2 px from the end)
        typ['path'] = np.zeros((H, W), np.uint8); cur = E | (sum(typ.values()) > 0); R_ = P['GPR']
        import collections
        for y, x, c, ln, edy, edx in still:
            if ln < P['LMIN']: continue
            edir = (edy, edx)
            prev = {(y, x): None}; q = collections.deque([(y, x, 0)]); hit = None
            while q and hit is None:
                vy, vx, dd = q.popleft()
                if dd >= R_: continue
                for a in (-1, 0, 1):
                    for b in (-1, 0, 1):
                        uy, ux = vy + a, vx + b
                        if (a == 0 and b == 0) or not (0 <= uy < H and 0 <= ux < W) or (uy, ux) in prev: continue
                        if cur[uy, ux]:
                            # target: another curve (never the own one: that made small loops) or a completion, ahead of the end
                            if E[uy, ux] and cl[uy, ux] == c: continue
                            if (uy - y) * edir[0] + (ux - x) * edir[1] < 0: continue
                            prev[(uy, ux)] = (vy, vx); hit = (uy, ux); break
                        if Cm[uy, ux] >= P['GCL']: prev[(uy, ux)] = (vy, vx); q.append((uy, ux, dd + 1))
                    if hit is not None: break
            if hit is not None and dd + 1 > 1:
                p = prev[hit]
                while p is not None and p != (y, x): typ['path'][p] = 1; p = prev[p]
    ctyp = {k: (v > 0) & ~E for k, v in typ.items()}
    for v in ctyp.values(): out |= v
    return out, out & ~E, ctyp


def texture_zones(Ev):
    """dense-edge texture zones: a fine repetitive texture (checkerboard, carpet, far stripes) at a scale above its element is ONE
    textured region. Zone = visible-curve density in a TW x TW window >= TD, closed over TCL px, >= TAZ px. Returns (zone mask,
    interior = zone eroded 2 px: curves there are interior texture edges, not region boundaries)."""
    dens = cv2.boxFilter(Ev.astype(np.float32), -1, (P['TW'], P['TW']))
    Z = (dens >= P['TD']).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (P['TCL'], P['TCL']))
    Z = cv2.morphologyEx(Z, cv2.MORPH_CLOSE, k); Z = cv2.morphologyEx(Z, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, zl = cv2.connectedComponents(Z, connectivity=8); cnt = np.bincount(zl.ravel(), minlength=n); okz = cnt >= P['TAZ']; okz[0] = False
    Z = okz[zl]; I = cv2.erode(Z.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    return Z, I


def segment3(Lab, Ed):
    """REGIONS ONLY FROM VISIBLE CURVES (SEG=3, user bt3 feedback 2027-01-01). Barrier = kept visible curves + completion segments +
    texture-zone outlines, minus interior texture edges; regions = 4-connected components of the non-barrier px (8-connected curves
    block them), so a gap that completion could not close leaves both sides ONE region, never an invented line. Barrier px (and
    enclosed pockets < MINA px) are then assigned to an adjacent region by a watershed restricted to them, so every region boundary
    lies on a barrier px or next to it. Returns (lab, info dict with the masks for drawing / metrics)."""
    H, W = Lab.shape[:2]; E = Ed['E']; Z, I = texture_zones(Ed['Ev'])
    tex = E & I; zo = Z & ~(cv2.erode(Z.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
    bar = (E & ~I) | zo
    n, cc = cv2.connectedComponents((~bar).astype(np.uint8), connectivity=4)
    cnt = np.bincount(cc.ravel(), minlength=n); tiny = cnt < P['MINA']; tiny[0] = True
    mk = np.where(tiny[cc] | bar, 0, cc).astype(np.int32)
    img8 = np.clip(cv2.GaussianBlur(Lab, (0, 0), 1.0), 0, 255).astype(np.uint8)
    if mk.max() == 0: mk[:] = 1
    cv2.watershed(img8, mk)
    for _ in range(6):
        un = mk <= 0
        if not un.any(): break
        dl = cv2.dilate(np.where(mk > 0, mk, 0).astype(np.float32), np.ones((3, 3), np.uint8)).astype(np.int32); mk[un] = dl[un]
    mk[mk <= 0] = 1
    lab = np.unique(mk, return_inverse=True)[1].reshape(H, W).astype(np.int32)
    return lab, dict(bar=bar, tex=tex, zo=zo & ~E, Z=Z, comp=Ed['comp'] & ~I, ctyp={k: v & ~I for k, v in Ed['ctyp'].items()}, SH=Ed['SH'])


def segment(Lab, E, G2=None):
    """REGIONS FROM VISIBLE CURVES (default, SEG=2): markers = connected zones farther than MR px from every kept curve (gaps in a
    contour up to ~2 MR px are closed: the zones on both sides stay apart), plus isolated thin zones (farther than MR2 px, no MR zone
    inside, >= MINA px) for thin objects; a watershed on the curve-guided image (curves blurred 1 px + a small share of colour) grows
    them: boundaries settle on the curves and across gaps where the two fronts meet. A curve fragment that ends inside a surface does
    not split it (the zone flows around its end). Thin lines (grout) become the boundary itself, no sliver regions."""
    if P['SEG'] == 1: return segment_sp(Lab, E)
    if P['SEG'] == 3: raise ValueError('SEG=3: use segment3(Lab, Ed)')
    H, W = Lab.shape[:2]
    # curves ending within BB px of the image border are continued straight to it (NMS / sampling stop short of the border; otherwise
    # zones would connect along the frame edge)
    B = P['BB']; E = E.copy()
    for x in np.nonzero(E[:B].any(0))[0]: E[:np.nonzero(E[:B, x])[0].max() + 1, x] = True
    for x in np.nonzero(E[-B:].any(0))[0]: E[H - B + np.nonzero(E[-B:, x])[0].min():, x] = True
    for y in np.nonzero(E[:, :B].any(1))[0]: E[y, :np.nonzero(E[y, :B])[0].max() + 1] = True
    for y in np.nonzero(E[:, -B:].any(1))[0]: E[y, W - B + np.nonzero(E[y, -B:])[0].min():] = True
    dist = cv2.distanceTransform((~E).astype(np.uint8), cv2.DIST_L2, 3)
    # zones are also cut where the coarse colour gradient is significant in texture units (G2 >= ZG): a colour change that is not a
    # kept curve (e.g. a textured hedge against a smooth pot) still separates zones; texture and shading ramps stay below ZG
    flat = np.ones((H, W), bool) if G2 is None else G2 < P['ZG']
    n1, z1 = cv2.connectedComponents(((dist > P['MR']) & flat).astype(np.uint8), connectivity=4)
    n2, z2 = cv2.connectedComponents(((dist > P['MR2']) & flat).astype(np.uint8), connectivity=4)
    mk = z1.astype(np.int32).copy(); nx = n1
    has = np.bincount(z2[z1 > 0], minlength=n2) > 0; c2 = np.bincount(z2.ravel(), minlength=n2)
    for i in np.nonzero(~has & (c2 >= P['MINA']))[0]:
        if i == 0: continue
        mk[z2 == i] = nx; nx += 1
    ge = cv2.GaussianBlur(E.astype(np.float32), (0, 0), 1.0); ge = ge / max(float(ge.max()), 1e-6) * 200
    gimg = np.clip(ge[..., None] + 0.25 * cv2.GaussianBlur(Lab, (0, 0), 1.0), 0, 255).astype(np.uint8)
    cv2.watershed(gimg, mk)
    for _ in range(4):
        un = mk <= 0
        if not un.any(): break
        dl = cv2.dilate(np.where(mk > 0, mk, 0).astype(np.float32), np.ones((3, 3), np.uint8)).astype(np.int32); mk[un] = dl[un]
    mk[mk <= 0] = 1
    return np.unique(mk, return_inverse=True)[1].reshape(H, W).astype(np.int32)


def segment_sp(Lab, E):
    """(SEG=1, older) superpixels + visibility merging -> label map (int32, 0..n-1)."""
    H, W = Lab.shape[:2]; sp = P['SPX']
    En = cv2.dilate(E.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    mk = np.zeros((H, W), np.int32); nx = 1
    for y in range(sp // 2, H, sp):
        for x in range(sp // 2, W, sp):
            if not En[y, x]: mk[y, x] = nx; nx += 1
    img8 = np.clip(cv2.GaussianBlur(Lab, (0, 0), 1.0), 0, 255).astype(np.uint8)
    cv2.watershed(img8, mk)
    for _ in range(4):
        un = mk <= 0
        if not un.any(): break
        dl = cv2.dilate(np.where(mk > 0, mk, 0).astype(np.float32), np.ones((3, 3), np.uint8)).astype(np.int32); mk[un] = dl[un]
    mk[mk <= 0] = 1
    u, lab = np.unique(mk, return_inverse=True); lab = lab.reshape(H, W); n = len(u)
    cnt = np.bincount(lab.ravel(), minlength=n).astype(np.float64)
    S1 = np.stack([np.bincount(lab.ravel(), weights=Lab[..., c].ravel(), minlength=n) for c in range(3)], 1)
    S2 = np.stack([np.bincount(lab.ravel(), weights=(Lab[..., c] ** 2).ravel(), minlength=n) for c in range(3)], 1)
    # shared boundary counts (px pairs) and visible counts
    keys = []; vis = []
    for a, b, ea, eb in ((lab[:, :-1], lab[:, 1:], En[:, :-1], En[:, 1:]), (lab[:-1], lab[1:], En[:-1], En[1:])):
        s = a != b; i = np.minimum(a[s], b[s]); j = np.maximum(a[s], b[s]); keys.append(i.astype(np.int64) * n + j); vis.append((ea[s] | eb[s]))
    keys = np.concatenate(keys); vis = np.concatenate(vis)
    uk, inv = np.unique(keys, return_inverse=True); bc = np.bincount(inv).astype(float); bv = np.bincount(inv, weights=vis).astype(float)
    adj = [dict() for _ in range(n)]
    for k, c, v in zip(uk, bc, bv):
        i, j = int(k // n), int(k % n); adj[i][j] = [c, v]; adj[j][i] = adj[i][j]
    par = np.arange(n); alive = np.ones(n, bool)

    def score(i, j):
        c, v = adj[i][j]; fv = v / c
        mi, mj = S1[i] / cnt[i], S1[j] / cnt[j]; dm = float(np.linalg.norm(mi - mj))
        sdi = np.sqrt(max((S2[i] / cnt[i] - mi * mi).mean(), 0)); sdj = np.sqrt(max((S2[j] / cnt[j] - mj * mj).mean(), 0))
        sim = cnt[i] >= 30 and cnt[j] >= 30 and dm < P['KS'] * max(sdi, sdj)
        merge = fv < P['VF']     # user 2027-01-01: no merge across a significant line, whatever the side colours (sim unused)
        return (fv + 0.01 * dm / (max(sdi, sdj) + 1.0)), merge

    hp = []
    for i in range(n):
        for j in adj[i]:
            if j > i:
                s_, m_ = score(i, j)
                if m_: heapq.heappush(hp, (s_, i, j))
    while hp:
        s_, i, j = heapq.heappop(hp)
        if not (alive[i] and alive[j]) or j not in adj[i]: continue
        s2, m_ = score(i, j)
        if not m_: continue
        if abs(s2 - s_) > 1e-9: heapq.heappush(hp, (s2, i, j)); continue
        if cnt[j] > cnt[i]: i, j = j, i
        # merge j into i
        alive[j] = False; par[j] = i; cnt[i] += cnt[j]; S1[i] += S1[j]; S2[i] += S2[j]
        del adj[i][j]; del adj[j][i]
        for k, cv in list(adj[j].items()):
            del adj[k][j]
            if k in adj[i]: adj[i][k][0] += cv[0]; adj[i][k][1] += cv[1]
            else: adj[i][k] = [cv[0], cv[1]]; adj[k][i] = adj[i][k]
        adj[j] = {}
        for k in adj[i]:
            s3, m3 = score(i, k)
            if m3: heapq.heappush(hp, (s3, min(i, k), max(i, k)))
    def fd(x):
        while par[x] != x: par[x] = par[par[x]]; x = par[x]
        return x
    root = np.array([fd(x) for x in range(n)])
    # tiny regions -> most similar neighbour
    for i in np.nonzero(alive & (cnt < P['MINA']))[0]:
        if not adj[i]: continue
        mi = S1[i] / cnt[i]; k = min(adj[i], key=lambda k: np.linalg.norm(S1[k] / cnt[k] - mi)); root[root == i] = k
        alive[i] = False
    out = np.unique(root[lab], return_inverse=True)[1].reshape(H, W).astype(np.int32)
    return snap(out, Lab, E)


def snap(lab, Lab, E):
    """boundary LOCALISATION on the visible edges: each region keeps its core (5x5 window all the region; thin regions their 3x3 core,
    else all px); the band around boundaries is re-flooded by a watershed whose guide image is the visible-edge map (blurred 1 px) plus
    a small share of the fine colour image: boundaries settle on the E lines; where no E exists the colour decides (straight, no wiggle
    across flat areas because the flat guide gives no reason to bend)."""
    H, W = lab.shape; l1 = (lab + 1).astype(np.int32); f = l1.astype(np.float32)
    c5 = cv2.erode(f, np.ones((5, 5), np.uint8)) == cv2.dilate(f, np.ones((5, 5), np.uint8))
    c3 = cv2.erode(f, np.ones((3, 3), np.uint8)) == cv2.dilate(f, np.ones((3, 3), np.uint8))
    n1 = int(l1.max()) + 1; h5 = np.bincount(l1[c5], minlength=n1) > 0; h3 = np.bincount(l1[c3], minlength=n1) > 0
    core = c5 | (c3 & ~h5[l1]) | (~h5[l1] & ~h3[l1])
    mk = np.where(core, l1, 0).astype(np.int32)
    ge = cv2.GaussianBlur(E.astype(np.float32), (0, 0), 1.0); ge = ge / max(float(ge.max()), 1e-6) * 200
    gimg = np.clip(ge[..., None] + 0.25 * cv2.GaussianBlur(Lab, (0, 0), 1.0), 0, 255).astype(np.uint8)
    cv2.watershed(gimg, mk)
    for _ in range(3):
        un = mk <= 0
        if not un.any(): break
        dl = cv2.dilate(np.where(mk > 0, mk, 0).astype(np.float32), np.ones((3, 3), np.uint8)).astype(np.int32); mk[un] = dl[un]
    mk = np.where(mk > 0, mk, l1)
    return np.unique(mk - 1, return_inverse=True)[1].reshape(H, W).astype(np.int32)


def bmap(lab):
    b = np.zeros(lab.shape, bool); b[:, 1:] |= lab[:, 1:] != lab[:, :-1]; b[1:] |= lab[1:] != lab[:-1]; return b


def metrics(lab, C, tv=None):
    """boundary px count and fraction of boundary px with contrast-to-texture ratio (3x3 max of C) >= TV."""
    tv = P['TV'] if tv is None else tv
    b = bmap(lab); cm = cv2.dilate(C.astype(np.float32), np.ones((3, 3), np.uint8))
    nb = int(b.sum()); return nb, float((cm[b] >= tv).mean()) if nb else 1.0
