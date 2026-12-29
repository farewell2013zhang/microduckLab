# bev.py: floor bird's-eye views from one camera frame and their 2-D alignment.
# Upright frame (360x640) = MuJoCo render (640x360) turned 90 deg clockwise: upright (u,v) <- render (ur=v, vr=359-u).
# Camera ray in MuJoCo cam axes (x right, y up, -z view): ((v-320)/f, (u-179.5)/f, -1).
import numpy as np, cv2, math
F = 180 / math.tan(math.radians(22.5))
RES, NX, NY = 0.03, 100, 80
VAR0 = 6.0 ** 2  # variance floor per cell (Lab units^2): flat overlaps cannot score high   # 3 cm cells; forward 0..3 m, lateral +-1.2 m
T_ = np.load('/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053/truth_map.npz')
OCC, TR, TX0, TY0 = T_['occ'].astype(bool), float(T_['res']), float(T_['x0']), float(T_['y0'])
def ground_frame(pos, R):
    v = -R[:, 2]; h = math.atan2(v[1], v[0]); return pos[0], pos[1], h
def make(img, pos, R, wallmask=True):
    """BEV in the camera's ground frame: row i = forward (i+0.5)*RES, col j = lateral left (NY/2-j-0.5)*RES.
    Returns float32 image (NX,NY,3) and mask. wallmask: cells behind the first wall along the camera ray are dropped
    (stand-in for the robot's own local ToF map)."""
    gx, gy, h = ground_frame(pos, R)
    fw = (np.arange(NX) + 0.5) * RES; lt = (NY / 2 - np.arange(NY) - 0.5) * RES
    FW, LT = np.meshgrid(fw, lt, indexing='ij')
    X = gx + FW * math.cos(h) - LT * math.sin(h); Y = gy + FW * math.sin(h) + LT * math.cos(h)
    P = np.stack([X - pos[0], Y - pos[1], -pos[2] * np.ones_like(X)], -1) @ R  # cam coords
    ok = P[..., 2] < -1e-3
    z = np.where(ok, -P[..., 2], 1)
    ur = 320 + F * P[..., 0] / z; vr = 180 - F * P[..., 1] / z
    u = 359 - vr; v = ur
    ok &= (u >= 0) & (u < 359) & (v >= 0) & (v < 639)
    B = cv2.remap(img.astype(np.float32), u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR)
    if wallmask:
        # ray from the camera ground point to each cell; drop when a wall cell lies in between (or on it)
        n = 40; s = np.linspace(0.05, 1.0, n)[:, None, None]
        xs = gx + (X - gx)[None] * s; ys = gy + (Y - gy)[None] * s
        ii = ((xs - TX0) / TR).astype(int); jj = ((ys - TY0) / TR).astype(int)
        inb = (ii >= 0) & (ii < OCC.shape[1]) & (jj >= 0) & (jj < OCC.shape[0])
        hit = np.zeros(ii.shape, bool); hit[inb] = OCC[jj[inb], ii[inb]]
        ok &= ~hit.any(0)
    # far cells are blurry in the image: keep up to 2.5 m
    ok &= FW < 2.5
    return B, ok
def _ncc_maps(A, Am, B, Bm, shape):
    """masked normalised cross-correlation of B shifted over A (Padfield), all shifts, summed over channels."""
    fa = lambda x: np.fft.rfft2(x, shape)
    ia = lambda x: np.fft.irfft2(x, shape)
    Bf = lambda x: np.fft.rfft2(x[::-1, ::-1], shape)
    Am_, Bm_ = Am.astype(np.float64), Bm.astype(np.float64)
    FAm, FBm = fa(Am_), Bf(Bm_)
    N = np.maximum(np.round(ia(FAm * FBm)), 0)
    tot = 0
    for ch in range(A.shape[2]):
        a = A[..., ch] * Am_; b = B[..., ch] * Bm_
        Fa, Fb, Fa2, Fb2 = fa(a), Bf(b), fa(a * a), Bf(b * b)
        sab = ia(Fa * Fb); sa = ia(Fa * FBm); sb = ia(FAm * Fb); sa2 = ia(Fa2 * FBm); sb2 = ia(FAm * Fb2)
        Nn = np.maximum(N, 1)
        num = sab - sa * sb / Nn
        den = np.sqrt((np.maximum(sa2 - sa * sa / Nn, 0) + Nn * VAR0) * (np.maximum(sb2 - sb * sb / Nn, 0) + Nn * VAR0))
        tot = tot + num / den
    return tot / A.shape[2], N
def rot(B, Bm, th):
    """rotate a BEV about its frame origin (row -0.5, col NY/2) by th (left turn positive) into the same grid."""
    c, s = math.cos(th), math.sin(th)
    # a point (fw, lt) of B goes to (c fw - s lt, s fw + c lt); fill output by inverse mapping
    i, j = np.meshgrid(np.arange(NX), np.arange(NY), indexing='ij')
    fw = (i + 0.5) * RES; lt = (NY / 2 - j - 0.5) * RES
    fb = c * fw + s * lt; lb = -s * fw + c * lt
    ib = (fb / RES - 0.5).astype(np.float32); jb = (NY / 2 - lb / RES - 0.5).astype(np.float32)
    R = cv2.remap(B, jb, ib, cv2.INTER_LINEAR, borderValue=0)
    Rm = cv2.remap(Bm.astype(np.float32), jb, ib, cv2.INTER_NEAREST, borderValue=0) > 0.5
    return R, Rm
def align(A, Am, B, Bm, ths, min_overlap=300):
    """best (score, th, dfw, dlt, overlap) with B's frame = A's frame turned by th and shifted by (dfw, dlt) (B frame
    origin expressed in A's ground frame, metres). Also returns the per-angle best list for ambiguity checks."""
    shape = (2 * NX, 2 * NY)
    best = []
    for th in ths:
        Br, Brm = rot(B, Bm, th)
        S, N = _ncc_maps(A, Am, Br, Brm, shape)
        S = np.where(N >= min_overlap, S, -1)
        k = np.unravel_index(np.argmax(S), S.shape)
        # correlation index k: B shifted by (k0-(NX-1), k1-(NY-1)) cells over A
        best.append((float(S[k]), th, (k[0] - (NX - 1)) * RES, -(k[1] - (NY - 1)) * RES, int(N[k])))
    return max(best), best
def align_kappa(A, Am, B, Bm, ths, K, min_overlap=300):
    """A, B: colour label images (ints 0..K-1). Score per shift = Cohen's kappa of label agreement over the overlap:
    (agree - chance) / (N - chance), chance = sum_k nA_k nB_k / N. Flat-vs-flat overlaps give 0."""
    nx, ny = A.shape; shape = (2 * nx, 2 * ny)
    fa = lambda x: np.fft.rfft2(x, shape); Bf = lambda x: np.fft.rfft2(x[::-1, ::-1], shape)
    ia = lambda x: np.fft.irfft2(x, shape)
    Ah = [fa(((A == k) & Am).astype(np.float64)) for k in range(K)]
    FAm = fa(Am.astype(np.float64))
    best = []
    for th in ths:
        c, s = math.cos(th), math.sin(th)
        i, j = np.meshgrid(np.arange(nx), np.arange(ny), indexing='ij')
        fw = (i + 0.5) * RES; lt = (ny / 2 - j - 0.5) * RES
        ib = np.round((c * fw + s * lt) / RES - 0.5).astype(int); jb = np.round(ny / 2 - (-s * fw + c * lt) / RES - 0.5).astype(int)
        inb = (ib >= 0) & (ib < nx) & (jb >= 0) & (jb < ny)
        Bl = np.zeros_like(B); Brm = np.zeros_like(Bm); Bl[inb] = B[ib[inb], jb[inb]]; Brm[inb] = Bm[ib[inb], jb[inb]]
        FBm = Bf(Brm.astype(np.float64))
        N = np.maximum(np.round(ia(FAm * FBm)), 0); agree = 0; chance = 0
        for k in range(K):
            Bk = Bf(((Bl == k) & Brm).astype(np.float64))
            agree = agree + ia(Ah[k] * Bk); chance = chance + ia(Ah[k] * FBm) * ia(FAm * Bk)
        Nn = np.maximum(N, 1); chance = chance / Nn
        S = (agree - chance) / np.maximum(Nn - chance, 1)
        S = np.where(N >= min_overlap, S, -1)
        kk = np.unravel_index(np.argmax(S), S.shape)
        best.append((float(S[kk]), th, (kk[0] - (nx - 1)) * RES, -(kk[1] - (ny - 1)) * RES, int(N[kk])))
    return max(best), best
