"""t46/ref46.py: OFFLINE reference mover detector (design 055 T46). No neural network, no depth estimation, half resolution.

Human-like motion perception: the static background moves as one smoothly varying field; a mover is a coherent region whose motion
relative to its SURROUNDING background keeps growing in one direction over many lags (frames before AND after the reference frame).
Per reference frame r:
  frames k = r + L (L in LAGS, before and after), each pre-warped into r by the SENSOR rotation (pose45 Re, emulated sensor);
  DIS flow r -> warped k (half res, classical); validity = in image + photometric colour match;
  background field per lag = robust global affine + robust local median (cells, large neighbourhood) -> relative motion d_k;
  per textured pixel: normal component dn_k = n . d_k; per window (centred / before / after) fit dn = a s_k + b tau_k
  (s_k = camera-rhythm regressor = n . translation-induced image direction for a unit offset, from the sensor translation; no depth is
  estimated or used; a is a free nuisance); mover pixel = |b| W >= D0 and |b| / se(b) >= Z0, residual consistent;
  regions = connected mover pixels (dilated), colour zones mostly bounded by mover pixels filled in; 2D velocity from the normals.
"""
import os, sys, json
os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np, cv2
cv2.setNumThreads(1)
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
RUNS = f'{N}/t53/runs'   # t53: fixed frames (near plane 1 cm), originals in t34/runs
KF = np.array([[434.55844123, 0, 179.5], [0, 434.55844123, 319.5], [0, 0, 1]])
S2 = 2  # half res
KH = KF.copy(); KH[:2] /= S2; KH[0, 2] = (179.5 + 0.5) / S2 - 0.5; KH[1, 2] = (319.5 + 0.5) / S2 - 0.5
W, H = 180, 320
P = dict(
    BM=5,            # t47: image border margin (half px) for textured pixels and match positions (DIS patch 8)
    LAGS=[1, 2, 3, 4, 6, 8, 11, 16, 22, 30],   # frames (~60 ms each), both signs
    PHOTO=28.0,      # max colour difference (0-255, max channel) for a valid match
    GMIN=12.0,       # textured pixel: structure-tensor sqrt(lambda1) (colour Sobel / 8 units)
    CELL=8,          # background cell size (half px)
    NB=9,            # local background median neighbourhood (cells)
    SIG0=0.35,       # flow noise floor (half px)
    SIGK=0.10,       # extra noise per sqrt(lag frames) (half px)
    Z0=5.0, D0=2.0,  # mover pixel: z of the growth rate and growth over the window (half px)
    WINS=[(-8, 8), (-16, 16), (-30, 30), (-30, 0), (0, 30), (-16, 0), (0, 16)],
    RMIN=10,         # min mover pixels in a region
    DIL=5,           # dilation radius for grouping (half px)
    LOCAL=1,
    RING=1,          # region must differ from its surrounding ring (same fit on the ring's textured pixels)
    RFRAC=0.5,       # relative growth |v_region - v_ring| span must be >= max(D0, RFRAC x region growth)

    SIGW=1.0,        # prior sigma (deg) of the per-lag rotation correction to the sensor rotation

    ZR=6.0,          # region growth-rate z (after the neighbour-correlation inflation CORR)
    CORR=16.0,       # neighbouring pixels share flow patches: variance inflation
    DIRR=0.10,       # region needs edges in two directions: min/max eigenvalue of sum n n^T
    AGREE=0.6,       # share of region mover pixels whose own rate agrees in sign with n . v

    REL=0.25,        # flow error grows with the displacement being measured: sigma^2 += (REL |flow|)^2

    BG='rot',        # 'rot': per-lag small rotation field fitted jointly with each point's own rhythm gain (robust);
                     # 'field': affine + local median background field

    EGO='sensor',       # 'img': refine own rotation + translation direction from the image (essential matrix on rotation-prewarped
                     # correspondences, sensor translation magnitude); 'sensor': sensor pose only
    CORN=6.0,        # corner-ish pixels for the ego fit: sqrt(lambda2) >= CORN
         # 1 = subtract the local median background field, 0 = global affine only
)


class Clip:
    def __init__(self, tag, pose='e'):
        self.tag = tag
        Z = np.load(f'{N}/diag45/out/{tag}.pose45.npz')
        self.T = Z['sim_t']; self.n = len(self.T)
        self.R = Z['Re'] if pose == 'e' else Z['Rt']; self.C = Z['Ce'] if pose == 'e' else Z['Ct']
        if pose == 'e':
            # pose45 Re carries a world-yaw drift (0.1 deg/s since the run start); the robot's own translation estimate lives in the
            # same drifting frame, so the kinematic camera position is rotated by the same yaw (otherwise the camera-frame translation
            # direction is off by up to ~45 deg late in a run)
            a = np.radians(0.1) * (self.T - self.T[0]); c, s_ = np.cos(a), np.sin(a)
            Cx = c * self.C[:, 0] - s_ * self.C[:, 1]; Cy = s_ * self.C[:, 0] + c * self.C[:, 1]
            self.C = np.stack([Cx, Cy, self.C[:, 2]], 1)
        Z = dict(Z); Z['npx'] = np.load(f'{N}/t53/seg/{tag}.seg44.npz')['npx']   # t53: truth px from the 1 cm near-plane masks
        self.Z = Z; self.cache = {}

    def img(self, i):
        if i not in self.cache:
            im = cv2.imread(f'{RUNS}/{self.tag}_frames/{i:06d}.jpg')
            self.cache[i] = cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)
            if len(self.cache) > 200: self.cache.pop(next(iter(self.cache)))
        return self.cache[i]

    def rel(self, r, k):
        """X_k = R X_r + t (camera frames, cv axes)"""
        Rr, Rk = self.R[r], self.R[k]
        return Rk.T @ Rr, Rk.T @ (self.C[r] - self.C[k])


def gray(im):
    # luminance + colour opponent mix so that iso-luminant colour edges still drive the flow
    f = im.astype(np.float32)
    g = 0.30 * f[..., 2] + 0.45 * f[..., 1] + 0.25 * f[..., 0]
    return np.clip(g, 0, 255).astype(np.uint8)


def struct(im):
    f = im.astype(np.float32)
    gx = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3) / 8; gy = cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3) / 8
    jxx = (gx * gx).sum(-1); jxy = (gx * gy).sum(-1); jyy = (gy * gy).sum(-1)
    jxx = cv2.GaussianBlur(jxx, (5, 5), 1.0); jxy = cv2.GaussianBlur(jxy, (5, 5), 1.0); jyy = cv2.GaussianBlur(jyy, (5, 5), 1.0)
    tr = jxx + jyy; dt = np.sqrt(np.maximum((jxx - jyy) ** 2 / 4 + jxy ** 2, 0))
    l1 = tr / 2 + dt; l2 = np.maximum(tr / 2 - dt, 0)
    ang = 0.5 * np.arctan2(2 * jxy, jxx - jyy)
    return np.sqrt(l1), np.sqrt(l2), np.cos(ang), np.sin(ang)


_DIS = None


def dis():
    global _DIS
    if _DIS is None:
        _DIS = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        _DIS.setFinestScale(0); _DIS.setPatchSize(8); _DIS.setPatchStride(3)
        _DIS.setGradientDescentIterations(25); _DIS.setVariationalRefinementIterations(5)
    return _DIS


XX, YY = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))


def pair(clip, r, k, Ir, Gr, corner=None):
    """flow r -> rotation-prewarped k; returns flow (H,W,2), valid mask, rhythm field (translation direction, H,W,2)"""
    Rk, tk = clip.rel(r, k)
    Hm = KH @ Rk @ np.linalg.inv(KH)                 # maps r pixel -> k pixel at infinite depth
    Ik = clip.img(k)
    Ikw = cv2.warpPerspective(Ik, Hm, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    inb = cv2.warpPerspective(np.ones((H, W), np.uint8), Hm, (W, H), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP) > 0
    fl = dis().calc(Gr, gray(Ikw), None)
    mx = XX + fl[..., 0]; my = YY + fl[..., 1]
    Iw2 = cv2.remap(Ikw, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    inb2 = cv2.remap(inb.astype(np.uint8), mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
    ph = np.abs(Iw2.astype(np.int16) - Ir.astype(np.int16)).max(-1)
    ph = cv2.erode(ph.astype(np.uint8), np.ones((3, 3), np.uint8)) if False else ph
    bm = P['BM']
    valid = inb2 & (ph < P['PHOTO']) & (mx > bm) & (mx < W - 1 - bm) & (my > bm) & (my < H - 1 - bm)
    if P['EGO'] == 'img' and corner is not None and np.linalg.norm(tk) > 0.002:
        use = corner & valid
        ys, xs = np.nonzero(use)
        if len(xs) > 40:
            if len(xs) > 3000:
                sel = np.random.default_rng(k).choice(len(xs), 3000, replace=False); xs, ys = xs[sel], ys[sel]
            p1 = np.stack([xs, ys], 1).astype(np.float64)
            q = np.stack([mx[ys, xs], my[ys, xs], np.ones(len(xs))], 1) @ Hm.T; p2 = q[:, :2] / q[:, 2:3]
            try:
                E, inl = cv2.findEssentialMat(p1, p2, KH, cv2.RANSAC, 0.999, 0.6)
                if E is not None and E.shape == (3, 3) and inl.sum() > 30:
                    _, Ri, ti, _ = cv2.recoverPose(E, p1, p2, KH, mask=inl.copy())
                    ang = np.degrees(np.arccos(np.clip((np.trace(Ri.T @ Rk) - 1) / 2, -1, 1)))
                    if ang < 5.0:
                        ti = ti.ravel() * np.linalg.norm(tk)
                        if ti @ tk < 0 and False: ti = -ti
                        # re-express the flow in the image-rotation prewarped coordinates
                        Hi = KH @ Ri @ np.linalg.inv(KH)
                        xk = np.stack([mx, my, np.ones_like(mx)], -1) @ Hm.T
                        yy = xk @ np.linalg.inv(Hi).T; yy = yy[..., :2] / yy[..., 2:3]
                        fl = (yy - np.dstack([XX, YY])).astype(np.float32)
                        Rk, tk = Ri, ti
            except cv2.error:
                pass
    e = KH @ Rk.T @ tk                               # epipole direction in r (prewarped) coordinates
    rx = e[0] - XX * e[2]; ry = e[1] - YY * e[2]    # image direction of a unit inverse-depth offset (px per 1/m)
    return fl, valid, np.dstack([rx, ry])


def background(fl, use):
    """robust global affine + local median of cell residuals -> background field (H,W,2)"""
    ys, xs = np.nonzero(use)
    if len(xs) < 50:
        return np.zeros_like(fl)
    sel = np.random.default_rng(0).choice(len(xs), size=min(len(xs), 4000), replace=False); xs, ys = xs[sel], ys[sel]
    A = np.stack([np.ones(len(xs)), xs, ys], 1).astype(np.float64); d = fl[ys, xs].astype(np.float64)
    w = np.ones(len(xs))
    for _ in range(6):
        cx = np.linalg.lstsq(A * w[:, None], d[:, 0] * w, rcond=None)[0]; cy = np.linalg.lstsq(A * w[:, None], d[:, 1] * w, rcond=None)[0]
        res = np.hypot(d[:, 0] - A @ cx, d[:, 1] - A @ cy); s = max(1.4826 * np.median(res), 0.5)
        w = 1 / (1 + (res / (2 * s)) ** 2)
    aff = np.dstack([cx[0] + cx[1] * XX + cx[2] * YY, cy[0] + cy[1] * XX + cy[2] * YY]).astype(np.float32)
    res = fl - aff
    if not P['LOCAL']:
        return aff
    c = P['CELL']; gh, gw = H // c, W // c
    cm = np.full((gh, gw, 2), np.nan, np.float32)
    for gy in range(gh):
        for gx in range(gw):
            u = use[gy * c:(gy + 1) * c, gx * c:(gx + 1) * c]
            if u.sum() >= 4:
                cm[gy, gx] = np.median(res[gy * c:(gy + 1) * c, gx * c:(gx + 1) * c][u], 0)
    nb = P['NB'] // 2; loc = np.zeros_like(cm)
    for gy in range(gh):
        for gx in range(gw):
            blk = cm[max(0, gy - nb):gy + nb + 1, max(0, gx - nb):gx + nb + 1].reshape(-1, 2)
            blk = blk[np.isfinite(blk[:, 0])]
            loc[gy, gx] = np.median(blk, 0) if len(blk) >= 6 else 0
    loc = cv2.resize(loc, (W, H), interpolation=cv2.INTER_LINEAR)
    return aff + loc


def frame_rel(clip, r, lags=None):
    """relative normal motion series for reference frame r"""
    lags = lags or P['LAGS']
    Ir = clip.img(r); Gr = gray(Ir)
    l1, l2, nx, ny = struct(Ir)
    tex = l1 >= P['GMIN']
    bm = P['BM']; tex[:bm] = False; tex[-bm:] = False; tex[:, :bm] = False; tex[:, -bm:] = False   # t47: image-border cut edges are no object edges
    ks = [r + s * L for L in lags for s in (-1, 1) if 0 <= r + s * L < clip.n]
    ks.sort()
    D = []; V = []; S = []; TAU = []; LAG = []; FM = []
    for k in ks:
        fl, valid, rh = pair(clip, r, k, Ir, Gr, l2 >= P['CORN'])
        d = fl - background(fl, valid & tex) if P['BG'] == 'field' else fl
        D.append(d[..., 0] * nx + d[..., 1] * ny); V.append(valid & tex); FM.append(np.hypot(fl[..., 0], fl[..., 1]).astype(np.float32))
        S.append(rh[..., 0] * nx + rh[..., 1] * ny); TAU.append(clip.T[k] - clip.T[r]); LAG.append(k - r)
    F = dict(r=r, ks=ks, D=np.array(D), V=np.array(V), S=np.array(S), tau=np.array(TAU), lag=np.array(LAG), tex=tex, FM=np.array(FM),
             nx=nx, ny=ny, l1=l1, l2=l2)
    if P['BG'] == 'rot':
        rot_correct(F)
    return F


def rot_basis(nx, ny):
    xb = (XX - KH[0, 2]) / KH[0, 0]; yb = (YY - KH[1, 2]) / KH[1, 1]; f = KH[0, 0]
    # small rotation about camera x, y, z (flow fields), plus image translation-free; normal components
    bx = (f * xb * yb, f * (1 + yb * yb)); by = (-f * (1 + xb * xb), -f * xb * yb); bz = (f * yb, -f * xb)
    return np.stack([b[0] * nx + b[1] * ny for b in (bx, by, bz)])


def rot_correct(F, iters=4):
    """alternate: per-lag rotation residual (3 params, robust over all textured pixels) <-> per-point rhythm gain a (b = 0)"""
    D, V, S = F['D'], F['V'], F['S']
    B = rot_basis(F['nx'], F['ny'])                     # (3, H, W)
    nl = len(D); a = np.zeros((H, W), np.float32); om = np.zeros((nl, 3))
    sw = np.ones((nl, H, W), np.float32)
    rng = np.random.default_rng(0); sc0 = 0.5
    for it in range(iters):
        R0 = D - a[None] * S
        for j in range(nl):
            ys, xs = np.nonzero(V[j])
            if len(xs) < 30: continue
            if len(xs) > 6000:
                sel = rng.choice(len(xs), 6000, replace=False); ys, xs = ys[sel], xs[sel]
            A = B[:, ys, xs].T.astype(np.float64); y = R0[j, ys, xs].astype(np.float64); w = sw[j, ys, xs].astype(np.float64)
            wn = w / (sc0 ** 2 * P['CORR']) * (len(V[j].nonzero()[0]) / len(xs))
            om[j] = np.linalg.solve((A * wn[:, None]).T @ A + np.eye(3) / np.radians(P['SIGW']) ** 2, (A * wn[:, None]).T @ y)
        RF = np.einsum('lk,khw->lhw', om, B).astype(np.float32)
        Dr = D - RF
        w = V.astype(np.float32) * sw
        a = (w * Dr * S).sum(0) / np.maximum((w * S * S).sum(0), 1e-6)
        res = Dr - a[None] * S
        sc = max(1.4826 * float(np.median(np.abs(res[V]))), 0.3); sc0 = sc
        sw = (1.0 / (1.0 + (res / (2.5 * sc)) ** 2)).astype(np.float32)
    F['D'] = Dr; F['om'] = om


def fit_pixels(F):
    """per pixel and window: fit dn = a s + b tau (weighted); returns best z map, growth map, b map (normal px/s)"""
    D, V, S, tau, lag = F['D'], F['V'], F['S'], F['tau'], F['lag']
    sig = P['SIG0'] + P['SIGK'] * np.sqrt(np.abs(lag))
    # global per-lag noise from the background's own variation (robust), keeps the test relative to the camera rhythm
    for j in range(len(lag)):
        v = V[j]
        if v.sum() > 100:
            sig[j] = max(sig[j], 1.4826 * np.median(np.abs(D[j][v])))
    F['sig'] = sig
    best = dict(z=np.zeros((H, W), np.float32), g=np.zeros((H, W), np.float32), b=np.zeros((H, W), np.float32),
                n=np.zeros((H, W), np.int16))
    for (lo, hi) in P['WINS']:
        js = [j for j in range(len(lag)) if lo <= lag[j] <= hi]
        if len(js) < 4: continue
        w = V[js].astype(np.float32) / ((sig[js] ** 2)[:, None, None] + (P['REL'] * F['FM'][js]) ** 2)
        t = tau[js][:, None, None].astype(np.float32); s = S[js]; d = D[js]
        # rhythm regressor scaled to px per 0.1 m^-1... (free coefficient)
        Sss = (w * s * s).sum(0); Sst = (w * s * t).sum(0); Stt = (w * t * t).sum(0)
        Sds = (w * d * s).sum(0); Sdt = (w * d * t).sum(0)
        det = Sss * Stt - Sst ** 2
        reg = 1e-3 * Sss + 1e-9
        Sss2 = Sss + reg; det = Sss2 * Stt - Sst ** 2
        b = (Sss2 * Sdt - Sst * Sds) / np.maximum(det, 1e-12)
        a = (Stt * Sds - Sst * Sdt) / np.maximum(det, 1e-12)
        varb = Sss2 / np.maximum(det, 1e-12)
        res = d - a * s - b * t
        chi = (w * res * res).sum(0); nv = V[js].sum(0)
        dof = np.maximum(nv - 2, 1)
        scale = np.sqrt(np.maximum(chi / dof, 1.0))      # inflate se by misfit (inconsistent series are not evidence)
        se = np.sqrt(varb) * scale
        z = np.abs(b) / np.maximum(se, 1e-6)
        span = (np.abs(t) * V[js]).max(0) if False else np.max(np.abs(t[:, 0, 0])) * np.ones_like(b)
        g = np.abs(b) * span
        ok = (nv >= max(4, len(js) // 2)) & (Sss * Stt > 0)
        z = np.where(ok, z, 0)
        z = np.where(g >= P['D0'], z, 0)
        upd = z > best['z']
        best['z'][upd] = z[upd]; best['g'][upd] = g[upd]; best['b'][upd] = b[upd]; best['n'][upd] = nv[upd]
    return best


def region_fit(F, sel, js, mvsel=None):
    """joint region fit d_ij = a_i s_ij + n_i . v tau_j over pixels sel and lags js; returns v, z, growth"""
    ys, xs = np.nonzero(sel)
    d = F['D'][js][:, ys, xs]; s_ = F['S'][js][:, ys, xs]; V = F['V'][js][:, ys, xs]
    w = V / ((F['sig'][js] ** 2)[:, None] + (P['REL'] * F['FM'][js][:, ys, xs]) ** 2)
    t = F['tau'][js][:, None] * np.ones_like(d)
    ss = (w * s_ * s_).sum(0) + 1e-6
    dt = d - s_ * ((w * d * s_).sum(0) / ss); tt = t - s_ * ((w * t * s_).sum(0) / ss)
    nx, ny = F['nx'][ys, xs], F['ny'][ys, xs]
    cx, cy = xs.mean(), ys.mean(); rad = max(np.sqrt(((xs - cx) ** 2 + (ys - cy) ** 2).mean()), 1.0)
    G = np.stack([nx, ny, (nx * (xs - cx) + ny * (ys - cy)) / rad], 1)      # translation x, y and zoom (px at the region radius)
    q = (w * tt * tt).sum(0)
    A = (G * q[:, None]).T @ G
    rh = G.T @ (w * tt * dt).sum(0)
    if np.linalg.cond(A) > 1e8: return None
    v = np.linalg.solve(A, rh)
    res = dt - tt * (G @ v)[None]
    chi = (w * res * res).sum(); dof = max(V.sum() - 3 - len(xs), 1); chi0 = (w * dt * dt).sum() + 1e-9
    sc2 = max(chi / dof, 1.0) * P['CORR']
    z = float(np.sqrt(max(v @ A @ v, 0) / sc2))
    span = float(np.max(np.abs(F['tau'][js])))
    M = np.array([[(nx * nx).sum(), (nx * ny).sum()], [(nx * ny).sum(), (ny * ny).sum()]]); ev = np.linalg.eigvalsh(M)
    # per-pixel agreement
    bi = (w * tt * dt).sum(0) / np.maximum(q, 1e-9); mm = mvsel[ys, xs] if mvsel is not None else np.ones(len(xs), bool)
    agree = float(np.mean((np.sign(bi) == np.sign(G @ v))[mm]))
    return dict(v=[float(v[0]), float(v[1])], zoom=float(v[2]), z=z, r2=float(1 - chi / chi0), g=float(max(np.hypot(v[0], v[1]), abs(v[2])) * span), dirr=float(ev[0] / max(ev[1], 1e-9)), agree=agree,
                win=None)


def regions(F, best, Ir):
    mv = (best['z'] >= P['Z0']) & F['tex']
    r = P['DIL']
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    dl = cv2.dilate(mv.astype(np.uint8), k)
    nl, lab, st, _ = cv2.connectedComponentsWithStats(dl, 8)
    out = []; cand = []
    lag = F['lag']
    kr1 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)); kr2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    for i in range(1, nl):
        m = lab == i
        sel = mv & m
        cnt = int(sel.sum())
        if cnt < P['RMIN']: continue
        bestf = None
        for (lo, hi) in P['WINS']:
            js = [j for j in range(len(lag)) if lo <= lag[j] <= hi]
            if len(js) < 4: continue
            f = region_fit(F, m & F['tex'], js, mv)
            if f is None: continue
            f['win'] = [lo, hi]
            ok = f['z'] >= P['ZR'] and f['g'] >= P['D0'] and f['dirr'] >= P['DIRR'] and f['agree'] >= P['AGREE']
            if ok and P['RING']:
                ring = (cv2.dilate(m.astype(np.uint8), kr2) > 0) & ~(cv2.dilate(m.astype(np.uint8), kr1) > 0) & F['tex']
                fr_ = region_fit(F, ring, js) if ring.sum() >= 15 else None
                if fr_ is not None:
                    span = float(np.max(np.abs(F['tau'][js])))
                    dv = np.array(f['v'] + [f['zoom']]) - np.array(fr_['v'] + [fr_['zoom']])
                    grel = float(max(np.hypot(dv[0], dv[1]), abs(dv[2])) * span)
                    f['grel'] = grel; f['ring_v'] = fr_['v']
                    ok = grel >= max(P['D0'], P['RFRAC'] * f['g'])
            f['ok'] = ok
            if bestf is None or (ok, f['z']) > (bestf['ok'], bestf['z']): bestf = f
        if bestf is None: continue
        g = dict(mask=m, npx=cnt, v=bestf['v'], zmed=float(np.median(best['z'][sel])), fit=bestf,
                 bbox=[int(st[i, 0]), int(st[i, 1]), int(st[i, 2]), int(st[i, 3])])
        (out if bestf['ok'] else cand).append(g)
    return out, mv, cand


def detect(clip, r):
    F = frame_rel(clip, r)
    best = fit_pixels(F)
    regs, mv, cand = regions(F, best, clip.img(r))
    F['cand'] = cand
    return F, best, regs, mv
