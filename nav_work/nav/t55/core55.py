"""t55/core55.py: T55 flow error model (design 055 §101). Flag-controlled patch of the T53n chain (t53c code read-only).
T53n contradiction tolerance (con53.maps): tau_k^2 = sig_k^2 + (REL |fl_k|)^2 + (KAP parallax)^2, fl_k = DIS flow r -> sensor-rotation
prewarped k (so the sensor rotation itself is already out of |fl|; what is left of the rotation is the sensor rotation ERROR, estimated
per lag by the image rotation fit ref46.rot_correct = om_k, which is subtracted from the normal flow D). T55 (MODE):
  'img'  : the |flow| term uses only the flow left after removing the fitted rotation field: |fl_k - RF_k(om_k)| (2D field of the same
           3-parameter rotation basis), plus an honest rotation estimate error term sig_rot^2 = b^T Cov(om_k) b (posterior covariance of
           the per-lag rotation fit, same weights / CORR inflation / prior as the fit). Chained-flow px (CHAIN=3) keep T53n's chain
           |flow| (per-step rotation errors are not the reference's om_k) = conservative.
  'fit2' : the same 3-parameter rotation field fitted robustly to the 2D prewarped flow itself (direct-flow textured px of the lag);
           |fl_k - R2_k| plus its covariance term. Measured on s217 3944: the om field disagrees with the 2D flow (|fl - RF(om)| > |fl|
           on most lags: the normal-flow fit with free per-point gains absorbs translation), so 'img' cannot shrink the term.
Implementation: build_F is unchanged except that frame_rel stores F['FM55'] (effective |flow| such that REL^2 FM55^2 = REL^2 |fl - RF|^2
+ sig_rot^2); con53.maps is wrapped to read FM55 in place of FM. ref46 fit_pixels / regions (seeds) keep the original FM.
MODE None = nothing patched = T53n bit-identical."""
import numpy as np, cv2
import ref46 as M, core51 as C, con53 as K
H, W = M.H, M.W
MODE = None
_orig = dict(frame_rel=C.frame_rel, maps=K.maps)
STATS = []      # per frame diagnostics when DIAG
DIAG = False


def rot_basis2(nx=None, ny=None):
    """2D flow fields (3, 2, H, W) of small rotations about camera x, y, z (same as ref46.rot_basis before the normal projection)"""
    xb = (M.XX - M.KH[0, 2]) / M.KH[0, 0]; yb = (M.YY - M.KH[1, 2]) / M.KH[1, 1]; f = M.KH[0, 0]
    bx = (f * xb * yb, f * (1 + yb * yb)); by = (-f * (1 + xb * xb), -f * xb * yb); bz = (f * yb, -f * xb)
    return np.stack([np.stack(b) for b in (bx, by, bz)]).astype(np.float32)


def rot_correct_cov(F, iters=4):
    """exact copy of ref46.rot_correct (same om, same Dr) that also returns the per-lag posterior covariance of om (rad^2)"""
    P = M.P
    D, V, S = F['D'], F['V'], F['S']
    B = M.rot_basis(F['nx'], F['ny'])
    nl = len(D); a = np.zeros((H, W), np.float32); om = np.zeros((nl, 3)); cov = np.zeros((nl, 3, 3))
    for j in range(nl): cov[j] = np.eye(3) * np.radians(P['SIGW']) ** 2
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
            Nm = (A * wn[:, None]).T @ A + np.eye(3) / np.radians(P['SIGW']) ** 2
            om[j] = np.linalg.solve(Nm, (A * wn[:, None]).T @ y)
            if it == iters - 1: cov[j] = np.linalg.inv(Nm)
        RF = np.einsum('lk,khw->lhw', om, B).astype(np.float32)
        Dr = D - RF
        w = V.astype(np.float32) * sw
        a = (w * Dr * S).sum(0) / np.maximum((w * S * S).sum(0), 1e-6)
        res = Dr - a[None] * S
        sc = max(1.4826 * float(np.median(np.abs(res[V]))), 0.3); sc0 = sc
        sw = (1.0 / (1.0 + (res / (2.5 * sc)) ** 2)).astype(np.float32)
    F['D'] = Dr; F['om'] = om
    return cov


def sensor_rot_sig(clip, r, k):
    """sensor rotation error budget (rad) of the prewarp r->k: 0.2 deg play + 3 ms x turn rate at each frame (as t54 / design §100)"""
    def rate(i):
        i0, i1 = max(i - 1, 0), min(i + 1, clip.n - 1)
        if i1 == i0: return 0.0
        Rr = clip.R[i0].T @ clip.R[i1]; ang = np.arccos(np.clip((np.trace(Rr) - 1) / 2, -1, 1))
        return ang / max(clip.T[i1] - clip.T[i0], 1e-3)
    s2 = 2 * np.radians(0.2) ** 2 + (0.003 * rate(r)) ** 2 + (0.003 * rate(k)) ** 2
    return float(np.sqrt(s2))


def frame_rel55(clip, r, Rw, cache=None):
    """core51.frame_rel + F['FM55'] (see module doc). D / V / S / FM / om are identical to core51.frame_rel."""
    Ir = clip.img(r)
    l1, l2, nx, ny = M.struct(Ir)
    tex = l1 >= M.P['GMIN']
    bm = M.P['BM']
    if bm > 0: tex[:bm] = False; tex[-bm:] = False; tex[:, :bm] = False; tex[:, -bm:] = False
    CH = C.chain(clip, r, Rw, cache) if C.CX['CHAIN'] else {}
    D = []; V = []; S = []; TAU = []; LAG = []; FM = []; NCH = 0; FL = []; USE = []
    DISN = np.zeros((H, W), np.float32); BOTHN = np.zeros((H, W), np.float32)
    for i, k in enumerate(Rw['ks']):
        k = int(k); fl = Rw['fl'][i].astype(np.float32)
        valid = C._valid(fl, Rw['ph'][i], Rw['inb'][i]); fm = np.hypot(fl[..., 0], fl[..., 1]).astype(np.float32)
        L = k - r; use = np.zeros((H, W), bool)
        if C.CX['CHAIN'] and L in CH and abs(L) >= C.CX['CMIN']:
            cf, cv, cvar, cfm = CH[L]
            use = cv & ~valid
            if C.CX['CHAIN'] == 3:
                dvar = M.P['SIG0'] ** 2 + (M.P['REL'] * fm) ** 2
                dis = valid & cv & (np.hypot(fl[..., 0] - cf[..., 0], fl[..., 1] - cf[..., 1]) > C.CX['DISAG'] * np.sqrt(dvar + cvar))
                use |= dis; DISN += dis; BOTHN += valid & cv
            fl = np.where(use[..., None], cf, fl); valid = valid | use; fm = np.where(use, cfm, fm); NCH += int((use & tex).sum())
        Rk, tk = clip.rel(r, k)
        e = M.KH @ Rk.T @ tk; rx = e[0] - M.XX * e[2]; ry = e[1] - M.YY * e[2]
        D.append(fl[..., 0] * nx + fl[..., 1] * ny); V.append(valid & tex); FM.append(fm)
        S.append(rx * nx + ry * ny); TAU.append(clip.T[k] - clip.T[r]); LAG.append(L); FL.append(fl); USE.append(use)
    F = dict(r=r, ks=list(Rw['ks']), D=np.array(D), V=np.array(V), S=np.array(S), tau=np.array(TAU), lag=np.array(LAG), tex=tex,
             FM=np.array(FM), nx=nx, ny=ny, l1=l1, l2=l2, nchain=NCH, disf=DISN / np.maximum(BOTHN, 1), bothn=BOTHN)
    cov = rot_correct_cov(F)
    B2 = rot_basis2(); Bn = M.rot_basis(nx, ny)      # (3,2,H,W), (3,H,W)
    REL = M.P['REL']; FM55 = np.empty_like(F['FM']); SR = []; FMI = np.empty_like(F['FM']); FMF = np.empty_like(F['FM']); RF2 = []
    rng = np.random.default_rng(0)
    for j in range(len(FL)):
        # 'img': rotation field of the per-lag normal-flow fit om_k (the one subtracted from D)
        RF = np.einsum('k,kchw->chw', F['om'][j].astype(np.float32), B2)
        fmi = np.where(USE[j], F['FM'][j], np.hypot(FL[j][..., 0] - RF[0], FL[j][..., 1] - RF[1]))   # chained px: T53n chain |flow| kept
        s2i = np.einsum('ahw,ab,bhw->hw', Bn, cov[j].astype(np.float32), Bn)
        # 'fit2': robust 2D fit of the same 3-parameter rotation field to the prewarped flow itself (direct-flow textured px)
        o, cv2d = rot_fit2(FL[j], F['V'][j] & ~USE[j], B2, rng)
        R2 = np.einsum('k,kchw->chw', o.astype(np.float32), B2); RF2.append(R2)
        fmf = np.where(USE[j], F['FM'][j], np.hypot(FL[j][..., 0] - R2[0], FL[j][..., 1] - R2[1]))
        s2f = np.einsum('ahw,ab,bhw->hw', Bn, cv2d.astype(np.float32), Bn)
        FMI[j] = np.sqrt(fmi ** 2 + np.maximum(s2i, 0) / REL ** 2); FMF[j] = np.sqrt(fmf ** 2 + np.maximum(s2f, 0) / REL ** 2)
        s2 = s2i if MODE == 'img' else s2f
        SR.append(float(np.sqrt(np.median(s2[F['V'][j]]))) if F['V'][j].any() else 0.0)
    F['FM55'] = (FMI if MODE == 'img' else FMF).astype(np.float32); F['sigrot_med'] = np.array(SR)
    if DIAG:
        F['FM55i'] = FMI; F['FM55f'] = FMF
        F['RFmag'] = np.array([np.hypot(*np.einsum('k,kchw->chw', F['om'][j].astype(np.float32), B2)) for j in range(len(FL))])
        F['R2mag'] = np.array([np.hypot(*R2) for R2 in RF2])
    return F


def rot_fit2(fl, use, B2, rng, nmax=6000):
    """robust (Cauchy, 6 iterations) LS fit of the 2D flow by the 3 rotation fields over px `use`; covariance = robust residual scale^2
    x CORR (neighbouring px share DIS patches) x inv(A^T W A), plus the same 1 deg prior as ref46.rot_correct. Too few px -> zero, prior cov."""
    pr = np.eye(3) / np.radians(M.P['SIGW']) ** 2
    ys, xs = np.nonzero(use)
    if len(xs) < 30: return np.zeros(3), np.linalg.inv(pr)
    ntot = len(xs)
    if len(xs) > nmax:
        sel = rng.choice(len(xs), nmax, replace=False); ys, xs = ys[sel], xs[sel]
    A = np.concatenate([B2[:, 0, ys, xs].T, B2[:, 1, ys, xs].T]).astype(np.float64)
    y = np.concatenate([fl[ys, xs, 0], fl[ys, xs, 1]]).astype(np.float64)
    w = np.ones(len(y)); s = 1.0
    for _ in range(6):
        wn = w / (s ** 2 * M.P['CORR']) * (ntot / len(xs))
        Nm = (A * wn[:, None]).T @ A + pr
        o = np.linalg.solve(Nm, (A * wn[:, None]).T @ y)
        res = y - A @ o; s = max(1.4826 * float(np.median(np.abs(res))), 0.3); w = 1 / (1 + (res / (2.5 * s)) ** 2)
    wn = w / (s ** 2 * M.P['CORR']) * (ntot / len(xs)); Nm = (A * wn[:, None]).T @ A + pr
    return o, np.linalg.inv(Nm)


def maps55(clip, F):
    if 'FM55' not in F: raise RuntimeError('T55 maps without FM55')
    F2 = dict(F); F2['FM'] = F['FM55']
    out = _orig['maps'](clip, F2)
    return out


def apply(mode):
    global MODE
    MODE = mode
    if mode is None:
        C.frame_rel = _orig['frame_rel']; K.maps = _orig['maps']; return
    assert mode in ('img', 'fit2'), mode
    C.frame_rel = frame_rel55; K.maps = maps55
