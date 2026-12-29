"""t53d/con53.py (T53b = t53c copy + obj_test / grow / border-zone trim, design 055 §98): T53 contradiction test (design 055 §97). No background prediction: every point is assumed BACKGROUND and is flagged
only on an OBVIOUS contradiction of parallax. The only prediction is self-rotation compensation (sensor rotation pre-warp + per-lag
small rotation residual, ref46.rot_correct = efference copy). A static point with inverse depth rho (free per point) moves, in the
rotation-compensated image, EXACTLY by  u_k = rho * r_k / (1 + rho * Tz_k)  (r_k = f T_xy - (x - c) T_z, T = R_k^T t_k = camera
translation history of lag k; normal component: rho * S_k / (1 + rho Tz_k)). A point is consistent with background iff
  a. its displacement keeps the epipolar direction (normal components: the model predicts n . r_k; an edge parallel to the epipolar
     direction must not move),
  b. one constant gain rho explains all lags (the camera-translation HISTORY scaled by one factor; no linear growth in time assumed),
  c. 0 <= rho <= RHOMAX (nearest plausible distance 1/RHOMAX; rho < 0 = behind the camera = impossible),
  d. rho agrees with its neighbours: the gain is chosen inside the range spanned by its ring neighbours' own gains (x/ NBF), so an
     isolated gain is not allowed while depth discontinuities (both sides present in the ring) are.
Tolerance per lag tau^2 = sig_k^2 + (REL |flow|)^2 + (KAP * predicted parallax)^2 (pose translation error ~ KAP of the parallax):
roughly parallax-consistent = not moving.
Evidence: residual e_k = d_k - model_k(rho) must exceed ZC tau and DMIN half px with ONE sign on >= NCON lags of one side, reaching
|lag| >= LMINC (motion beyond parallax that grows with lag; bounded back-and-forth = sway = sign flips = no evidence). Both sides
contradicting with the SAME sign = frame r itself displaced (pose glitch), not motion.
Body level (body_test): per lag a common 2D residual velocity v_k of the body's points (e_ik = n_i . v_k); motion = significant v_k on
>= NCON lags of one side, one direction, growing out to |lag| >= LMINC; see-through rule: a body whose interior texture is visible and
static (consistent) is background (shadow / reflection / light patch)."""
import os, sys
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t53/e51')
import numpy as np, cv2
import ref46 as M
H, W = M.H, M.W
CP = dict(RHOMAX=12.5, NG=56, KAP=0.3, ZC=3.0, DMIN=2.0, NCON=3, LMINC=4, NBR=4, NBF=1.5, MINV=4, TRUNC=3.0,
          BZ=5.0, BCORR=16.0, BCOS=0.5, BFRAC=0.15, SEEI=3, SEEN=25, SEEC=0.12, SEEK=0.5, OWNR=5, NCMIN=12, BVEL=0, TZ=3.0, TINF=20, TST=0.6, TWITH=0.2, TCORE=10,
          TRIMB=1, OSL=1.5, ONH=80, OCOS=0.7, ORES=0.8, OMIN=8, GROW_A=0.6, GZ=1)   # t53b
GRID = None


def grid():
    global GRID
    if GRID is None or len(GRID) != CP['NG']:
        GRID = np.concatenate([[0.0], np.geomspace(0.03, CP['RHOMAX'], CP['NG'] - 1)]).astype(np.float32)
    return GRID


def tz_of(clip, F):
    r = F['r']; out = []
    for k in F['ks']:
        Rk, tk = clip.rel(r, int(k)); out.append(float((Rk.T @ tk)[2]))
    return np.array(out, np.float32)


def maps(clip, F):
    """per textured pixel: gain rho (free + neighbour-constrained), residual series, contradiction flag. Returns dict (compact)."""
    G = grid(); V = F['V']; nl = len(V)
    sel = F['tex'] & (V.sum(0) >= CP['MINV'])
    ys, xs = np.nonzero(sel); P = len(xs)
    out = dict(ys=ys, xs=xs, lag=np.array(F['lag']), sel=sel)
    if P == 0:
        out.update(rho=np.zeros(0, np.float32), con=np.zeros(0, bool), cons=np.zeros(0, bool), e=np.zeros((nl, 0), np.float16),
                   tau=np.zeros((nl, 0), np.float16), csgn=np.zeros(0, np.int8), side=np.zeros(0, np.int8)); return out
    D = F['D'][:, ys, xs].astype(np.float32); S = F['S'][:, ys, xs].astype(np.float32); Vp = V[:, ys, xs]
    FMp = F['FM'][:, ys, xs].astype(np.float32); sig = np.asarray(F['sig'], np.float32)
    Tz = tz_of(clip, F)
    base2 = sig[:, None] ** 2 + (M.P['REL'] * FMp) ** 2
    nv = np.maximum(Vp.sum(0), 1)
    C = np.empty((len(G), P), np.float32)
    for gi, g in enumerate(G):
        den = 1.0 + g * Tz[:, None]
        mdl = np.where(den > 0.05, g * S / np.maximum(den, 0.05), 1e4)
        t2 = base2 + (CP['KAP'] * mdl) ** 2
        z2 = np.minimum((D - mdl) ** 2 / t2, CP['TRUNC'] ** 2)
        C[gi] = (z2 * Vp).sum(0) / nv
    gfree = np.argmin(C, 0); rho_f = G[gfree]
    # d. neighbour agreement: allowed gain range = [min, max] of the ring neighbours' free gains (/x NBF), self excluded
    R = CP['NBR']; kr = np.ones((2 * R + 1, 2 * R + 1), np.uint8); kr[R - 1:R + 2, R - 1:R + 2] = 0
    big = np.float32(1e6)
    mx = np.full((H, W), -big, np.float32); mx[ys, xs] = rho_f
    mn = np.full((H, W), big, np.float32); mn[ys, xs] = rho_f
    nmax = cv2.dilate(mx, kr)[ys, xs]; nmin = cv2.erode(mn, kr)[ys, xs]
    has = nmax > -big / 2
    lo = np.where(has, nmin / CP['NBF'], 0.0); hi = np.where(has, nmax * CP['NBF'], CP['RHOMAX'])
    lo = np.where(has & (nmin <= G[1]), 0.0, lo)      # a zero-gain neighbour allows 0
    allow = (G[:, None] >= lo[None] - 1e-6) & (G[:, None] <= hi[None] + 1e-6)
    allow[0] |= ~allow.any(0)
    Cd = np.where(allow, C, np.inf); gd = np.argmin(Cd, 0); gd = np.where(np.isfinite(Cd[gd, np.arange(P)]), gd, gfree)
    rho = G[gd]
    den = 1.0 + rho[None] * Tz[:, None]
    mdl = np.where(den > 0.05, rho[None] * S / np.maximum(den, 0.05), 1e4)
    tau = np.sqrt(base2 + (CP['KAP'] * mdl) ** 2)
    e = np.where(Vp, D - mdl, 0.0)
    z = e / tau
    lag = np.asarray(F['lag'])
    big_ = Vp & (np.abs(z) >= CP['ZC']) & (np.abs(e) >= CP['DMIN'])
    con = np.zeros(P, bool); csgn = np.zeros(P, np.int8); side = np.zeros(P, np.int8)
    sres = {}
    for sd in (-1, 1):
        js = np.nonzero(np.sign(lag) == sd)[0]
        if not len(js): continue
        pos = (big_[js] & (e[js] > 0)); neg = (big_[js] & (e[js] < 0))
        npos = pos.sum(0); nneg = neg.sum(0)
        far = np.abs(lag[js])[:, None] >= CP['LMINC']
        fpos = (pos & far).any(0); fneg = (neg & far).any(0)
        nval = Vp[js].sum(0)
        # one sign dominates the side's valid lags (sway = both signs)
        okp = (npos >= CP['NCON']) & fpos & (nneg <= 0.25 * npos)
        okn = (nneg >= CP['NCON']) & fneg & (npos <= 0.25 * nneg)
        sres[sd] = np.where(okp, 1, np.where(okn, -1, 0)).astype(np.int8)
    sb = sres.get(-1, np.zeros(P, np.int8)); sa = sres.get(1, np.zeros(P, np.int8))
    glitch = (sb != 0) & (sb == sa)          # same sign before and after = frame r displaced, not motion
    con = ((sb != 0) | (sa != 0)) & ~glitch
    side = np.where(sa != 0, 1, -1).astype(np.int8)
    zabs = np.abs(z) * Vp
    cons = ~con & (Vp.sum(0) >= CP['MINV']) & ((zabs >= CP['ZC']).sum(0) <= 1)
    out.update(S=S.astype(np.float16), b2=base2.astype(np.float16), Tz=Tz, rhof=rho_f)   # t53b: for object-level field fits
    out.update(rho=rho, con=con, cons=cons, glitch=glitch, e=e.astype(np.float16), tau=tau.astype(np.float16),
               V=Vp, D=D.astype(np.float16), nx=F['nx'][ys, xs].astype(np.float32), ny=F['ny'][ys, xs].astype(np.float32))
    ii = np.full((H, W), -1, np.int32); ii[ys, xs] = np.arange(P); out['ii'] = ii
    return out


def to_img(CM, key, fill=0):
    im = np.full((H, W), fill, np.float32); im[CM['ys'], CM['xs']] = CM[key]; return im


def body_test(F, CM, body, band=2, log=None, excl=None):
    """object-level contradiction test of a filled body. Returns (moving: bool, info dict)."""
    bd = cv2.dilate(body.astype(np.uint8), np.ones((2 * band + 1,) * 2, np.uint8)) > 0
    ys, xs = CM['ys'], CM['xs']
    if not len(xs): return False, dict(why='no textured px')
    inb = bd[ys, xs]
    # ownership of shared edges: a contradiction component (con px bridged by 2 px) lying mostly OUTSIDE the body (dilated OWNR
    # for flow smear) is an adjacent mover's edge: its pixels inside the body are not this body's evidence (judged on its other edges)
    conim = np.zeros((H, W), np.uint8); conim[ys[CM['con']], xs[CM['con']]] = 1
    bd7 = cv2.dilate(body.astype(np.uint8), np.ones((2 * CP['OWNR'] + 1,) * 2, np.uint8)) > 0
    nlab, lab = cv2.connectedComponents(cv2.dilate(conim, np.ones((5, 5), np.uint8)), connectivity=8)
    shared = np.zeros((H, W), bool)
    if nlab > 1:
        tot = np.bincount(lab[conim > 0], minlength=nlab); out_ = np.bincount(lab[(conim > 0) & ~bd7], minlength=nlab)
        ext = np.nonzero((out_ >= 0.5 * np.maximum(tot, 1)) & (tot > 0))[0]
        ext = ext[ext > 0]
        if len(ext): shared = np.isin(lab, ext)
    if excl is not None: shared = shared | excl     # t53 dev 1: edges shared with another contradicting body of the frame
    idx = np.nonzero(inb & ~shared[ys, xs])[0]
    info = dict(n=int(len(idx)), nshared=int((inb & shared[ys, xs]).sum()))
    if len(idx) < 8: info['why'] = 'too few own px'; return False, info
    con = CM['con'][idx]; cons = CM['cons'][idx]
    info['fcon'] = float(con.mean()); info['fcons'] = float(cons.mean())
    # see-through rule: interior texture (body eroded SEEI) visible and static -> shadow / reflection / light patch = background
    er = cv2.erode(body.astype(np.uint8), np.ones((2 * CP['SEEI'] + 1,) * 2, np.uint8)) > 0
    ii = np.nonzero(er[ys, xs])[0]
    if len(ii) >= CP['SEEN']:
        fci = float(CM['con'][ii].mean()); fki = float(CM['cons'][ii].mean()); info['int'] = (int(len(ii)), round(fci, 2), round(fki, 2))
        if fci <= CP['SEEC'] and fki >= CP['SEEK']: info['why'] = 'see-through (static interior texture)'; return False, info
    info['ncon'] = int(con.sum())
    if info['fcon'] < CP['BFRAC'] or info['ncon'] < CP['NCMIN']:
        info['why'] = f"contradicting px {info['fcon']:.2f} ({info['ncon']}) < {CP['BFRAC']}"; return False, info
    if not CP['BVEL']: info['why'] = 'contradiction'; return True, info
    # common residual velocity per lag over the body's CONTRADICTING points (consistent points carry no evidence; their residual
    # was absorbed by their own free gain): ridge-regularised 2D fit (one edge direction -> the other component stays ~0)
    ic = idx[con]
    e = CM['e'][:, ic].astype(np.float32); tau = CM['tau'][:, ic].astype(np.float32); Vp = CM['V'][:, ic]
    nx = CM['nx'][ic]; ny = CM['ny'][ic]; Gm = np.stack([nx, ny], 1)
    lag = CM['lag']; vs = {}
    for j in range(len(lag)):
        v = Vp[j]
        if v.sum() < 6: continue
        w = 1.0 / tau[j, v] ** 2; lam = 0.05 * w.sum()
        for _ in range(3):
            A = (Gm[v] * w[:, None]).T @ Gm[v] + lam * np.eye(2)
            vv = np.linalg.solve(A, (Gm[v] * w[:, None]).T @ e[j, v])
            r = e[j, v] - Gm[v] @ vv; zr = r / tau[j, v]; s = max(1.4826 * np.median(np.abs(zr)), 1.0)
            w = 1.0 / tau[j, v] ** 2 / (1 + (zr / (2.5 * s)) ** 2)
        chi = float((w * r * r).sum()); dof = max(int(v.sum()) - 2, 1)
        sc2 = max(chi / dof, 1.0) * CP['BCORR']
        z = float(np.sqrt(max(vv @ A @ vv, 0) / sc2))
        agr = float(np.mean(np.sign(e[j, v]) == np.sign(Gm[v] @ vv)))
        vs[int(lag[j])] = (vv, z if agr >= 0.6 else 0.0)
        if log is not None: log(f'   lag {int(lag[j])} n {int(v.sum())} v {np.round(vv, 1).tolist()} z {z:.1f} agr {agr:.2f}')
    res = {}
    for sd in (-1, 1):
        L = sorted([l for l in vs if np.sign(l) == sd], key=abs)
        sig_ = [l for l in L if vs[l][1] >= CP['BZ'] and np.linalg.norm(vs[l][0]) >= CP['DMIN']]
        if len(sig_) < CP['NCON'] or max(abs(l) for l in sig_) < CP['LMINC']: res[sd] = None; continue
        mdir = np.sum([vs[l][0] / np.linalg.norm(vs[l][0]) for l in sig_], 0); mdir /= max(np.linalg.norm(mdir), 1e-9)
        agree = [l for l in sig_ if vs[l][0] @ mdir >= CP['BCOS'] * np.linalg.norm(vs[l][0])]
        # sway: significant lags pointing against the main direction
        anti = [l for l in sig_ if vs[l][0] @ mdir < -0.3 * np.linalg.norm(vs[l][0])]
        if len(agree) < CP['NCON'] or len(anti) > 0.25 * len(agree) or max(abs(l) for l in agree) < CP['LMINC']: res[sd] = None; continue
        res[sd] = (mdir, len(agree), max(np.linalg.norm(vs[l][0]) for l in agree))
    info['sides'] = {sd: (None if v is None else (np.round(v[0], 2).tolist(), v[1], round(float(v[2]), 1))) for sd, v in res.items()}
    b, a = res.get(-1), res.get(1)
    if b is None and a is None: info['why'] = 'no coherent growing residual motion'; return False, info
    if b is not None and a is not None and float(b[0] @ a[0]) > 0.5:
        info['why'] = 'same residual direction before and after (frame r displaced)'; return False, info
    info['why'] = 'contradiction'; return True, info


def fit_U(CM, idx, key='D'):
    """per-lag 2D image translation U_k of the points idx from their normal displacements (ridge, robust)"""
    D = CM[key][:, idx].astype(np.float32); tau = CM['tau'][:, idx].astype(np.float32); Vp = CM['V'][:, idx]
    Gm = np.stack([CM['nx'][idx], CM['ny'][idx]], 1); U = np.full((D.shape[0], 2), np.nan, np.float32)
    for j in range(D.shape[0]):
        v = Vp[j]
        if v.sum() < 6: continue
        w = 1.0 / tau[j, v] ** 2; lam = 0.05 * w.sum()
        for _ in range(3):
            A = (Gm[v] * w[:, None]).T @ Gm[v] + lam * np.eye(2)
            uu = np.linalg.solve(A, (Gm[v] * w[:, None]).T @ D[j, v])
            zr = (D[j, v] - Gm[v] @ uu) / tau[j, v]; s = max(1.4826 * np.median(np.abs(zr)), 1.0)
            w = 1.0 / tau[j, v] ** 2 / (1 + (zr / (2.5 * s)) ** 2)
        U[j] = uu
    return U


def trim(CM, m, lab, log=None):
    """spill trim (ownership at object level): a colour zone of outline m at its border whose OTHER edges (away from the rest of
    the outline) are informative for the object's motion (the object's own image motion U_k would move them visibly) but stay
    parallax-consistent (static) instead of moving with the object belongs to the background -> removed. Unknown zones stay."""
    ys, xs, ii = CM['ys'], CM['xs'], CM['ii']
    md = cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    core = ii[md & (ii >= 0)]; core = core[CM['con'][core]]
    if len(core) < CP['TCORE']: return m, 0
    U = fit_U(CM, core)
    if not np.isfinite(U).any(): return m, 0
    zs, cnt = np.unique(lab[m], return_counts=True)
    if CP['TRIMB']:
        # t53b: the image edge is part of the outline's border (the outline is cut there): zones touching it are border zones too
        border = m & ~(cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0)
    else: border = m & ~(cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
    imb = np.zeros_like(m); imb[:2, :] = imb[-2:, :] = imb[:, :2] = imb[:, -2:] = True
    rem = np.zeros_like(m); A = m.sum(); nrem = 0
    for z, c in zip(zs, cnt):
        zm = m & (lab == z)
        if z == 0 or c > 0.5 * A or not (zm & border).any(): continue   # label 0 = colour-edge pixels (not a zone)
        rest = m & ~zm
        own = (cv2.dilate(zm.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & ~(cv2.dilate(rest.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0)
        if CP['TRIMB'] and (zm & imb).any():
            # t53b: a zone cut by the image edge shows fewer own edges; its interior texture is its own content as well
            own = own | (cv2.erode(zm.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
        ip = ii[own & (ii >= 0)]
        if len(ip) < 5: continue
        D = CM['D'][:, ip].astype(np.float32); tau = CM['tau'][:, ip].astype(np.float32); Vp = CM['V'][:, ip]; e = CM['e'][:, ip].astype(np.float32)
        Uk = np.nan_to_num(U); pred = Uk[:, 0:1] * CM['nx'][ip][None] + Uk[:, 1:2] * CM['ny'][ip][None]
        inf = Vp & np.isfinite(U[:, :1]) & (np.abs(pred) >= np.maximum(CP['TZ'] * tau, CP['DMIN']))
        ninf = int(inf.sum())
        if ninf < CP['TINF']: continue
        withm = inf & (np.abs(D - pred) <= 2 * tau); stat = inf & (np.abs(e) <= 2 * tau) & ~withm
        fs, fw = stat.sum() / ninf, withm.sum() / ninf
        if fs >= CP['TST'] and fw <= CP['TWITH']:
            rem |= zm; nrem += int(c)
            if log: log(f'trim zone {z} area {int(c)} own px {len(ip)} informative {ninf} static {fs:.2f} with-object {fw:.2f}')
    if nrem == 0 or nrem > 0.5 * A: return m, 0
    out = m & ~rem
    n, lb, st, _ = cv2.connectedComponentsWithStats(out.astype(np.uint8), 8)
    if n > 2: out = lb == (1 + int(np.argmax(st[1:, 4])))
    return out, int(m.sum() - out.sum())



# ---------------------------------------------------------------- t53b additions (design 055 §98)
def con_rule(e, tau, Vp, lag):
    """the per-point contradiction rule of maps() on given residuals (same constants): one sign on >= NCON lags of one side beyond
    ZC tau and DMIN, reaching |lag| >= LMINC, the other sign <= 25 %; same sign before and after = frame-r glitch (not motion)"""
    P = e.shape[1]; z = e / np.maximum(tau, 1e-6)
    big_ = Vp & (np.abs(z) >= CP['ZC']) & (np.abs(e) >= CP['DMIN']); sres = {}
    for sd in (-1, 1):
        js = np.nonzero(np.sign(lag) == sd)[0]
        if not len(js): continue
        pos = big_[js] & (e[js] > 0); neg = big_[js] & (e[js] < 0); npos = pos.sum(0); nneg = neg.sum(0)
        far = np.abs(lag[js])[:, None] >= CP['LMINC']
        okp = (npos >= CP['NCON']) & (pos & far).any(0) & (nneg <= 0.25 * npos)
        okn = (nneg >= CP['NCON']) & (neg & far).any(0) & (npos <= 0.25 * nneg)
        sres[sd] = np.where(okp, 1, np.where(okn, -1, 0)).astype(np.int8)
    sb = sres.get(-1, np.zeros(P, np.int8)); sa = sres.get(1, np.zeros(P, np.int8))
    return ((sb != 0) | (sa != 0)) & ~((sb != 0) & (sb == sa))


def _field_cost(CM, idx, rho):
    """truncated z^2 cost per point (mean over valid lags) of static gains rho (per point), with local slack x/ OSL"""
    S = CM['S'][:, idx].astype(np.float32); D = CM['D'][:, idx].astype(np.float32); b2 = CM['b2'][:, idx].astype(np.float32)
    Vp = CM['V'][:, idx]; Tz = CM['Tz'][:, None]; nv = np.maximum(Vp.sum(0), 1)
    best = None; bestr = None
    for sl in (1.0 / CP['OSL'], 1.0, CP['OSL']):
        r = np.clip(rho * sl, 0, CP['RHOMAX'])[None]
        den = 1.0 + r * Tz; mdl = np.where(den > 0.05, r * S / np.maximum(den, 0.05), 1e4)
        z2 = np.minimum((D - mdl) ** 2 / (b2 + (CP['KAP'] * mdl) ** 2), CP['TRUNC'] ** 2)
        c = (z2 * Vp).sum(0) / nv
        if best is None: best = c; bestr = r[0].copy()
        else: bb = c < best; best = np.where(bb, c, best); bestr = np.where(bb, r[0], bestr)
    return best, bestr


def outline_px(CM, body, band=2, excl=None):
    """indices of textured points on the body's OUTLINE whose edge runs along the outline (edge normal within acos(OCOS) of the
    outline normal): the outline's own edges. Crossing edges (T-junction lines of the background) are not the outline."""
    b8 = body.astype(np.uint8)
    ring = (cv2.dilate(b8, np.ones((2 * band + 1,) * 2, np.uint8)) > 0) & ~(cv2.erode(b8, np.ones((2 * band + 1,) * 2, np.uint8)) > 0)
    ys, xs = CM['ys'], CM['xs']; sel = ring[ys, xs]
    if excl is not None: sel &= ~excl[ys, xs]
    idx = np.nonzero(sel)[0]
    if not len(idx): return idx
    sm = cv2.GaussianBlur(b8.astype(np.float32), (0, 0), 3.0)
    gx = cv2.Sobel(sm, cv2.CV_32F, 1, 0, ksize=3)[ys[idx], xs[idx]]; gy = cv2.Sobel(sm, cv2.CV_32F, 0, 1, ksize=3)[ys[idx], xs[idx]]
    gn = np.hypot(gx, gy) + 1e-9
    c = np.abs(gx * CM['nx'][idx] + gy * CM['ny'][idx]) / gn
    return idx[c >= CP['OCOS']]


def obj_test(CM, body, band=2, excl=None, log=None):
    """t53b OBJECT-LEVEL contradiction: the body's outline edges taken TOGETHER must be explained by ONE smooth static gain field
    (inverse depth affine in image coordinates, exact for a plane, x/ OSL local slack for curved / folded surfaces). A single edge
    can always be fitted alone (its normal flow is one number per lag); edges of several orientations pin the motion down.
    Moving iff >= BFRAC (and >= NCMIN) of the outline edges contradict under the best field. Needs >= 2 edge orientations
    (doubled-angle resultant < ORES, each side >= OMIN px), else 'cannot tell'. See-through rule as body_test."""
    idx = outline_px(CM, body, band, excl)
    info = dict(n=int(len(idx)))
    if len(idx) < 2 * CP['OMIN']: info['why'] = 'too few outline px'; return False, info
    ang = np.arctan2(CM['ny'][idx], CM['nx'][idx]) * 2; R = float(np.hypot(np.cos(ang).mean(), np.sin(ang).mean())); info['R'] = round(R, 2)
    if R >= CP['ORES']: info['why'] = 'one edge orientation (cannot tell)'; return False, info
    ys, xs = CM['ys'][idx].astype(np.float32), CM['xs'][idx].astype(np.float32); x0, y0 = xs.mean(), ys.mean()
    A = np.stack([np.ones_like(xs), xs - x0, ys - y0], 1)
    rf = CM['rhof'][idx].astype(np.float32); rng = np.random.default_rng(len(idx))
    hyps = [np.array([q, 0, 0], np.float32) for q in np.quantile(rf, [0.1, 0.3, 0.5, 0.7, 0.9])]
    for _ in range(CP['ONH']):
        j = rng.choice(len(idx), 3, replace=False)
        try: hyps.append(np.linalg.solve(A[j] + 1e-6 * np.eye(3), rf[j]).astype(np.float32))
        except np.linalg.LinAlgError: pass
    best = None
    for h in hyps:
        c, r = _field_cost(CM, idx, np.clip(A @ h, 0, CP['RHOMAX']))
        tot = float(c.sum())
        if best is None or tot < best[0]: best = (tot, h, c, r)
    # refine: weighted least squares on the chosen per-point gains of the inliers, re-scored
    tot, h, c, r = best; inl = c < 4.0
    if inl.sum() >= 6:
        h2 = np.linalg.lstsq(A[inl], r[inl], rcond=None)[0].astype(np.float32); c2, r2 = _field_cost(CM, idx, np.clip(A @ h2, 0, CP['RHOMAX']))
        if c2.sum() < tot: tot, h, c, r = float(c2.sum()), h2, c2, r2
    S = CM['S'][:, idx].astype(np.float32); D = CM['D'][:, idx].astype(np.float32); b2 = CM['b2'][:, idx].astype(np.float32)
    Vp = CM['V'][:, idx]; Tz = CM['Tz'][:, None]; den = 1.0 + r[None] * Tz
    mdl = np.where(den > 0.05, r[None] * S / np.maximum(den, 0.05), 1e4)
    tau = np.sqrt(b2 + (CP['KAP'] * mdl) ** 2); e = np.where(Vp, D - mdl, 0.0)
    con = con_rule(e, tau, Vp, np.asarray(CM['lag']))
    info.update(fcon=float(con.mean()), ncon=int(con.sum()), field=np.round(h, 3).tolist())
    er = cv2.erode(body.astype(np.uint8), np.ones((2 * CP['SEEI'] + 1,) * 2, np.uint8)) > 0
    ii = np.nonzero(er[CM['ys'], CM['xs']])[0]
    if len(ii) >= CP['SEEN'] and float(CM['con'][ii].mean()) <= CP['SEEC'] and float(CM['cons'][ii].mean()) >= CP['SEEK']:
        info['why'] = 'see-through (static interior texture)'; return False, info
    if info['fcon'] < CP['BFRAC'] or info['ncon'] < CP['NCMIN']:
        info['why'] = f"field contradicting {info['fcon']:.2f} ({info['ncon']})"; return False, info
    info['why'] = 'object-level contradiction'; return True, info


def moving(CM, body, excl=None):
    """t53b: a body moves if its points contradict (body_test) OR its outline as a whole contradicts one smooth static field"""
    mv, inf_ = body_test(None, CM, body, excl=excl)
    if mv: return True, inf_
    if CP.get('GZ', 1):
        mv2, inf2 = obj_test(CM, body, excl=excl)
        if mv2: return True, inf2
    return False, inf_


def grow(CM, m, lab, log=None):
    """t53b: carry ALL faces. A colour zone adjacent to the moving outline m joins it when its OWN edges (away from m; the shared
    edge is an occlusion boundary that moves with either side) contradict parallax at object level (obj_test on the zone with the
    shared band excluded). A zone whose own edges fit a smooth static field (floor / wall: planar = exact) or show one orientation
    only stays out (cannot tell = not added)."""
    H_, W_ = m.shape; md = cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    sh = cv2.dilate(m.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    zs = np.unique(lab[md & ~m]); add = np.zeros_like(m); n = 0
    for z in zs:
        if z == 0: continue
        zm = (lab == z) & ~m; a = int(zm.sum())
        if a < 30 or a > CP['GROW_A'] * H_ * W_: continue
        mv, inf_ = obj_test(CM, zm, excl=sh)
        if not mv: continue
        mv1, inf1 = body_test(None, CM, zm, excl=sh)   # its own points must not be clearly static either (see-through, consistent)
        if not mv1 and inf1.get('fcons', 0) >= 0.9: continue
        add |= zm; n += a
        if log: log(f"grow zone {z} area {a}: {inf_.get('why')} fcon {inf_.get('fcon', 0):.2f} n {inf_.get('n')}")
    if not n: return m, 0
    out = m | add
    k = cv2.morphologyEx(out.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0
    return k, n
