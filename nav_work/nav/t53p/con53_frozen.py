"""t53p/con53.py = t53c/con53.py + T53p own-evidence rule (own_test, zone_prune; design 055 §99). t53c/con53.py: T53 contradiction test (design 055 §97). No background prediction: every point is assumed BACKGROUND and is flagged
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
          OWNV=6, OWNF=0.5, OWNT=20, EB=7, ONB=7, OZB=5, OINF=1)   # T53p: tested px >= OWNV valid lags; zone tested iff >= OWNT and >= OWNF of its own px; image-border band EB; neighbour ring ONB; zone edge band OZB; OINF (dev 1): fractions over INFORMATIVE px only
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
    border = m & ~(cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
    rem = np.zeros_like(m); A = m.sum(); nrem = 0
    for z, c in zip(zs, cnt):
        zm = m & (lab == z)
        if z == 0 or c > 0.5 * A or not (zm & border).any(): continue   # label 0 = colour-edge pixels (not a zone)
        rest = m & ~zm
        own = (cv2.dilate(zm.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & ~(cv2.dilate(rest.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0)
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


# ======================================================================= T53p: unknown is not evidence (design 055 §99)
# A zone (or a seed) may join or form a mover only on its OWN contradiction evidence over enough VALID lags.
#  - own pixels exclude the image-border band (edges cut by the image border are not the zone's edges; border-cut outline = no edge),
#  - a pixel is TESTED only with >= OWNV valid lags (inside the image at both ends of the lag, photometrically valid = core51 V);
#    a zone whose own pixels are mostly untested (just entered the view, at the border, occluded) is UNKNOWN,
#  - UNKNOWN never joins an object and never counts as motion; moving needs the body_test thresholds (BFRAC, NCMIN) on own tested px,
#  - an edge shared with a neighbour zone that itself moves on its OTHER edges belongs to that neighbour (occlusion edge of the
#    occluder), so it is not this body's evidence; zones joined to an object are judged without the band shared with the object.
_BB = None


def border_band():
    global _BB
    if _BB is None:
        b = np.zeros((H, W), bool); e = CP['EB']; b[:e] = True; b[-e:] = True; b[:, :e] = True; b[:, -e:] = True; _BB = b
    return _BB


def _dil(m, r):
    return cv2.dilate(m.astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8)) > 0


def evidence(CM, own, U=None):
    """own: bool image of the pixels that may serve as evidence. Returns (state, info), state in 'moving' | 'static' | 'unknown'.
    dev 1 (OINF): with the object's own image motion U_k (fit_U of its contradicting px) an own px can only TEST the motion where U_k
    would move it visibly (|n . U_k| >= max(TZ tau, DMIN) on >= NCON valid lags; an edge parallel to the motion cannot show it =
    cannot tell); the contradicting fraction is taken over informative-or-contradicting tested px, and too few of them = unknown."""
    ii = CM['ii']; ip = ii[own & (ii >= 0)]
    nall = int(len(ip))
    if nall == 0: return 'unknown', dict(nall=0, nt=0, ncon=0)
    Vp = CM['V'][:, ip]; nv = Vp.sum(0); t = nv >= CP['OWNV']; nt = int(t.sum())
    inf = dict(nall=nall, nt=nt)
    if nt < CP['OWNT'] or nt < CP['OWNF'] * nall: inf['ncon'] = 0; return 'unknown', inf
    con = CM['con'][ip] & t
    if CP['OINF'] and U is not None and np.isfinite(U).any():
        Uk = np.nan_to_num(U); pred = Uk[:, 0:1] * CM['nx'][ip][None] + Uk[:, 1:2] * CM['ny'][ip][None]
        tau = CM['tau'][:, ip].astype(np.float32)
        infm = (Vp & np.isfinite(U[:, :1]) & (np.abs(pred) >= np.maximum(CP['TZ'] * tau, CP['DMIN']))).sum(0) >= CP['NCON']
        den = t & (infm | con); nd = int(den.sum()); inf['ninf'] = nd
        if nd < CP['OWNT']: inf['ncon'] = int(con.sum()); return 'unknown', inf
    else: nd = nt
    inf['ncon'] = int(con.sum()); inf['fcon'] = round(inf['ncon'] / max(nd, 1), 3)
    return ('moving' if inf['fcon'] >= CP['BFRAC'] and inf['ncon'] >= CP['NCMIN'] else 'static'), inf


def obj_U(CM, m):
    """the object's own per-lag image motion from its contradicting px (as trim); None if < TCORE contradicting px"""
    ii = CM['ii']; core = ii[_dil(m, 2) & (ii >= 0)]; core = core[CM['con'][core]]
    if len(core) < CP['TCORE']: return None
    U = fit_U(CM, core)
    return U if np.isfinite(U).any() else None


def moving_neighbours(CM, lab, body):
    """zones adjacent to body (mostly outside it) whose OTHER edges (away from body, not image border) contradict -> union of their
    edge bands (the occlusion edge between body and such a zone belongs to the moving neighbour)."""
    ring = _dil(body, CP['ONB']) & ~body
    zs, cnt = np.unique(lab[ring], return_counts=True)
    far = ~_dil(body, CP['ONB'] + 2) & ~border_band(); out = np.zeros((H, W), bool); nm = []
    for z, c in zip(zs, cnt):
        if z == 0 or c < 10: continue
        zm = lab == z
        if (zm & body).sum() >= 0.5 * zm.sum(): continue
        st, inf = evidence(CM, _dil(zm, CP['OZB']) & far)
        if st == 'moving': out |= _dil(zm, CP['OZB']); nm.append((int(z), inf.get('fcon')))
    return out, nm


def own_test(CM, lab, body, excl=None):
    """seed / object level: body (filled) is moving only on its OWN tested contradicting px (band 2 px as body_test, image border band,
    bands of moving neighbours and excl removed). Returns (state, info)."""
    mvn, nm = moving_neighbours(CM, lab, body)
    own = _dil(body, 2) & ~border_band() & ~mvn
    if excl is not None: own &= ~excl
    st, inf = evidence(CM, own, obj_U(CM, body) if CP['OINF'] else None); inf['mvnb'] = nm
    return st, inf


def zone_prune(CM, m, lab, log=None):
    """every colour zone of outline m except the main (largest) one stays only on its own evidence: own px = its edge band away from
    the rest of the outline (shared band excluded) and from the image border; 'unknown' or 'static' -> removed. Label-0 (colour edge)
    pixels stay only next to a kept zone; largest connected component kept."""
    zs, cnt = np.unique(lab[m], return_counts=True)
    keep = [(z, c) for z, c in zip(zs, cnt) if z > 0]
    if len(keep) < 2: return m, 0
    main = max(keep, key=lambda x: x[1])[0]; rem = np.zeros_like(m); nrem = 0; A = int(m.sum())
    U = obj_U(CM, m) if CP['OINF'] else None
    for z, c in keep:
        if z == main: continue
        zm = m & (lab == z); restz = m & ~zm & (lab > 0)   # other zones of the outline (label-0 edge px belong to no zone)
        own = _dil(zm, 3) & ~_dil(restz, 4) & ~border_band()
        st, inf = evidence(CM, own, U)
        if st != 'moving':
            rem |= zm; nrem += int(c)
            if log: log(f'prune zone {z} area {int(c)} {st} {inf}')
    if nrem == 0: return m, 0
    kz = m & ~rem & (lab > 0)
    out = kz | (m & (lab == 0) & _dil(kz, 2))
    n, lb, stt, _ = cv2.connectedComponentsWithStats(out.astype(np.uint8), 8)
    if n > 2: out = lb == (1 + int(np.argmax(stt[1:, 4])))
    elif n < 2: return m, 0
    return out, int(A - out.sum())
