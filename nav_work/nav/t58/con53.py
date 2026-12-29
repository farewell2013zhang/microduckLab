"""t58/con53.py = t53c/con53.py + T57 flags (V1 ownership: seed_excl / add_gate; V2 rotation prior: D0 rows + rotation-error tau; V3 prediction-side tau),
all default OFF = T53n bit-identical.  t53c/con53.py: T53 contradiction test (design 055 §97). No background prediction: every point is assumed BACKGROUND and is flagged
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
          V2=0, V2TS=0.01, V2ROT=0.45, V3=0, V3F=0.12, V3ROT=0.145, V3REL=0.12, V3LOW=1, EB=7, OWNT=20, OWNC=6, OWNW=0.5, W2=0, W1MIN=0)   # t58 W2 seed flow; t57 flags (0 = T53n)
GRID = None
_rc0 = M.rot_correct
def _rc57(F, *a, **k):
    if CP.get('V2') or CP.get('W2'): F['D0'] = F['D'].copy()      # t57 V2 / t58 W2: flow before the free per-lag rotation fit (sensor pre-warp only)
    return _rc0(F, *a, **k)
if getattr(M.rot_correct, '__name__', '') != '_rc57': M.rot_correct = _rc57


def lag_motion(clip, F):
    """t57: per lag sensor rotation angle (deg) and camera translation norm (m) between r and k (pose 'e' = prediction side)"""
    r = F['r']; ang = []; tn = []
    for k in F['ks']:
        Rk, tk = clip.rel(r, int(k)); ang.append(np.degrees(np.arccos(np.clip((np.trace(Rk) - 1) / 2, -1, 1)))); tn.append(float(np.linalg.norm(tk)))
    return np.array(ang, np.float32), np.array(tn, np.float32)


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


def maps(clip, F, v2=None, v2rot=None):
    """per textured pixel: gain rho (free + neighbour-constrained), residual series, contradiction flag. Returns dict (compact).
    t58: v2=True forces the V2 flow (no free rotation fit on translating lags + sensor rotation error in tau) for this call (W2 seed maps)."""
    V2 = CP['V2'] if v2 is None else int(v2); V2ROT = CP['V2ROT'] if v2rot is None else float(v2rot)   # t58 W2=2: v2rot 0
    G = grid(); V = F['V']; nl = len(V)
    sel = F['tex'] & (V.sum(0) >= CP['MINV'])
    ys, xs = np.nonzero(sel); P = len(xs)
    out = dict(ys=ys, xs=xs, lag=np.array(F['lag']), sel=sel)
    if P == 0:
        out.update(rho=np.zeros(0, np.float32), con=np.zeros(0, bool), cons=np.zeros(0, bool), e=np.zeros((nl, 0), np.float16),
                   tau=np.zeros((nl, 0), np.float16), csgn=np.zeros(0, np.int8), side=np.zeros(0, np.int8))
        out['ii'] = np.full((H, W), -1, np.int32)   # t57: no tested px (key only read by the V1 functions)
        return out
    D = F['D'][:, ys, xs].astype(np.float32); S = F['S'][:, ys, xs].astype(np.float32); Vp = V[:, ys, xs]
    FMp = F['FM'][:, ys, xs].astype(np.float32); sig = np.asarray(F['sig'], np.float32)
    Tz = tz_of(clip, F)
    rvar = 0.0; rot_deg = None
    if v2 and 'D0' not in F: raise RuntimeError('W2: F has no D0 (CP W2 must be set before build_F)')
    if V2 or CP['V3']: rot_deg, tnorm = lag_motion(clip, F)
    if V2 and 'D0' in F:
        # t57 V2 (T56 2): lags with camera translation use the flow WITHOUT the free rotation fit (the fit absorbs parallax); the measured
        # sensor rotation error (V2ROT deg) is carried in tau instead; lags without translation keep the free fit
        use0 = tnorm >= CP['V2TS']
        D = np.where(use0[:, None], F['D0'][:, ys, xs].astype(np.float32), D)
        Bm2 = (M.rot_basis(F['nx'], F['ny'])[:, ys, xs].astype(np.float32) ** 2).sum(0)
        rvar = use0[:, None].astype(np.float32) * (Bm2[None] * np.radians(V2ROT) ** 2)
    if CP['V3']:
        # t57 V3 (T56 1, recommendation a): tau from prediction-side terms: floor + sensor rotation over the lag + small REL on FM (+ KAP below)
        base2 = CP['V3F'] ** 2 + (CP['V3ROT'] * rot_deg)[:, None] ** 2 + (CP['V3REL'] * FMp) ** 2 + rvar
    else:
        base2 = sig[:, None] ** 2 + (M.P['REL'] * FMp) ** 2 + rvar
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
        if CP['V3'] and CP['V3LOW']:
            # t57 V3: at least one contradicting lag among the side's low-rotation lags (rotation <= the side's median)
            low = (rot_deg[js] <= np.median(rot_deg[js]))[:, None]
            fpos &= (pos & low).any(0); fneg &= (neg & low).any(0)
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


# ---------------- t57 V1: occlusion-edge ownership ----------------
def border_band(eb=None):
    eb = CP['EB'] if eb is None else eb; b = np.zeros((H, W), bool); b[:eb] = b[-eb:] = True; b[:, :eb] = b[:, -eb:] = True; return b


def _U_of(CM, m):
    ii = CM['ii']; md = cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    core = ii[md & (ii >= 0)]; core = core[CM['con'][core]]
    if len(core) < CP['TCORE']: return None
    U = fit_U(CM, core)
    return U if np.isfinite(U).any() else None


def classify(CM, U, own):
    """zone's own px vs the object's image motion U_k: 'static' (informative and parallax-consistent), 'with' (moves with the object),
    'unknown' (too few informative entries or mixed) - unknown is not evidence"""
    ip = CM['ii'][own & (CM['ii'] >= 0)]
    if U is None or len(ip) < 5: return 'unknown', 0
    D = CM['D'][:, ip].astype(np.float32); tau = CM['tau'][:, ip].astype(np.float32); Vp = CM['V'][:, ip]; e = CM['e'][:, ip].astype(np.float32)
    Uk = np.nan_to_num(U); pred = Uk[:, 0:1] * CM['nx'][ip][None] + Uk[:, 1:2] * CM['ny'][ip][None]
    inf = Vp & np.isfinite(U[:, :1]) & (np.abs(pred) >= np.maximum(CP['TZ'] * tau, CP['DMIN'])); ninf = int(inf.sum())
    if ninf < CP['TINF']: return 'unknown', ninf
    withm = inf & (np.abs(D - pred) <= 2 * tau); stat = inf & (np.abs(e) <= 2 * tau) & ~withm
    fs, fw = stat.sum() / ninf, withm.sum() / ninf
    if fs >= CP['TST'] and fw <= CP['TWITH']: return 'static', ninf
    if fw >= CP['OWNW']: return 'with', ninf
    return 'unknown', ninf


def seed_excl(CM, body, lab, strict_unknown=True, log=None):
    """V1 seed ownership: px a seed may NOT use as its own evidence = image-border band + the band shared with every neighbour colour zone
    that is not positively static under the seed's own motion (a co-moving neighbour owns the occlusion edge: it is the nearer side;
    an untestable neighbour leaves the edge undecided when strict_unknown)"""
    K5 = np.ones((5, 5), np.uint8); K7 = np.ones((7, 7), np.uint8)
    bd5 = cv2.dilate(body.astype(np.uint8), K5) > 0; bd7 = cv2.dilate(body.astype(np.uint8), K7) > 0; bb = border_band()
    ex = bb.copy(); U = _U_of(CM, body); cls_ = {}
    for z in np.unique(lab[bd5 & ~body]):
        if z <= 0: continue
        Nm = (lab == z) & ~body; Nd = cv2.dilate(Nm.astype(np.uint8), K5) > 0
        c, ninf = classify(CM, U, Nd & ~bd7 & ~bb) if Nm.sum() >= 20 else ('unknown', 0)
        cls_[int(z)] = c
        if c == 'with' or (c == 'unknown' and strict_unknown): ex |= bd5 & Nd
    if log: log(f'seed_excl neighbours {cls_}')
    return ex


def add_gate(CM, m, wm, lab, log=None):
    """V1 add gate: a colour zone of outline m that the carried outline wm does not already cover (>= 50 %) is ADDED only on its OWN
    contradiction evidence (own px = zone edge band minus the band shared with the rest of the outline minus the image-border band):
    contradicting px >= BFRAC of the informative-or-contradicting own px (>= OWNT of them, >= OWNC contradicting). Static or unknown -> not added."""
    if not m.any(): return m, 0
    K5 = np.ones((5, 5), np.uint8); K7 = np.ones((7, 7), np.uint8); bb = border_band(); ii = CM['ii']
    wmd = cv2.dilate(wm.astype(np.uint8), K5) > 0; U = _U_of(CM, m); rem = np.zeros_like(m); nrem = 0
    for z in np.unique(lab[m]):
        if z <= 0: continue
        zm = m & (lab == z); c = int(zm.sum())
        if (zm & wmd).sum() >= 0.5 * c: continue
        rest = m & ~zm
        own = (cv2.dilate(zm.astype(np.uint8), K5) > 0) & ~(cv2.dilate(rest.astype(np.uint8), K7) > 0) & ~bb
        ip = ii[own & (ii >= 0)]; con = CM['con'][ip] if len(ip) else np.zeros(0, bool); ncon = int(con.sum())
        if U is not None and len(ip):
            Vp = CM['V'][:, ip]; tau = CM['tau'][:, ip].astype(np.float32)
            pred = np.nan_to_num(U)[:, 0:1] * CM['nx'][ip][None] + np.nan_to_num(U)[:, 1:2] * CM['ny'][ip][None]
            inf3 = (Vp & np.isfinite(U[:, :1]) & (np.abs(pred) >= np.maximum(CP['TZ'] * tau, CP['DMIN']))).sum(0) >= CP['NCON']
            ninfc = int((inf3 | con).sum())
        else: ninfc = ncon
        ok = ninfc >= CP['OWNT'] and ncon >= CP['OWNC'] and ncon >= CP['BFRAC'] * ninfc
        if not ok:
            rem |= zm; nrem += c
            if log: log(f'add_gate zone {int(z)} area {c} own px {len(ip)} inf|con {ninfc} con {ncon} -> not added')
    if nrem == 0: return m, 0
    out = m & ~rem & (lab > 0)
    out |= m & (lab == 0) & (cv2.dilate(out.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
    n, lb, st, _ = cv2.connectedComponentsWithStats(out.astype(np.uint8), 8)
    if n > 2:
        keep = [i for i in range(1, n) if (lb == i)[wmd].any()] or [1 + int(np.argmax(st[1:, 4]))]
        out = np.isin(lb, keep)
    if out.sum() < 40: return m, 0
    return out, int(m.sum() - out.sum())


# ---------------- t58 W1: carried-zone removal on POSITIVE static evidence ----------------
def carried_static(CM, m, lab, log=None, dbg=False):
    """W1: every colour zone of the output outline m except its largest is judged on its OWN edges (zone edge band minus the band shared
    with the rest of the outline minus the image-border band) against the object's own image motion U_k (from the outline's contradicting
    px): removed only when classify() says 'static' (>= TINF informative entries, >= TST of them parallax-consistent, <= TWITH moving with
    the object) - positive static evidence; 'unknown' and 'with' zones are kept (unknown is not evidence). Unlike T53 trim the zone need not
    touch the outline border band test and the image-border px are never used (an image border is no edge)."""
    if not m.any() or not len(CM['xs']): return m, 0, None
    K5 = np.ones((5, 5), np.uint8); K7 = np.ones((7, 7), np.uint8); bb = border_band()
    U = _U_of(CM, m)
    if U is None:
        if dbg and log: log('W1 no object motion (U) -> nothing judged')
        return m, 0, None
    zs, cnt = np.unique(lab[m], return_counts=True); ok_ = zs > 0; zs, cnt = zs[ok_], cnt[ok_]
    if len(zs) < 2: return m, 0, None
    zmax = zs[np.argmax(cnt)]; A = int(m.sum()); rem = np.zeros_like(m); nrem = 0
    for z, c in zip(zs, cnt):
        if z == zmax or c < CP['W1MIN']: continue
        zm = m & (lab == z); rest = m & (lab > 0) & (lab != z)   # rest = the OTHER zones (colour-edge px around the zone stay its own edge)
        own = (cv2.dilate(zm.astype(np.uint8), K5) > 0) & ~(cv2.dilate(rest.astype(np.uint8), K7) > 0) & ~bb
        cl, ninf = classify(CM, U, own)
        if dbg and log:
            ip_ = CM['ii'][own & (CM['ii'] >= 0)]; log(f'W1 zone {int(z)} tested own px {len(ip_)}')
        if dbg and log: log(f'W1 zone {int(z)} area {int(c)}/{A} own px {int(own.sum())} -> {cl} (inf {ninf})')
        if cl == 'static': rem |= zm; nrem += int(c)
    if nrem == 0 or nrem > 0.5 * A: return m, 0, None
    out = m & ~rem & (lab > 0)
    out |= m & (lab == 0) & (cv2.dilate(out.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
    n, lb, st, _ = cv2.connectedComponentsWithStats(out.astype(np.uint8), 8)
    if n > 2: out = lb == (1 + int(np.argmax(st[1:, 4])))
    if out.sum() < 40: return m, 0, None
    if log: log(f'W1 candidate {int(m.sum() - out.sum())} px (static own edges)')
    return out, int(m.sum() - out.sum()), rem
