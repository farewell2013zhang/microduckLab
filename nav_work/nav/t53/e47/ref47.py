"""t47/ref47.py: OFFLINE reference mover detector v2 (design 055 T47). No neural network, no depth / ranging, half resolution.
On top of t46 seeds (ref46.detect: mover edge regions with a region velocity relative to the camera rhythm):
  zones      colour zones = connected low-gradient areas bounded by colour edges
  fill_body  seed -> whole closed body: zones whose informative boundary moves WITH the seed motion (per-pixel likelihood ratio)
  verify     filled body (all textured px incl. interior) must fit one motion vs its surrounding ring, agree over all its edges,
             consistent in both time directions
  hinge      onset / stop test of a body: motion starting at t0 (scanned) on the forward lags
  carry      frame-to-frame body propagation (flow inside the body + zone snapping) with appearance continuity
"""
import os, sys, pickle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cv2
import ref46 as M
H, W = M.H, M.W
P2 = dict(ZE=6.0,       # zone edge threshold (structure tensor sqrt l1)
          LR=4.0,       # per-pixel likelihood-ratio margin (chi2 units after per-pixel scale)
          GMIN_INF=1.0,  # informative edge: predicted growth over the window >= this (half px)
          ZWITH=0.6, ZMIN=4,
          ZMAXF=3.0,    # zone area <= ZMAXF x seed bbox area (huge background zones never join)
          VZ=5.0, VAGREE=0.6, VRING=1,
          HT=4.0, VAG=0.2, TR2=0.5, TCOS=0.5)       # hinge decision margin (chi2 units / inflation)
FC = None


def get_F(clip, r, cache_dir=None):
    fn = f'{cache_dir}/{clip.tag}_{r:06d}.F.pkl' if cache_dir else None
    if fn and os.path.exists(fn):
        Z = pickle.load(open(fn, 'rb'))
        F = dict(Z); F['D'] = Z['D'].astype(np.float32); F['S'] = Z['S'].astype(np.float32); F['FM'] = Z['FM'].astype(np.float32)
        F['V'] = np.unpackbits(Z['V'])[:Z['vshape'][0] * H * W].reshape(Z['vshape'][0], H, W).astype(bool)
        return F
    F = M.frame_rel(clip, r)
    best = M.fit_pixels(F)
    regs, mv, cand = M.regions(F, best, clip.img(r))
    F['regs'] = [dict(mask=g['mask'], fit=g['fit'], npx=g['npx']) for g in regs]
    F['cand'] = [dict(mask=g['mask'], fit=g['fit'], npx=g['npx']) for g in cand]
    F['zbest'] = best['z'].astype(np.float16)
    if fn:
        Z = {k: v for k, v in F.items() if k not in ('D', 'S', 'FM', 'V')}
        Z['D'] = F['D'].astype(np.float16); Z['S'] = F['S'].astype(np.float16); Z['FM'] = F['FM'].astype(np.float16)
        Z['V'] = np.packbits(F['V']); Z['vshape'] = F['V'].shape
        pickle.dump(Z, open(fn + '.tmp', 'wb')); os.replace(fn + '.tmp', fn)
    return F


def zones(F):
    edge = F['l1'] >= P2['ZE']
    nz, lab = cv2.connectedComponents((~edge).astype(np.uint8), connectivity=4)
    return lab, edge


def pix_lr(F, sel, js, v, zoom, c, rad, tfun=None):
    """per pixel in sel: chi2(still) - chi2(moving with body motion v, zoom about c), each pixel's own rhythm gain free.
    returns ys, xs, lr (scaled), informative (predicted growth >= GMIN_INF)"""
    ys, xs = np.nonzero(sel)
    d = F['D'][js][:, ys, xs]; s_ = F['S'][js][:, ys, xs]; V = F['V'][js][:, ys, xs]
    w = V / ((F['sig'][js] ** 2)[:, None] + (M.P['REL'] * F['FM'][js][:, ys, xs]) ** 2)
    tau = F['tau'][js]; t = (tfun(tau) if tfun else tau)[:, None] * np.ones_like(d)
    g = F['nx'][ys, xs] * v[0] + F['ny'][ys, xs] * v[1] + zoom * (F['nx'][ys, xs] * (xs - c[0]) + F['ny'][ys, xs] * (ys - c[1])) / rad
    ss = (w * s_ * s_).sum(0) + 1e-6
    a0 = (w * d * s_).sum(0) / ss; chi0 = (w * (d - a0 * s_) ** 2).sum(0)
    e = d - g[None] * t
    a1 = (w * e * s_).sum(0) / ss; chi1 = (w * (e - a1 * s_) ** 2).sum(0)
    nv = V.sum(0)
    sc = np.maximum(np.minimum(chi0, chi1) / np.maximum(nv - 2, 1), 1.0)
    lr = (chi0 - chi1) / sc
    inf = (np.abs(g) * np.max(np.abs(t[:, 0])) >= P2['GMIN_INF']) & (nv >= 4)
    return ys, xs, lr, inf


def fill_body(F, lab, edge, seed, fit):
    """seed mask + its region fit -> filled body mask (or None)"""
    js = [j for j in range(len(F['lag'])) if fit['win'][0] <= F['lag'][j] <= fit['win'][1]]
    ys, xs = np.nonzero(seed & F['tex'])
    if len(xs) < 5: return None, None
    c = (xs.mean(), ys.mean()); rad = max(np.sqrt(((xs - c[0]) ** 2 + (ys - c[1]) ** 2).mean()), 1.0)
    x0, y0, x1, y1 = xs.min(), ys.min(), xs.max(), ys.max()
    bw, bh = x1 - x0 + 1, y1 - y0 + 1; barea = bw * bh
    roi = np.zeros((H, W), bool)
    roi[max(0, y0 - bh):min(H, y1 + bh + 1), max(0, x0 - bw):min(W, x1 + bw + 1)] = True
    py, px, lr, inf = pix_lr(F, roi & F['tex'], js, fit['v'], fit['zoom'], c, rad)
    withm = np.zeros((H, W), bool); agm = np.zeros((H, W), bool)
    withm[py[inf & (lr > P2['LR'])], px[inf & (lr > P2['LR'])]] = True
    agm[py[inf & (lr < -P2['LR'])], px[inf & (lr < -P2['LR'])]] = True
    zl = np.unique(lab[roi & (cv2.dilate(seed.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)]); zl = zl[zl > 0]
    body = np.zeros((H, W), bool); K5 = np.ones((5, 5), np.uint8)
    info = []
    for z in zl:
        zm = lab == z; a = int(zm.sum())
        if a > P2['ZMAXF'] * barea: info.append((int(z), a, -1, -1)); continue
        bd = (cv2.dilate(zm.astype(np.uint8), K5) > 0) & edge
        nw = int((withm & bd).sum()); na = int((agm & bd).sum())
        info.append((int(z), a, nw, na))
        if nw >= P2['ZMIN'] and nw >= P2['ZWITH'] * (nw + na): body |= zm
    if body.sum() == 0: return None, info
    # outline: edge pixels next to joined zones that move with the body, plus the seed's own moving edges
    near = cv2.dilate(body.astype(np.uint8), K5) > 0
    body |= near & edge & ~agm
    body = closed_fill(body)
    return body, info


def closed_fill(m):
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1: return m > 0
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])); m = (lab == k).astype(np.uint8)
    ff = m.copy(); pad = np.zeros((H + 2, W + 2), np.uint8)
    inv = (1 - m).astype(np.uint8); cv2.floodFill(inv, pad, (0, 0), 2)
    holes = inv == 1
    return (m > 0) | holes


def gfit(F, sel, js, tfun=None, mvsel=None):
    """M.region_fit with an arbitrary time function (hinge) and chi2 returned"""
    ys, xs = np.nonzero(sel)
    if len(xs) < 8: return None
    d = F['D'][js][:, ys, xs]; s_ = F['S'][js][:, ys, xs]; V = F['V'][js][:, ys, xs]
    w = V / ((F['sig'][js] ** 2)[:, None] + (M.P['REL'] * F['FM'][js][:, ys, xs]) ** 2)
    tau = F['tau'][js]; t = (tfun(tau) if tfun else tau)[:, None] * np.ones_like(d)
    ss = (w * s_ * s_).sum(0) + 1e-6
    dt = d - s_ * ((w * d * s_).sum(0) / ss); tt = t - s_ * ((w * t * s_).sum(0) / ss)
    nx, ny = F['nx'][ys, xs], F['ny'][ys, xs]
    cx, cy = xs.mean(), ys.mean(); rad = max(np.sqrt(((xs - cx) ** 2 + (ys - cy) ** 2).mean()), 1.0)
    G = np.stack([nx, ny, (nx * (xs - cx) + ny * (ys - cy)) / rad], 1)
    q = (w * tt * tt).sum(0); A = (G * q[:, None]).T @ G; rh = G.T @ (w * tt * dt).sum(0)
    if np.linalg.cond(A) > 1e8: return None
    v = np.linalg.solve(A, rh)
    res = dt - tt * (G @ v)[None]
    chi = float((w * res * res).sum()); chi0 = float((w * dt * dt).sum()) + 1e-9
    dof = max(V.sum() - 3 - len(xs), 1); sc2 = max(chi / dof, 1.0) * M.P['CORR']
    z = float(np.sqrt(max(v @ A @ v, 0) / sc2)); span = float(np.max(np.abs(t[:, 0])))
    bi = (w * tt * dt).sum(0) / np.maximum(q, 1e-9); pred = G @ v
    infm = np.abs(pred) * span >= P2['GMIN_INF']
    mm = infm if mvsel is None else (infm & mvsel[ys, xs])
    agree = float(np.mean((np.sign(bi) == np.sign(pred))[mm])) if mm.sum() >= 5 else 0.0
    Mn = np.array([[(nx * nx).sum(), (nx * ny).sum()], [(nx * ny).sum(), (ny * ny).sum()]]); ev = np.linalg.eigvalsh(Mn)
    Av = np.linalg.inv(A) * sc2
    gse = float(np.sqrt(max(Av[0, 0] + Av[1, 1], 0))) * span   # se of the growth (px over the window)
    return dict(v=[float(v[0]), float(v[1])], zoom=float(v[2]), z=z, chi=chi, chi0=chi0, sc2=sc2, g=float(max(np.hypot(v[0], v[1]), abs(v[2])) * span),
                gse=gse, cov=Av, js=list(js), agree=agree, dirr=float(ev[0] / max(ev[1], 1e-9)), c=(cx, cy), rad=rad, n=len(xs))


def js_of(F, lo, hi):
    return [j for j in range(len(F['lag'])) if lo <= F['lag'][j] <= hi]


K9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)); K25 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))


def ring_of(F, m):
    return (cv2.dilate(m.astype(np.uint8), K25) > 0) & ~(cv2.dilate(m.astype(np.uint8), K9) > 0) & F['tex']


def body_motion(F, body, lo, hi, tfun=None):
    """fit of the whole body vs its ring over lags lo..hi: returns fit with grel (relative growth) and zrel"""
    js = js_of(F, lo, hi)
    if len(js) < 3: return None
    sel = body & F['tex']
    f = gfit(F, sel, js, tfun)
    if f is None: return None
    rg = ring_of(F, body)
    fr = gfit(F, rg, js, tfun) if rg.sum() >= 15 else None
    if fr is None:
        f['grel'] = f['g']; f['ring'] = None; f['dv'] = np.array(f['v'] + [f['zoom']]); f['dcov'] = f['cov']
    else:
        dv = np.array(f['v'] + [f['zoom']]) - np.array(fr['v'] + [fr['zoom']])
        span = f['g'] / max(np.hypot(*f['v']), abs(f['zoom']), 1e-9) if f['g'] > 0 else 0
        f['grel'] = float(max(np.hypot(dv[0], dv[1]), abs(dv[2])) * span); f['ring'] = fr['v'] + [fr['zoom']]
        f['dv'] = dv; f['dcov'] = f['cov'] + fr['cov']
    return f


def verify(F, body):
    """one-body test over centred windows (both time directions); returns (ok, best fit, per-window list)"""
    out = []; ok = False; bestf = None
    for (lo, hi) in [(-8, 8), (-16, 16), (-30, 30)]:
        f = body_motion(F, body, lo, hi)
        if f is None: continue
        f['win'] = (lo, hi)
        f['ok'] = bool(f['z'] >= P2['VZ'] and f['g'] >= M.P['D0'] and f['agree'] >= P2['VAGREE'] and f['dirr'] >= M.P['DIRR']
                       and f['grel'] >= max(M.P['D0'], M.P['RFRAC'] * f['g']))
        out.append(f)
        if bestf is None or (f['ok'], f['z']) > (bestf['ok'], bestf['z']): bestf = f
    ok = bestf is not None and bestf['ok']
    # both time directions must agree: before- and after-window motions, where both significant, point the same way
    if ok:
        fb = body_motion(F, body, -16, -1); fa = body_motion(F, body, 1, 16)
        if fb and fa and fb['z'] >= 3 and fa['z'] >= 3:
            vb = np.array(fb['v'] + [fb['zoom']]); va = np.array(fa['v'] + [fa['zoom']])
            if vb @ va <= 0: ok = False
    # one body: every informative body edge must move with the body motion (per-pixel likelihood ratio, own rhythm gain free);
    # a lone moving edge on a still body (occlusion / shadow / turn edge) leaves the other edges voting 'still'
    vote = dict(w=0, a=0)
    fm = [f for f in out if f['win'] == (-16, 16)]
    if fm:
        f = fm[0]; js = js_of(F, -16, 16)
        _, _, lr, inf = pix_lr(F, body & F['tex'], js, f['v'], f['zoom'], f['c'], f['rad'])
        vote = dict(w=int((inf & (lr > P2['LR'])).sum()), a=int((inf & (lr < -P2['LR'])).sum()))
    allok = len(out) == 3 and all(f['ok'] for f in out)
    tj = traj(F, body)
    strict = ok and allok and tj is not None and tj['ok'] and vote['w'] >= 10 and vote['a'] <= P2['VAG'] * (vote['w'] + vote['a'])
    return ok, bestf, out, dict(vote=vote, allok=allok, strict=strict, traj=tj)


def traj(F, body, lo=-30, hi=30):
    """whole-body displacement relative to its surrounding ring, per lag (translation + zoom about the body centre), across the whole
    window in both time directions: r_j = v tau_j + alpha ds_j (ds_j = local rhythm = image motion per unit inverse depth; alpha = body-ring inverse-depth difference, a nuisance never used).
    A mover keeps one growing displacement: before- and after-halves give the same v."""
    ys, xs = np.nonzero(body & F['tex']); ring = ring_of(F, body); yr, xr = np.nonzero(ring)
    if len(xs) < 8 or len(xr) < 15: return None
    cx, cy = xs.mean(), ys.mean(); rad = max(np.sqrt(((xs - cx) ** 2 + (ys - cy) ** 2).mean()), 1.0)
    def G(yy, xx):
        nx, ny = F['nx'][yy, xx], F['ny'][yy, xx]
        return np.stack([nx, ny, (nx * (xx - cx) + ny * (yy - cy)) / rad], 1)
    Gb, Gr = G(ys, xs), G(yr, xr)
    R = []; DS = []; TT = []
    for j in js_of(F, lo, hi):
        vb = F['V'][j][ys, xs]; vr = F['V'][j][yr, xr]
        if vb.sum() < 8 or vr.sum() < 12: continue
        try:
            ub = np.linalg.lstsq(Gb[vb], np.stack([F['D'][j][ys, xs][vb], F['S'][j][ys, xs][vb]], 1), rcond=None)[0]
            ur = np.linalg.lstsq(Gr[vr], np.stack([F['D'][j][yr, xr][vr], F['S'][j][yr, xr][vr]], 1), rcond=None)[0]
        except np.linalg.LinAlgError:
            continue
        R.append(ub[:, 0] - ur[:, 0]); DS.append(0.5 * (ub[:, 1] + ur[:, 1])); TT.append(F['tau'][j])
    if len(TT) < 6: return None
    R = np.array(R); DS = np.array(DS); TT = np.array(TT)
    def fit(m, quad=False):
        # unknowns v (3) + alpha (1) [+ acceleration (3)]: r = v t + alpha ds [+ q t^2/2]
        A = np.zeros((3 * m.sum(), 7 if quad else 4)); y = R[m].reshape(-1)
        for c in range(3):
            A[c::3, c] = TT[m]; A[c::3, 3] = DS[m][:, c]
            if quad: A[c::3, 4 + c] = TT[m] ** 2 / 2
        p = np.linalg.lstsq(A, y, rcond=None)[0]; res = y - A @ p
        return p, res, y
    pf, res, y = fit(np.ones(len(TT), bool), quad=True)
    r2 = 1 - (res ** 2).sum() / max((y ** 2).sum(), 1e-9)
    mb, ma = TT < 0, TT > 0
    out = dict(v=pf[:3], alpha=pf[3], r2=float(r2), span=float(np.abs(TT).max()), n=len(TT))
    out['g'] = float(np.hypot(pf[0], pf[1]) * out['span']) if True else 0
    out['g'] = float(max(np.hypot(pf[0], pf[1]), abs(pf[2])) * out['span'])
    if mb.sum() >= 3 and ma.sum() >= 3:
        pb, _, _ = fit(mb); pa, _, _ = fit(ma)
        vb, va = pb[:3], pa[:3]; nb, na = np.linalg.norm(vb), np.linalg.norm(va)
        out['cos'] = float(vb @ va / max(nb * na, 1e-9)); out['ratio'] = float(nb / max(na, 1e-9))
    else:
        out['cos'] = 0.0; out['ratio'] = 0.0
    out['ok'] = bool(out['g'] >= M.P['D0'] and out['r2'] >= P2['TR2'] and out['cos'] >= P2['TCOS'] and 0.2 <= out['ratio'] <= 5.0)
    return out


def hinge(F, body, side=1, cands=None):
    """onset (side=+1, forward lags) or stop (side=-1, backward lags): motion d = g(v) * (side*(tau - t0))_+ ;
    returns dict(t0 best, dchi vs t0=0, dchi vs still, z) in chi2 units / inflation"""
    if side > 0: js = js_of(F, 1, 30)
    else: js = js_of(F, -30, -1)
    taus = np.abs(F['tau'][js])
    cands = cands if cands is not None else [0.0] + sorted(set(np.round(taus[:-1], 4)))
    sel = body & F['tex']
    res = []
    for t0 in cands:
        f = gfit(F, sel, js, (lambda tau, t0=t0: np.maximum(np.abs(tau) - t0, 0) * np.sign(tau)))
        if f is None: continue
        res.append((t0, f))
    if not res: return None
    still_chi = res[0][1]['chi0']
    best = min(res, key=lambda x: x[1]['chi'])
    sc2 = best[1]['sc2']
    r0 = res[0][1]
    return dict(t0=float(best[0]), z=best[1]['z'], g=best[1]['g'], dchi0=(r0['chi'] - best[1]['chi']) / sc2,
                dstill=(still_chi - best[1]['chi']) / sc2, z0=r0['z'], g0=r0['g'], all=[(t, f['chi'] / sc2, f['z']) for t, f in res])


def carry(clip, f, g, body_f, lab_g, edge_g):
    """propagate body from frame f to g (adjacent): flow inside the body (rotation prewarped) -> warped mask -> zone snapping"""
    Ir = clip.img(f); Gr = M.gray(Ir)
    fl, valid, _ = M.pair(clip, f, g, Ir, Gr)
    R, _ = clip.rel(f, g); Hm = M.KH @ R @ np.linalg.inv(M.KH)
    ys, xs = np.nonzero(body_f)
    sel = valid[ys, xs]
    if sel.sum() < 5: sel[:] = True
    # similarity fit (translation + scale) of the body's flow, robust
    X = np.stack([xs, ys], 1).astype(np.float64); U = fl[ys, xs].astype(np.float64)
    c = X[sel].mean(0); wts = np.ones(sel.sum())
    for _ in range(4):
        Xs = X[sel] - c; Us = U[sel]
        A = np.zeros((2 * len(Xs), 3)); A[0::2, 0] = 1; A[1::2, 1] = 1; A[0::2, 2] = Xs[:, 0]; A[1::2, 2] = Xs[:, 1]
        b = Us.reshape(-1); ww = np.repeat(wts, 2)
        p = np.linalg.lstsq(A * ww[:, None], b * ww, rcond=None)[0]
        r = np.hypot(*(Us - (A @ p).reshape(-1, 2)).T); s = max(1.4826 * np.median(r), 0.3); wts = 1 / (1 + (r / (2 * s)) ** 2)
    # prewarped coords of the new position, then into frame g pixels
    Xn = (X - c) * (1 + p[2]) + c + p[:2]
    q = np.concatenate([Xn, np.ones((len(Xn), 1))], 1) @ Hm.T; Xg = q[:, :2] / q[:, 2:3]
    wm = np.zeros((H, W), np.uint8)
    xi = np.round(Xg[:, 0]).astype(int); yi = np.round(Xg[:, 1]).astype(int); ok = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
    wm[yi[ok], xi[ok]] = 1
    wm = cv2.morphologyEx(wm, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
    # snap: zones mostly inside the warped mask join; edges inside the (slightly dilated) mask join
    snap = np.zeros((H, W), bool)
    for z in np.unique(lab_g[wm]):
        if z == 0: continue
        zm = lab_g == z; a = zm.sum(); ov = (zm & wm).sum()
        if ov >= 0.5 * a: snap |= zm
    wd = cv2.dilate(wm.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    snap |= wd & edge_g & (cv2.dilate(snap.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
    if snap.sum() == 0: snap = wm
    snap = closed_fill(snap)
    return snap, wm, dict(scale=float(1 + p[2]), shift=[float(p[0]), float(p[1])])


def mean_lab(img, m):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).reshape(-1, 3)[m.reshape(-1)]
    return lab.astype(np.float32).mean(0) if len(lab) else np.zeros(3, np.float32)


def iou(a, b):
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 0.0


def frame_bodies(F):
    """all t46 seed regions (confirmed + candidates) of one frame -> filled bodies with the verification results"""
    lab, edge = zones(F); out = []
    for kind in ('regs', 'cand'):
        for g in F[kind]:
            body, _ = fill_body(F, lab, edge, g['mask'], g['fit'])
            if body is None: continue
            ok, bf, ws, ex = verify(F, body)
            out.append(dict(kind=kind, body=body, ok=ok, strict=ex['strict'], vw=ex['vote']['w'], va=ex['vote']['a'],
                            z=bf['z'] if bf else 0.0, area=int(body.sum())))
    return out, lab, edge


def onset_fit(T, recs, u, tgrid, trs=(0.1, 0.2, 0.3, 0.45, 0.6, 0.8)):
    """change point of the background-relative velocity along the confirmed motion direction u.
    recs: list of (t_r, taus of the window lags, dv (3), dcov (3x3)); model velocity v(t) = b + c * clip((t - t_on) / Tr, 0, 1)
    (b = still-level nuisance, smooth start ramp of length Tr); each frame measures the LS slope of the displacement over its own
    window lags (exact window response). Returns the best t_on (min chi2 over t_on, Tr) and the chi2 profile over t_on."""
    P_ = np.array([u @ r[2] for r in recs]); S_ = np.array([np.sqrt(max(u @ r[3] @ u, 1e-6)) for r in recs]); w = 1 / S_ ** 2
    def resp(t_on, Tr):
        out = []
        for (tr, taus, _, _) in recs:
            taus = np.asarray(taus); X = []
            for tau in taus:
                a, b = (tr, tr + tau) if tau > 0 else (tr + tau, tr)
                def Ii(x):   # integral of clip((t - t_on)/Tr, 0, 1) from -inf.. x (relative)
                    y = x - t_on
                    if y <= 0: return 0.0
                    if y <= Tr: return y * y / (2 * Tr)
                    return Tr / 2 + (y - Tr)
                I = Ii(b) - Ii(a); X.append(I if tau > 0 else -I)
            X = np.array(X); out.append((taus * X).sum() / max((taus * taus).sum(), 1e-9))
        return np.array(out)
    prof = {}; best = None
    for t_on in tgrid:
        for Tr in trs:
            h = resp(t_on, Tr); A = np.stack([np.ones_like(h), h], 1)
            AtA = (A * w[:, None]).T @ A
            if np.linalg.cond(AtA) > 1e10: continue
            bc = np.linalg.solve(AtA, (A * w[:, None]).T @ P_)
            if bc[1] <= 0: continue
            chi = float((w * (P_ - A @ bc) ** 2).sum())
            k = round(float(t_on), 3); prof[k] = min(prof.get(k, 1e18), chi)
            if best is None or chi < best[1]: best = (float(t_on), chi, float(bc[0]), float(bc[1]), Tr)
    return dict(t_on=best[0], chi=best[1], b=best[2], c=best[3], Tr=best[4], curve=sorted(prof.items()), p=P_.tolist(), se=S_.tolist())


def rel_series(F, body, lo=-30, hi=30):
    """per lag: body displacement relative to its ring (translation + zoom about the body centre) and the rhythm difference"""
    ys, xs = np.nonzero(body & F['tex']); ring = ring_of(F, body); yr, xr = np.nonzero(ring)
    if len(xs) < 8 or len(yr) < 15: return None
    cx, cy = xs.mean(), ys.mean(); rad = max(np.sqrt(((xs - cx) ** 2 + (ys - cy) ** 2).mean()), 1.0)
    def G(yy, xx):
        nx, ny = F['nx'][yy, xx], F['ny'][yy, xx]
        return np.stack([nx, ny, (nx * (xx - cx) + ny * (yy - cy)) / rad], 1)
    Gb, Gr = G(ys, xs), G(yr, xr); out = []
    for j in js_of(F, lo, hi):
        vb = F['V'][j][ys, xs]; vr = F['V'][j][yr, xr]
        if vb.sum() < 8 or vr.sum() < 12: continue
        try:
            ub = np.linalg.lstsq(Gb[vb], np.stack([F['D'][j][ys, xs][vb], F['S'][j][ys, xs][vb]], 1), rcond=None)[0]
            ur = np.linalg.lstsq(Gr[vr], np.stack([F['D'][j][yr, xr][vr], F['S'][j][yr, xr][vr]], 1), rcond=None)[0]
        except np.linalg.LinAlgError:
            continue
        out.append((float(F['tau'][j]), ub[:, 0] - ur[:, 0], 0.5 * (ub[:, 1] + ur[:, 1])))
    return out


def onset_fit2(series, u, tgrid, trs=(0.06, 0.12, 0.2, 0.3, 0.45, 0.6, 0.8, 1.0, 1.5, 2.5)):
    """joint change point over many reference frames r: q_rj = u . r_rj = alpha_r (u . ds_rj) + c [Psi(t_r + tau_j) - Psi(t_r)],
    Psi = integral of the start profile clip((t - t_on)/Tr, 0, 1) (still before t_on). alpha_r = per-frame parallax nuisance.
    Robust (Cauchy reweighting). Returns t_on of min cost and the profile over t_on."""
    def Psi(t, t_on, Tr):
        y = np.maximum(t - t_on, 0)
        return np.where(y <= Tr, y * y / (2 * Tr), Tr / 2 + (y - Tr))
    rows = []
    for k, (tr, ser) in enumerate(series):
        for (tau, r, ds) in ser:
            rows.append((k, tr, tau, float(u @ r), float(u @ ds)))
    K = len(series); A0 = np.array(rows)
    kk = A0[:, 0].astype(int); tr = A0[:, 1]; tau = A0[:, 2]; q = A0[:, 3]; ds = A0[:, 4]
    best = None; prof = {}
    for t_on in tgrid:
        for Tr in trs:
            h = Psi(tr + tau, t_on, Tr) - Psi(tr, t_on, Tr)
            A = np.zeros((len(q), K + 1)); A[np.arange(len(q)), kk] = ds; A[:, K] = h
            w = np.ones(len(q))
            for _ in range(4):
                AtA = (A * w[:, None]).T @ A + 1e-6 * np.eye(K + 1)
                p = np.linalg.solve(AtA, (A * w[:, None]).T @ q)
                res = q - A @ p; sc = max(1.4826 * np.median(np.abs(res)), 0.3); w = 1 / (1 + (res / (2.5 * sc)) ** 2)
            cost = float(np.log1p((res / (2.5 * sc)) ** 2).sum()) if False else float((w * res ** 2).sum() / sc ** 2)
            cost = float(np.log1p((res / 1.0) ** 2).sum())
            if p[K] <= 0: continue
            kq = round(float(t_on), 3); prof[kq] = min(prof.get(kq, 1e18), cost)
            if best is None or cost < best[1]: best = (float(t_on), cost, float(p[K]), Tr)
    return dict(t_on=best[0], cost=best[1], c=best[2], Tr=best[3], curve=sorted(prof.items()))
