"""t49/ref49.py: T49 changes on top of ref48 (switches in X9; all off = T48 frozen detector when ref48.X is set as frozen).
  TRAJ3   trajectory test with a SMOOTH-CURVE model and the measurement noise: body-vs-ring displacement per lag r(tau) with its own
          standard error (body + ring fit residuals); model r(tau) = smooth curve through 0 (tau, tau^2, tau^3 + two cubic knots at
          +-KN s: turns, speeding up, starting from rest all fit) + alpha * rhythm (parallax nuisance); robust (Cauchy) weights so a few
          bad lags (flow errors) do not decide. Fails only on JITTER (residual far above its own measurement noise = not one physical
          body) or on a displacement that is not significant (|r| < D0 or z < TZ over the window). No before/after direction rule.
  CONF    confirmation: see seg49 (strict bodies on >= 3 frames within a short span, linked; non-strict frames in between must be
          'ok' bodies of the same object or no body at all, never a body that votes still).
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cv2
import ref46 as M, ref47 as Q, ref48 as R8
H, W = M.H, M.W
X9 = dict(BORDER=0, BFILL=0.3, TRAJ3=0, KN=0.9, JIT=4.0, TZ=4.0, TMIN=6, WINOR=0, WINU=0, SIZEK=0.0, OWN=0, OWNB=4, OWNM=4.0, OWNR=0.6, OWNA=4.0, OWNS=12, OWNG=4, SIDE=0, SIDEN=5, SIDEK=2.0, OWNAG=0)


def rel_series_se(F, body, lo=-30, hi=30):
    ys, xs = np.nonzero(body & F['tex']); ring = Q.ring_of(F, body); yr, xr = np.nonzero(ring)
    if len(xs) < 8 or len(yr) < 15: return None
    cx, cy = xs.mean(), ys.mean(); rad = max(np.sqrt(((xs - cx) ** 2 + (ys - cy) ** 2).mean()), 1.0)
    def G(yy, xx):
        nx, ny = F['nx'][yy, xx], F['ny'][yy, xx]
        return np.stack([nx, ny, (nx * (xx - cx) + ny * (yy - cy)) / rad], 1)
    Gb, Gr = G(ys, xs), G(yr, xr); TT = []; R = []; DS = []; SE = []
    for j in Q.js_of(F, lo, hi):
        vb = F['V'][j][ys, xs]; vr = F['V'][j][yr, xr]
        if vb.sum() < 8 or vr.sum() < 12: continue
        sol = []
        for Gm, dd, ss, vv in ((Gb, F['D'][j][ys, xs], F['S'][j][ys, xs], vb), (Gr, F['D'][j][yr, xr], F['S'][j][yr, xr], vr)):
            A = Gm[vv]
            try:
                AtA = A.T @ A
                if np.linalg.cond(AtA) > 1e8: sol = None; break
                u = np.linalg.solve(AtA, A.T @ np.stack([dd[vv], ss[vv]], 1))
            except np.linalg.LinAlgError:
                sol = None; break
            res = dd[vv] - A @ u[:, 0]; s2 = (res ** 2).sum() / max(vv.sum() - 3, 1)
            sol.append((u, np.linalg.inv(AtA) * max(s2, M.P['SIG0'] ** 2) * M.P['CORR']))
        if not sol: continue
        TT.append(float(F['tau'][j])); R.append(sol[0][0][:, 0] - sol[1][0][:, 0]); DS.append(0.5 * (sol[0][0][:, 1] + sol[1][0][:, 1]))
        SE.append(np.sqrt(np.maximum(np.diag(sol[0][1] + sol[1][1]), 1e-4)))
    if not TT: return None
    return np.array(TT), np.array(R), np.array(DS), np.array(SE)


def smooth_fit(TT, R, DS, SE, kn=None):
    """robust smooth-curve fit of the body-vs-ring displacement series; returns g, z, chi2r, ok"""
    kn = X9['KN'] if kn is None else kn
    n = len(TT)
    if n < X9['TMIN']: return None
    B = [TT, TT ** 2, TT ** 3]
    if (TT > kn).sum() >= 2: B.append(np.maximum(TT - kn, 0) ** 3)
    if (TT < -kn).sum() >= 2: B.append(np.maximum(-TT - kn, 0) ** 3)
    B = np.stack(B, 1); nb = B.shape[1]
    A = np.zeros((3 * n, 3 * nb + 1)); y = R.reshape(-1); s = SE.reshape(-1)
    for c in range(3):
        A[c::3, c * nb:(c + 1) * nb] = B; A[c::3, 3 * nb] = DS[:, c]
    w = np.ones(3 * n)
    for _ in range(5):
        ww = w / s ** 2
        AtA = (A * ww[:, None]).T @ A + 1e-9 * np.eye(A.shape[1])
        p = np.linalg.solve(AtA, (A * ww[:, None]).T @ y); res = (y - A @ p) / s
        w = 1 / (1 + (res / 2.5) ** 2)
    dof = max(3 * n - A.shape[1], 1)
    chi2r = float((w * res ** 2).sum() / max(w.sum() * dof / (3 * n), 1e-9))
    cov = np.linalg.inv(AtA) * max(chi2r, 1.0)
    # displacement curve (translation norm / zoom) over the window; significance at the extreme lags
    best = (0.0, 0.0)
    for t in TT:
        bt = [t, t * t, t ** 3]
        if (TT > kn).sum() >= 2: bt.append(max(t - kn, 0) ** 3)
        if (TT < -kn).sum() >= 2: bt.append(max(-t - kn, 0) ** 3)
        bt = np.array(bt); Jm = np.zeros((3, A.shape[1]))
        for c in range(3): Jm[c, c * nb:(c + 1) * nb] = bt
        d = Jm @ p; Cd = Jm @ cov @ Jm.T
        g = float(max(np.hypot(d[0], d[1]), abs(d[2])))
        try: z = float(np.sqrt(max(d @ np.linalg.solve(Cd + 1e-9 * np.eye(3), d), 0)))
        except np.linalg.LinAlgError: z = 0.0
        if g >= M.P['D0'] and z > best[1]: best = (g, z)
        elif best[1] == 0 and g > best[0]: best = (g, 0.0)
    out = dict(g=best[0], z=best[1], chi2r=chi2r, n=n, alpha=float(p[-1]))
    out['ok'] = bool(out['g'] >= M.P['D0'] and out['z'] >= X9['TZ'] and chi2r <= X9['JIT'])
    out['why'] = '+'.join(k for k, bad in (('g', out['g'] < M.P['D0']), ('z', out['z'] < X9['TZ']), ('jit', chi2r > X9['JIT'])) if bad)
    return out


def traj(F, body, lo=-30, hi=30):
    if not X9['TRAJ3']: return R8.traj(F, body, lo, hi)
    s = rel_series_se(F, body, lo, hi)
    if s is None: return None
    return smooth_fit(*s)


KO = np.ones((3, 3), np.uint8)


def owned_out(F, body):
    """t49 rules 3/4 (edge ownership before any evidence): a textured pixel on the body's boundary band (OWNB px) belongs to the body
    only if its motion is explained better by the body's own motion than by the motion of the background right outside it (the ring
    sector next to it). Edges that move like the outside (an occluder's edge cutting the body, or a static object's edge against its
    static background) are not the body's outline and give no evidence; the outline may stay open. Returns the excluded pixels."""
    tex = body & F['tex']; ys, xs = np.nonzero(tex)
    if len(xs) < 8: return np.zeros_like(body)
    inner = cv2.erode(body.astype(np.uint8), np.ones((2 * X9['OWNB'] + 1,) * 2, np.uint8)) > 0
    band = tex & ~inner; js = Q.js_of(F, -16, 16)
    if band.sum() < 3 or len(js) < 3: return np.zeros_like(body)
    fb = Q.gfit(F, tex, js)
    ring = Q.ring_of(F, body); yr, xr = np.nonzero(ring)
    if fb is None or len(xr) < 15: return np.zeros_like(body)
    cx, cy = xs.mean(), ys.mean()
    sec_r = (np.round(np.arctan2(yr - cy, xr - cx) / (np.pi / 4)).astype(int)) % 8
    yb, xb = np.nonzero(band); sec_b = (np.round(np.arctan2(yb - cy, xb - cx) / (np.pi / 4)).astype(int)) % 8
    fall = Q.gfit(F, ring, js); excl = np.zeros_like(body)
    for k in range(8):
        selb = sec_b == k
        if not selb.any(): continue
        m = np.zeros_like(body)
        for kk in (k - 1, k, k + 1):
            sk = sec_r == kk % 8; m[yr[sk], xr[sk]] = True
        fo = Q.gfit(F, m, js) if m.sum() >= 15 else fall
        if fo is None: continue
        bm = np.zeros_like(body); bm[yb[selb], xb[selb]] = True
        py, px, lrb, _ = Q.pix_lr(F, bm, js, fb['v'], fb['zoom'], fb['c'], fb['rad'])
        _, _, lro, _ = Q.pix_lr(F, bm, js, fo['v'], fo['zoom'], fo['c'], fo['rad'])
        own_out = lro + X9['OWNM'] >= lrb
        excl[py[own_out], px[own_out]] = True
    return excl


def _chi(F, js, ys, xs, e):
    """per-pixel chi2 of residual series e (nlag, n) with each pixel's own rhythm gain projected out"""
    s_ = F['S'][js][:, ys, xs]; V = F['V'][js][:, ys, xs]
    w = V / ((F['sig'][js] ** 2)[:, None] + (M.P['REL'] * F['FM'][js][:, ys, xs]) ** 2)
    a = (w * e * s_).sum(0) / ((w * s_ * s_).sum(0) + 1e-6)
    return (w * (e - a * s_) ** 2).sum(0), V.sum(0)


def owned_cont(F, body):
    """OWN=2, edge continuation (T-junction cue, no depth): a body edge pixel whose edge line CONTINUES outside the body (outside
    textured pixels within 12 px, parallel normal, on the same line) and whose motion matches that continuation better than the body's
    own motion belongs to the outside object (an occluder's edge crossing the body, e.g. a table leg in front of a still box); it is no
    part of the body's outline and gives no evidence. The outline may stay open."""
    tex = body & F['tex']; ys, xs = np.nonzero(tex)
    if len(xs) < 8: return np.zeros_like(body)
    js = Q.js_of(F, -16, 16)
    fb = Q.gfit(F, tex, js)
    if fb is None: return np.zeros_like(body)
    inner = cv2.erode(body.astype(np.uint8), np.ones((2 * X9['OWNB'] + 1,) * 2, np.uint8)) > 0
    yb, xb = np.nonzero(tex & ~inner)
    outz = (cv2.dilate(body.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0) & ~body & F['tex']; yo, xo = np.nonzero(outz)
    if len(yb) == 0 or len(yo) < 3: return np.zeros_like(body)
    nxb, nyb = F['nx'][yb, xb], F['ny'][yb, xb]; nxo, nyo = F['nx'][yo, xo], F['ny'][yo, xo]
    dx = xo[None] - xb[:, None]; dy = yo[None] - yb[:, None]
    par = np.abs(nxb[:, None] * nxo[None] + nyb[:, None] * nyo[None]) > 0.9
    near = (dx ** 2 + dy ** 2 <= 144) & (np.abs(nxb[:, None] * dx + nyb[:, None] * dy) <= 1.5) & par
    has = near.sum(1) >= 3
    if not has.any(): return np.zeros_like(body)
    D = F['D'][js]; Vv = F['V'][js]
    ib = np.nonzero(has)[0]; eo = np.zeros((len(js), len(ib)))
    for k, i in enumerate(ib):
        q = np.nonzero(near[i])[0]; sg = np.sign(nxb[i] * nxo[q] + nyb[i] * nyo[q])
        dq = D[:, yo[q], xo[q]] * sg[None]; vq = Vv[:, yo[q], xo[q]]
        eo[:, k] = np.where(vq.sum(1) > 0, (dq * vq).sum(1) / np.maximum(vq.sum(1), 1), np.nan)
    yy, xx = yb[ib], xb[ib]; d = D[:, yy, xx]
    bad = np.isnan(eo); eo = np.where(bad, d, eo)
    tau = F['tau'][js][:, None]
    g = nxb[ib] * fb['v'][0] + nyb[ib] * fb['v'][1] + fb['zoom'] * (nxb[ib] * (xx - fb['c'][0]) + nyb[ib] * (yy - fb['c'][1])) / fb['rad']
    chio, _ = _chi(F, js, yy, xx, d - eo); chib, _ = _chi(F, js, yy, xx, d - g[None] * tau)
    own = (chio + X9['OWNM'] <= chib) & (chio <= X9['OWNR'] * chib) & (~bad).sum(0).astype(bool)
    if X9['OWN'] == 4:
        # t49 rule 3 (who owns a shared line): a line that continues past the body and is STILL along its continuation (the pixel fits
        # 'still' better than the body's motion) is a still object's outline (the body is a fragment of it, cut by an occluder); it stays
        # as evidence against the body's motion. Only lines that slide WITH their outside continuation (an occluder's edge moving over
        # the body) are removed.
        chis, _ = _chi(F, js, yy, xx, d)
        own &= chis > chib
    excl = np.zeros_like(body); excl[yy[own], xx[own]] = True
    return excl


def owned_across(F, body):
    """OWN=3 (t49 rule 3, figure/ground at an edge, no depth): an edge is owned by the surface whose texture moves WITH it; the surface
    behind is covered/uncovered there. A real mover's outline slides over (covers/uncovers) the background across it, so its edge moves
    relative to the outside texture right across the edge. A body boundary pixel whose motion the outside surface's nearby parallel
    edges (OWNG..OWNS px across, outward, not the body's own edge band) explain about as well as the body's own motion (chi_out <= chi_body + OWNA) does not slide over
    that outside surface: the edge is the outside's (an occluder bar's edge in front of a still box) or cannot be told; either way it is
    no evidence of the body's motion. Returns the excluded pixels."""
    tex = body & F['tex']; ys, xs = np.nonzero(tex)
    if len(xs) < 8: return np.zeros_like(body)
    js = Q.js_of(F, -16, 16); fb = Q.gfit(F, tex, js)
    if fb is None: return np.zeros_like(body)
    inner = cv2.erode(body.astype(np.uint8), np.ones((2 * X9['OWNB'] + 1,) * 2, np.uint8)) > 0
    yb, xb = np.nonzero(tex & ~inner); S_ = int(X9['OWNS'])
    # outside texture of ANOTHER edge: >= OWNG px from the body mask (the body's own edge band, cut by the mask, is not 'across')
    dtb = cv2.distanceTransform((~body).astype(np.uint8), cv2.DIST_L2, 3)
    outz = (cv2.dilate(body.astype(np.uint8), np.ones((2 * S_ + 1,) * 2, np.uint8)) > 0) & ~body & F['tex'] & (dtb >= X9['OWNG']); yo, xo = np.nonzero(outz)
    if len(yb) == 0 or len(yo) < 2: return np.zeros_like(body)
    nxb, nyb = F['nx'][yb, xb], F['ny'][yb, xb]
    def inb(y, x):
        y = np.clip(np.round(y).astype(int), 0, body.shape[0] - 1); x = np.clip(np.round(x).astype(int), 0, body.shape[1] - 1); return body[y, x]
    sp = inb(yb + 3 * nyb, xb + 3 * nxb).astype(float); sm = inb(yb - 3 * nyb, xb - 3 * nxb).astype(float)
    sgn = np.where(sp < sm, 1.0, np.where(sm < sp, -1.0, 0.0)); ok0 = sgn != 0   # outward sign of the normal
    onx, ony = nxb * sgn, nyb * sgn
    nxo, nyo = F['nx'][yo, xo], F['ny'][yo, xo]
    dx = xo[None] - xb[:, None]; dy = yo[None] - yb[:, None]
    al = onx[:, None] * dx + ony[:, None] * dy; pe = np.abs(onx[:, None] * dy - ony[:, None] * dx)
    par = np.abs(nxb[:, None] * nxo[None] + nyb[:, None] * nyo[None]) > 0.9
    near = (al >= X9['OWNG']) & (al <= S_) & (pe <= 3) & par & ok0[:, None]
    has = near.sum(1) >= 2
    if not has.any(): return np.zeros_like(body)
    D = F['D'][js]; Vv = F['V'][js]
    ib = np.nonzero(has)[0]; eo = np.zeros((len(js), len(ib)))
    for k, i in enumerate(ib):
        q = np.nonzero(near[i])[0]; sg = np.sign(nxb[i] * nxo[q] + nyb[i] * nyo[q])
        dq = D[:, yo[q], xo[q]] * sg[None]; vq = Vv[:, yo[q], xo[q]]
        eo[:, k] = np.where(vq.sum(1) > 0, (dq * vq).sum(1) / np.maximum(vq.sum(1), 1), np.nan)
    yy, xx = yb[ib], xb[ib]; d = D[:, yy, xx]
    bad = np.isnan(eo); eo = np.where(bad, d, eo)
    tau = F['tau'][js][:, None]
    g = nxb[ib] * fb['v'][0] + nyb[ib] * fb['v'][1] + fb['zoom'] * (nxb[ib] * (xx - fb['c'][0]) + nyb[ib] * (yy - fb['c'][1])) / fb['rad']
    chio, _ = _chi(F, js, yy, xx, d - eo); chib, _ = _chi(F, js, yy, xx, d - g[None] * tau)
    own = (chio <= chib + X9['OWNA']) & ((~bad).sum(0) >= 3)
    if X9['OWNAG']:
        # an occluder edge that slides over the body MUST move itself: a pixel that fits 'still' at least as well as the body's motion is
        # still evidence (a still outline/texture agreeing with its still surroundings) and is never removed (removing it would select
        # for motion)
        chis, _ = _chi(F, js, yy, xx, d)
        own &= chis > chib
    excl = np.zeros_like(body); excl[yy[own], xx[own]] = True
    return excl


def side_test(F, body, f):
    """SIDE=1 (t49 rule 3, the surface grows or shrinks from one side): a body that really moves carries its whole outline along: along
    its relative motion direction u, the leading AND the trailing side move with it (it covers background on one side and uncovers it on
    the other). A still surface behind a moving occluder edge changes only on the occluder's side: one side moves, the opposite side stays
    with the background. Uses all textured boundary px (before ownership). Per side: px better explained by the body's motion than by the
    ring's (by > LR) vs the reverse. Returns 'grow' (one side clearly moves, the opposite side clearly stays: the evidence is an occlusion
    boundary, not a mover), 'ok', or 'unknown' (a side without informative px)."""
    js = Q.js_of(F, -16, 16); rg = Q.ring_of(F, body)
    fr = Q.gfit(F, rg, js) if rg.sum() >= 15 else None
    if f is None or fr is None: return 'unknown'
    dv = np.array(f['v']) - np.array(fr['v'])
    if np.hypot(*dv) < 1e-6: return 'unknown'
    u = dv / np.hypot(*dv)
    inner = cv2.erode(body.astype(np.uint8), np.ones((2 * X9['OWNB'] + 1,) * 2, np.uint8)) > 0
    yb, xb = np.nonzero(body & F['tex'] & ~inner)
    if len(yb) < 2 * X9['SIDEN']: return 'unknown'
    nx, ny = F['nx'][yb, xb], F['ny'][yb, xb]
    def inb(y, x):
        y = np.clip(np.round(y).astype(int), 0, body.shape[0] - 1); x = np.clip(np.round(x).astype(int), 0, body.shape[1] - 1); return body[y, x]
    sp = inb(yb + 3 * ny, xb + 3 * nx).astype(float); sm = inb(yb - 3 * ny, xb - 3 * nx).astype(float)
    sgn = np.where(sp < sm, 1.0, np.where(sm < sp, -1.0, 0.0))
    cu = (nx * u[0] + ny * u[1]) * sgn
    tau = F['tau'][js][:, None]; span = float(np.max(np.abs(F['tau'][js])))
    def gpred(ff, yy, xx, nnx, nny):
        return nnx * ff['v'][0] + nny * ff['v'][1] + ff['zoom'] * (nnx * (xx - ff['c'][0]) + nny * (yy - ff['c'][1])) / ff['rad']
    res = []
    for side in (1, -1):
        sel = (cu * side) > 0.5
        if sel.sum() < X9['SIDEN']: return 'unknown'
        yy, xx, nnx, nny = yb[sel], xb[sel], nx[sel], ny[sel]; d = F['D'][js][:, yy, xx]
        gb = gpred(f, yy, xx, nnx, nny); gr = gpred(fr, yy, xx, nnx, nny) * (0.0 if X9.get('SIDER', 0) else 1.0)
        cb, nv = _chi(F, js, yy, xx, d - gb[None] * tau); cr, _ = _chi(F, js, yy, xx, d - gr[None] * tau)
        sc = np.maximum(np.minimum(cb, cr) / np.maximum(nv - 2, 1), 1.0); lr = (cr - cb) / sc
        inf = (np.abs(gb - gr) * span >= Q.P2['GMIN_INF']) & (nv >= 4)
        nb = int((inf & (lr > Q.P2['LR'])).sum()); nr = int((inf & (lr < -Q.P2['LR'])).sum())
        res.append((nb, nr))
    st = []
    for nb, nr in res:
        st.append('move' if nb >= X9['SIDEN'] and nb > X9['SIDEK'] * nr else 'still' if nr >= X9['SIDEN'] and nr > X9['SIDEK'] * nb else 'unknown')
    return 'grow' if sorted(st) == ['move', 'still'] else 'ok', res


def verify(F, body):
    """ref48.verify with the T49 trajectory test (OWN: edges owned by the outside are removed from the body's evidence first)"""
    F0 = F
    if X9['OWN']:
        ex_ = owned_out(F, body) if X9['OWN'] == 1 else owned_cont(F, body)
        if X9['OWN'] == 3: ex_ = ex_ | owned_across(F, body)
        if ex_.any(): F = dict(F); F['tex'] = F['tex'] & ~ex_
    P2 = Q.P2; out = []; bestf = None
    for (lo, hi) in [(-8, 8), (-16, 16), (-30, 30)]:
        f = Q.body_motion(F, body, lo, hi)
        if f is None: continue
        f['win'] = (lo, hi)
        f['ok'] = bool(f['z'] >= P2['VZ'] and f['g'] >= M.P['D0'] and f['agree'] >= P2['VAGREE'] and f['dirr'] >= M.P['DIRR']
                       and f['grel'] >= max(M.P['D0'], M.P['RFRAC'] * f['g']))
        out.append(f)
        if bestf is None or (f['ok'], f['z']) > (bestf['ok'], bestf['z']): bestf = f
    ok = bestf is not None and bestf['ok']
    if ok and not X9['TRAJ3']:
        fb = Q.body_motion(F, body, -16, -1); fa = Q.body_motion(F, body, 1, 16)
        if fb and fa and fb['z'] >= 3 and fa['z'] >= 3:
            vb = np.array(fb['v'] + [fb['zoom']]); va = np.array(fa['v'] + [fa['zoom']])
            if vb @ va <= 0: ok = False
    vote = dict(w=0, a=0)
    fm = [f for f in out if f['win'] == (-16, 16)]
    if fm:
        f = fm[0]; js = Q.js_of(F, -16, 16)
        _, _, lr, inf = Q.pix_lr(F, body & F['tex'], js, f['v'], f['zoom'], f['c'], f['rad'])
        vote = dict(w=int((inf & (lr > P2['LR'])).sum()), a=int((inf & (lr < -P2['LR'])).sum()))
    nok = sum(f['ok'] for f in out)
    allok = (len(out) == 3 and nok == 3) if not X9['WINOR'] else nok >= X9['WINOR']
    if X9['WINU']:
        # a window that is merely not significant is unknown (not evidence); only a window that is confidently still
        # (body-vs-ring growth + 2 se < D0) speaks against the mover
        cstill = [f for f in out if f['grel'] + 2 * f['gse'] < M.P['D0']]
        if X9['WINU'] >= 2:
            # t49 rule 4: a window where the body clearly moves WITH its ring (significant motion, relative part small) is evidence of
            # background, not unknown
            cstill += [f for f in out if f['z'] >= P2['VZ'] and f['grel'] + 2 * f['gse'] < M.P['RFRAC'] * f['g']]
        allok = nok >= 1 and not cstill
    tj = traj(F, body)
    tjok = (tj is not None and tj['ok']) or (tj is None and R8.X['TNONE'])
    voteok = vote['w'] >= 10 and vote['a'] <= P2['VAG'] * (vote['w'] + vote['a'])
    noring = bool(X9['BORDER'] and (not out or any(f['ring'] is None for f in out)))   # no surrounding background -> no relative motion
    # t49 rule 4 (size scale): errors of the camera-translation model (pose, head sway) make a STATIC surface drift against its background
    # by (pose error / object size) x its own image size, at any depth; a mover's displacement is a sizeable part of its size. The
    # relative displacement over the window must reach SIZEK x the body's equivalent diameter (no depth needed: ratio is depth-free)
    diam = 1.128 * np.sqrt(max(body.sum(), 1)); grmax = max([f['grel'] for f in out] + [tj['g'] if tj else 0.0])
    sizeok = not X9['SIZEK'] or grmax >= X9['SIZEK'] * diam
    sidev = None
    if X9['SIDE'] and ok and allok and tjok and voteok and not noring and sizeok:
        fm16 = [f for f in out if f['win'] == (-16, 16)]
        sidev = side_test(F0, body, fm16[0] if fm16 else None)
        if isinstance(sidev, tuple): sidev = sidev[0]
    sideok = sidev != 'grow'
    strict = ok and allok and tjok and voteok and not noring and sizeok and sideok
    tests = dict(k_size=bool(sizeok), side=sidev, win=bool(ok), allwin=bool(allok), nwin=nok, traj=None if tj is None else bool(tj['ok']), vote=bool(voteok),
                 still=bool(vote['a'] > vote['w'] and vote['a'] >= 10))
    return ok, bestf, out, dict(vote=vote, allok=allok, strict=strict, traj=tj, tests=tests)


def frame_bodies(F):
    lab, edge = Q.zones(F); out = []
    for kind in ('regs', 'cand'):
        for g in F[kind]:
            body, _ = R8.fill_body(F, lab, edge, g['mask'], g['fit'])
            if body is None: continue
            ok, bf, ws, ex = verify(F, body)
            dv = bf['dv'] if bf is not None and 'dv' in bf else np.zeros(3)
            out.append(dict(kind=kind, body=body, ok=ok, strict=ex['strict'], vw=ex['vote']['w'], va=ex['vote']['a'], dv=np.asarray(dv, float),
                            z=bf['z'] if bf else 0.0, area=int(body.sum()), tests=ex['tests']))
    return out, lab, edge


_cf0 = Q.closed_fill


def closed_fill(m):
    """BORDER: the image border is no evidence: fill true holes (padded flood from outside the image, also when the body covers a
    corner) and non-body pockets enclosed by the body and the image border that are small against the body (< BFILL x area)"""
    if not X9['BORDER']: return _cf0(m)
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1: return m > 0
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])); m = lab == k
    nn, lb, st2, _ = cv2.connectedComponentsWithStats((~m).astype(np.uint8), 4)
    out = m.copy(); a = m.sum()
    for i in range(1, nn):
        x, y, w, h, ar = st2[i]
        touch = x == 0 or y == 0 or x + w == W or y + h == H
        if not touch or ar < X9['BFILL'] * a: out |= lb == i
    return out


Q.closed_fill = closed_fill
