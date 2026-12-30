"""t72/lib72.py: T72 object-level edge-motion verification (design 055 §122).
stat_maps2() = lib71.stat_maps (identical maps) that also keeps the static-hypothesis warps of every neighbour (3 depth variants: fitted
inverse depth -db / 0 / +db) and the per-neighbour noise tau.
edge_verify(): the region's OUTLINE is cut into segments (SEGL contour px); colour PROPOSES (a segment is an edge candidate when the
colour across it differs by >= ECK tau over its points jointly); motion KEEPS: the whole segment's normal profile (t = -PT..PT) in frame g
is matched, as one piece, to the static-warped neighbour profile shifted along the normal by d (|d| <= DM), best depth variant per d
(motion-by-matching: segment to segment, 1-D because a tangential shift is unobservable on an edge). Per neighbour: matched if the best
profile distance <= MQ tau (else covered / changed = cannot tell at that lag). Segment verdict: STATIC if every matched lag has
|d| <= STOL, >= 2 lags matched and the longest matched lag >= 8; MOVING if |d| >= MTOL at the longest matched lag of a side, grows with lag
(|d(long)| >= |d(short)| + 1 when both are matched) and d / lag has one sign over the lags with |d| >= 1; else unknown. Contact zone (within
CZ px of another detected object) and the image border band are not tested (unknown is not evidence).
Object verdict: moving if moving outline >= 8 px and >= MVF of the tested outline; static if moving < 8 px, static >= SMIN px and the static
segment normals span >= ANG degrees (an edge parallel to a motion cannot see it; two directions can); else unknown."""
import time, sys
import numpy as np, cv2
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t66')
import common61b as C, bg66 as BG
H, W = C.H, C.W
ST = dict(calls=0, t=0.0, ev_calls=0, ev_t=0.0)
PHO = 0
EP = dict(SEGL=12, SEGMIN=8, PT=4, DM=12, ECK=2.0, MQ=1.5, STOL=1.5, MTOL=2.5, CZ=8, BB=3, SMIN=36, ANG=30.0, MVF=0.3, MINPTS=16, ELAGS=(-16, -8, -4, -2, 2, 4, 8, 16), SFR=0.5, RS=1, RSM=12, RSN=800, RSG=0.9)


def stat_maps2(clip, g, m, excl, past, fut, keepw=False):
    """returns dict(box, sides={-1/1: (testable, static, diff)} (crop maps), mr) or None"""
    t0 = time.time(); ST['calls'] += 1; P_ = BG.BP
    a0 = int(m.sum())
    if a0 < 4: return None
    d = 2 * np.sqrt(a0 / np.pi); ys, xs = np.nonzero(m); R = max(P_['RG'], int(0.6 * d))
    y0, y1, x0, x1 = max(ys.min() - R, 0), min(ys.max() + R + 1, H), max(xs.min() - R, 0), min(xs.max() + R + 1, W)
    hh, ww = y1 - y0, x1 - x0; mr = m[y0:y1, x0:x1]
    Lg = BG.blab(clip, g)[y0:y1, x0:x1]; gr = Lg[..., 0]
    gm = np.hypot(cv2.Sobel(gr, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gr, cv2.CV_32F, 0, 1, ksize=3)) / 8
    exr = np.zeros_like(mr) if excl is None else excl[y0:y1, x0:x1]
    ring = ~(cv2.dilate(mr.astype(np.uint8), np.ones((2 * P_['RIN'] + 1,) * 2, np.uint8)) > 0) & ~exr
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float64); P = np.stack([xx.ravel(), yy.ravel(), np.ones(xx.size)])
    K = C.M.KH; Ki = np.linalg.inv(K)
    nb = [(-1, h) for h in past] + [(1, h) for h in fut]
    if not nb: return None
    geo = {}
    for s, h in nb:
        Rr, t = clip.rel(g, h); geo[h] = (K @ Rr @ Ki @ P, (K @ t)[:, None])
    rhos = np.linspace(0, P_['RHOMAX'], P_['NRHO'])
    def sample(h, rho):
        A, b = geo[h]; q = A + rho * b
        qx = (q[0] / q[2]).reshape(hh, ww).astype(np.float32); qy = (q[1] / q[2]).reshape(hh, ww).astype(np.float32)
        return cv2.remap(BG.blab(clip, h), qx, qy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    rt = ring & (gm >= P_['TEXR']); rhofit = None
    if rt.sum() >= 15:
        cost = np.zeros((len(rhos), hh, ww), np.float32)
        for i, rho in enumerate(rhos):
            for s, h in nb: cost[i] += np.sqrt(((sample(h, rho) - Lg) ** 2).sum(-1))
        best = np.argmin(cost, 0); cmin = cost.min(0); cmax = cost.max(0); sel = rt & (cmin < 0.8 * cmax)
        if sel.sum() >= 15:
            Y, X = np.nonzero(sel); z = rhos[best[sel]]; Am = np.stack([np.ones(len(X)), X / ww, Y / hh], 1); wgt = np.ones(len(X))
            for _ in range(3):
                c, *_ = np.linalg.lstsq(Am * wgt[:, None], z * wgt, rcond=None); r_ = np.abs(Am @ c - z); sc = max(np.median(r_) * 1.5, 0.2)
                wgt = 1.0 / np.maximum(1.0, r_ / sc)
            Yg, Xg = np.mgrid[0:hh, 0:ww]; rhofit = np.clip(c[0] + c[1] * Xg / ww + c[2] * Yg / hh, 0, P_['RHOMAX']).astype(np.float32)
    if rhofit is None: rhofit = np.full((hh, ww), np.median(rhos), np.float32)
    per = {}; WK = {}; TAUS = {}
    for s, h in nb:
        Dm = np.full((hh, ww), np.inf, np.float32); ib = None; db = np.maximum(P_['DRB'] * rhofit, P_['DR0'])
        off = np.zeros(3, np.float32)
        if PHO:
            # photometric offset (exposure / lighting drift between the frames): median Lab difference on the ring, central depth
            A, b = geo[h]; q = A + rhofit.ravel()[None] * b
            S0 = cv2.remap(BG.blab(clip, h), (q[0] / q[2]).reshape(hh, ww).astype(np.float32), (q[1] / q[2]).reshape(hh, ww).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            if ring.sum() >= 30: off = np.median((Lg - S0)[ring], 0).astype(np.float32)
        for k in (-1, 0, 1):
            rho = np.clip(rhofit + k * db, 0, None); A, b = geo[h]; q = A + rho.ravel()[None] * b
            qx0 = (q[0] / q[2]).reshape(hh, ww).astype(np.float32); qy0 = (q[1] / q[2]).reshape(hh, ww).astype(np.float32)
            if ib is None: ib = (qx0 >= 0) & (qx0 <= W - 1) & (qy0 >= 0) & (qy0 <= H - 1)
            if keepw: WK.setdefault(h, []).append(cv2.remap(BG.blab(clip, h), qx0, qy0, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    S_ = cv2.remap(BG.blab(clip, h), qx0 + dx, qy0 + dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                    Dm = np.minimum(Dm, np.sqrt(((S_ + off - Lg) ** 2).sum(-1)))
        rv = Dm[ring & ib]
        tau = max(P_['TAU0'], P_['TK'] * float(np.median(rv))) if len(rv) >= 10 else np.inf
        per[h] = (s, ib & np.isfinite(tau), Dm < tau, Dm > P_['TH2'] * tau); TAUS[h] = (tau, ib)
    sides = {}
    for s in (-1, 1):
        hs = [h for h, q in per.items() if q[0] == s]
        if not hs: continue
        tst = np.zeros((hh, ww), bool); sta = np.ones((hh, ww), bool); dif = np.ones((hh, ww), bool)
        for h in hs:
            _, ib, S_, D_ = per[h]; tst |= ib; sta &= S_ | ~ib; dif &= D_ | ~ib
        sides[s] = (tst, sta & tst, dif & tst, max(abs(h - g) for h in hs))
    ST['t'] += time.time() - t0
    return dict(box=(y0, y1, x0, x1), sides=sides, mr=mr, lg=Lg, wk=WK, taus=TAUS, exr=exr, geo=geo, rhofit=rhofit, clip=clip, g=g)


def resid_shift(R, h):
    """T72 A2: common residual image shift (ego-motion / pose error not absorbed by the static projection with the fitted ring depth) of
    frame h vs g, measured on textured background (ring) px outside every detected object: 2-D shift (ex, ey) added to the projected
    positions in h minimising the median Lab distance; kept only if it improves the zero-shift cost by >= 1 - RSG; cached per (R, h)."""
    ck = R.setdefault('rsc', {})
    if h in ck: return ck[h]
    pts = _rs_pts(R)
    if pts is None: ck[h] = (0.0, 0.0); return ck[h]
    gx, gy, Lp, rr = pts
    K = C.M.KH; Ki = np.linalg.inv(K); Rr, tt = R['clip'].rel(R['g'], h); A = K @ Rr @ Ki; bv = K @ tt
    q = A @ np.stack([gx, gy, np.ones_like(gx)]) + rr[None] * bv[:, None]; qx = (q[0] / q[2]).astype(np.float32); qy = (q[1] / q[2]).astype(np.float32)
    ok = (qx >= EP['RSM']) & (qx <= W - 1 - EP['RSM']) & (qy >= EP['RSM']) & (qy <= H - 1 - EP['RSM'])
    if ok.sum() < 30: ck[h] = (0.0, 0.0); return ck[h]
    qx, qy, Lq = qx[ok], qy[ok], Lp[ok]; img = BG.blab(R['clip'], h)
    def c(ex, ey):
        S_ = cv2.remap(img, (qx + ex)[None], (qy + ey)[None], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[0]
        return float(np.median(np.sqrt(((S_ - Lq) ** 2).sum(-1))))
    M = EP['RSM']; best = (c(0, 0), 0.0, 0.0); c0 = best[0]
    for ey in range(-M, M + 1, 2):
        for ex in range(-M, M + 1, 2):
            v = c(ex, ey)
            if v < best[0]: best = (v, float(ex), float(ey))
    for st in (1, 0.5, 0.25):
        b0 = best
        for dy in (-st, 0, st):
            for dx in (-st, 0, st):
                v = c(b0[1] + dx, b0[2] + dy)
                if v < best[0]: best = (v, b0[1] + dx, b0[2] + dy)
    ck[h] = (best[1], best[2]) if best[0] < EP['RSG'] * c0 else (0.0, 0.0)
    return ck[h]


def _rs_pts(R):
    if 'rsp' in R: return R['rsp']
    P_ = BG.BP; mr = R['mr']; Lg = R['lg']; y0, y1, x0, x1 = R['box']; gr = Lg[..., 0]
    gm = np.hypot(cv2.Sobel(gr, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gr, cv2.CV_32F, 0, 1, ksize=3)) / 8
    ring = ~(cv2.dilate(mr.astype(np.uint8), np.ones((2 * P_['RIN'] + 1,) * 2, np.uint8)) > 0) & ~(cv2.dilate(R['exr'].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
    sel = ring & (gm >= P_['TEXR'])
    Y, X = np.nonzero(sel)
    if len(X) < 30: R['rsp'] = None; return None
    if len(X) > EP['RSN']:
        ii = np.random.RandomState(0).choice(len(X), EP['RSN'], replace=False); Y, X = Y[ii], X[ii]
    R['rsp'] = ((X + x0).astype(np.float64), (Y + y0).astype(np.float64), Lg[Y, X].astype(np.float32), R['rhofit'][Y, X].astype(np.float64))
    return R['rsp']


def _contour_pts(mr):
    cs, _ = cv2.findContours(mr.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = []
    for c in cs:
        p = c[:, 0, :].astype(np.float32)
        if len(p) < EP['MINPTS']: continue
        n = len(p); a = p[(np.arange(n) + 3) % n]; b = p[(np.arange(n) - 3) % n]; t = a - b
        t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-6); nr = np.stack([-t[:, 1], t[:, 0]], 1)
        # outward normal: the point 2 px along +n must be outside the mask
        q = np.round(p + 2 * nr).astype(int); q[:, 0] = np.clip(q[:, 0], 0, mr.shape[1] - 1); q[:, 1] = np.clip(q[:, 1], 0, mr.shape[0] - 1)
        flip = mr[q[:, 1], q[:, 0]]; nr[flip] *= -1
        out.append((p, nr))
    return out


def _prof(img, p, nr, ts):
    """bilinear Lab samples at p + t n, (npts, nt, 3)"""
    X = (p[:, 0:1] + ts[None] * nr[:, 0:1]).astype(np.float32); Y = (p[:, 1:2] + ts[None] * nr[:, 1:2]).astype(np.float32)
    return cv2.remap(img, X, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def edge_verify(R, g, dbg=False):
    """R = stat_maps2(..., keepw=True). Returns dict(verdict, mov, sta, unk, ncand, ang, segs[(i0, n, kind, [(lag, d)], contrast)])"""
    t0 = time.time(); ST['ev_calls'] += 1
    tz = [v[0] for v in R['taus'].values() if np.isfinite(v[0])]
    R['taug'] = float(np.median(tz)) if tz else np.inf
    y0, y1, x0, x1 = R['box']; mr = R['mr']; Lg = R['lg']; hh, ww = mr.shape
    exr = R['exr']; cz = cv2.dilate((exr & ~mr).astype(np.uint8), np.ones((2 * EP['CZ'] + 1,) * 2, np.uint8)) > 0   # contact = other objects OUTSIDE this mask
    bb = EP['BB']; PT = EP['PT']; ts = np.arange(-PT, PT + 1, dtype=np.float32); DM = EP['DM']
    K = C.M.KH; Ki = np.linalg.inv(K)
    nbs = [g + l for l in EP['ELAGS'] if 0 <= g + l < R['clip'].n]
    segs = []; mov = sta = unk = 0; ncand = 0; angs = []
    for p, nr in _contour_pts(mr):
        gx = p[:, 0] + x0; gy = p[:, 1] + y0
        ok = (gx >= bb) & (gx <= W - 1 - bb) & (gy >= bb) & (gy <= H - 1 - bb)
        pi = np.round(p).astype(int); ok &= ~cz[np.clip(pi[:, 1], 0, hh - 1), np.clip(pi[:, 0], 0, ww - 1)]
        Pg = _prof(Lg, p, nr, ts)
        con = np.linalg.norm(Pg[:, PT + 1:PT + 4].mean(1) - Pg[:, PT - 3:PT].mean(1), axis=1)
        n = len(p); L = EP['SEGL']
        # profiles of every neighbour for every shift d (whole contour at once): sample positions p + (t + d) n in g (full-frame
        # coords) projected into h under the static hypothesis (rotation + parallax with the fitted inverse depth at the contour point)
        dd = np.arange(-DM, DM + 1, dtype=np.float32)
        pi_ = (np.clip(np.round(p[:, 1]).astype(int), 0, hh - 1) * ww + np.clip(np.round(p[:, 0]).astype(int), 0, ww - 1))
        rr = R['rhofit'].ravel()[pi_].astype(np.float64)
        sx = (gx[:, None, None] + (ts[None, None, :] + dd[None, :, None]) * nr[:, 0:1, None]).ravel()
        sy = (gy[:, None, None] + (ts[None, None, :] + dd[None, :, None]) * nr[:, 1:2, None]).ravel()
        rs = np.repeat(rr, len(dd) * len(ts)); Ph0 = np.stack([sx, sy, np.ones_like(sx)])
        cost = {}; Jn = {}; taug = R['taug']
        for h in nbs:
            Rr, tt = R['clip'].rel(g, h); A = K @ Rr @ Ki; bv = (K @ tt)
            q = A @ Ph0 + rs[None] * bv[:, None]; qx = (q[0] / q[2]); qy = (q[1] / q[2])
            inv = ((qx >= 0) & (qx <= W - 1) & (qy >= 0) & (qy <= H - 1)).reshape(n, len(dd), len(ts)).all(2).all(1)
            Ph = cv2.remap(BG.blab(R['clip'], h), qx.astype(np.float32).reshape(n, -1), qy.astype(np.float32).reshape(n, -1), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            Ph = Ph.reshape(n, len(dd), len(ts), 3)
            cost[h] = (np.sqrt(((Ph - Pg[:, None]) ** 2).sum(-1).mean(-1)), taug, inv)
            p0 = np.stack([gx, gy, np.ones(n)]); q0 = A @ p0 + rr[None] * bv[:, None]; q1 = A @ p0 + (rr + 0.1)[None] * bv[:, None]
            Jn[h] = (((q1[:2] / q1[2] - q0[:2] / q0[2]).T / 0.1) * nr).sum(1)
        for i0 in range(0, n, L):
            idx = np.arange(i0, min(i0 + L, n)); idx = idx[ok[idx]]
            if len(idx) < EP['SEGMIN']: unk += len(idx); continue
            # colour proposes: jointly over the segment (median contrast) vs the local noise
            taum = R['taug']
            cmed = float(np.median(con[idx]))
            if not np.isfinite(taum) or cmed < EP['ECK'] * taum: unk += len(idx); segs.append([i0, len(idx), 'nocol', [], round(cmed, 1), nr[idx].mean(0), p[idx] + [x0, y0]]); continue
            ncand += len(idx); ms = []
            for h in nbs:
                if h not in cost: continue
                bc, tau, inv = cost[h]; jj = idx[inv[idx]]
                if len(jj) < EP['SEGMIN']: continue
                cs = np.median(bc[jj], 0); k = int(np.argmin(cs))
                if cs[k] > EP['MQ'] * tau: continue
                d = float(dd[k])
                if 0 < k < len(dd) - 1:
                    a_, b_, c_ = cs[k - 1], cs[k], cs[k + 1]; den = a_ - 2 * b_ + c_
                    if den > 1e-6: d += float(np.clip(0.5 * (a_ - c_) / den, -0.5, 0.5))
                rsn = 0.0
                if EP['RS']:
                    rsx, rsy = resid_shift(R, h); nm_ = nr[jj].mean(0); rsn = float(rsx * nm_[0] + rsy * nm_[1])
                ms.append((h - g, round(d, 2), float(np.median(Jn[h][jj])), rsn))
            segs.append([i0, len(idx), 'cand', ms, round(cmed, 1), nr[idx].mean(0), p[idx] + [x0, y0]])
    # one inverse-depth offset for the whole outline (its own static parallax; the ring fit can be another surface): robust LS of
    # d = J * drho over the matched (segment, lag) pairs, drho limited to a valid inverse depth. T72 A2 (RS=1): the verdict is computed
    # under two static hypotheses, raw (d) and ego-residual corrected (d - rs.n, the background's own common shift along the segment
    # normal); a segment is static if either hypothesis explains it as static, moving only if it moves under both.
    def fit(pr):
        drho = 0.0
        if len(pr) >= 2:
            dv = np.array([x[0] for x in pr]); Jv = np.array([x[1] for x in pr]); w = np.ones(len(dv))
            if (np.abs(Jv) > 0.3).sum() >= 2:
                for _ in range(4):
                    drho = float((w * Jv * dv).sum() / max((w * Jv * Jv).sum(), 1e-6)); r_ = np.abs(dv - Jv * drho)
                    w = 1.0 / np.maximum(1.0, r_ / 1.0)
                rmed = float(np.median(R['rhofit'])); drho = float(np.clip(drho, -rmed, BG.BP['RHOMAX'] - rmed))
        return drho
    def kindof(ms):
        if len(ms) >= 2 and all(abs(d) <= EP['STOL'] for _, d in ms) and max(abs(l) for l, _ in ms) >= 8: return 'static'
        two, one_ = False, []
        for sd in (-1, 1):
            q = sorted([(abs(l), d) for l, d in ms if np.sign(l) == sd])
            if len(q) >= 2:
                (ls, ds), (ll, dl) = q[0], q[-1]
                if abs(dl) >= EP['MTOL'] and abs(dl - ll / ls * ds) <= max(1.5, 0.5 * abs(dl)) and abs(dl) >= abs(ds) + 1: two = True
            elif len(q) == 1 and abs(q[0][1]) >= EP['MTOL']: one_.append(sd)
        mvs = two or len(one_) == 2
        sgn = set(np.sign(d * l) for l, d in ms if abs(d) >= 1)
        one = any(max([(abs(l), abs(d)) for l, d in ms if np.sign(l) == sd] or [(0, 0)])[0] >= 8 and
                  max([(abs(l), abs(d)) for l, d in ms if np.sign(l) == sd])[1] <= EP['STOL'] for sd in (-1, 1))
        return 'moving' if (mvs and len(sgn) == 1 and not one) else 'unk'
    cs_ = [sg for sg in segs if sg[2] == 'cand']
    drho = fit([(d, J) for sg in cs_ for (_, d, J, _r) in sg[3]])
    drho2 = fit([(d - r, J) for sg in cs_ for (_, d, J, r) in sg[3]]) if EP['RS'] else drho
    for sg in segs:
        if sg[2] != 'cand': continue
        raw = sg[3]; ms = [(l, round(d - J * drho, 2)) for l, d, J, _r in raw]; nidx = sg[1]
        kind = kindof(ms)
        if EP['RS']:
            ms2 = [(l, round(d - r - J * drho2, 2)) for l, d, J, r in raw]; k2 = kindof(ms2)
            if k2 == 'static' or kind == 'static': kind = 'static'
            elif not (kind == 'moving' and k2 == 'moving'): kind = 'unk'
            sg.append(ms2)
        sg[3] = ms
        sg[2] = kind
        if kind == 'static':
            sta += nidx; nm = sg[5]; angs.append(np.degrees(np.arctan2(nm[1], nm[0])) % 180)
        elif kind == 'moving': mov += nidx
        else: unk += nidx
    span = 0.0
    for a in angs:
        for b in angs:
            df = abs(a - b) % 180; span = max(span, min(df, 180 - df))
    tested = mov + sta
    if mov >= 20 and mov >= EP['MVF'] * max(tested, 1): v = 'moving'
    elif mov < 8 and sta >= EP['SMIN'] and span >= EP['ANG'] and sta >= EP['SFR'] * max(ncand, 1): v = 'static'
    else: v = 'unknown'
    ST['ev_t'] += time.time() - t0
    out = dict(verdict=v, mov=int(mov), sta=int(sta), unk=int(unk), ncand=int(ncand), ang=round(float(span), 1), drho=round(drho, 3), rs={int(k - g): [round(a, 2) for a in v_] for k, v_ in R.get('rsc', {}).items()})
    if dbg: out['segs'] = segs; out['contours'] = _contour_pts(mr)
    return out
