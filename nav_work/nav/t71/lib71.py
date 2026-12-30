"""t71/lib71.py: T71 one-object rule at the DETECTOR output (design 055 §121).
stat_maps(): per-pixel static-background test of a region against each neighbour frame separately (bg66 model: camera rotation + epipolar
parallax with one affine inverse depth fitted on the textured ring, +-band and +-1 px pose tolerance, same-surface noise tau from the ring).
Per neighbour: S = static-consistent (< tau), D = clearly different (> TH2 tau), I = in view. Side maps: static on a side = S at every
in-view neighbour of that side (and in view at >= 1); different on a side = D at every in-view neighbour; testable = in view at >= 1.
Untestable px (out of view at every neighbour of the side) are UNKNOWN: they count neither as static nor as moving."""
import time, sys
import numpy as np, cv2
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t66')
import common61b as C, bg66 as BG
H, W = C.H, C.W
ST = dict(calls=0, t=0.0)
PHO = 0


def side_lags(clip, g, lags, lo=0, hi=None):
    hi = clip.n - 1 if hi is None else hi
    past = [g - L for L in lags if g - L >= lo]; fut = [g + L for L in lags if g + L <= hi]
    if not past and g - lo >= 4: past = [lo]
    if not fut and hi - g >= 4: fut = [hi]
    return past, fut


def stat_maps(clip, g, m, excl, past, fut):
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
    per = {}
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
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    S_ = cv2.remap(BG.blab(clip, h), qx0 + dx, qy0 + dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                    Dm = np.minimum(Dm, np.sqrt(((S_ + off - Lg) ** 2).sum(-1)))
        rv = Dm[ring & ib]
        tau = max(P_['TAU0'], P_['TK'] * float(np.median(rv))) if len(rv) >= 10 else np.inf
        per[h] = (s, ib & np.isfinite(tau), Dm < tau, Dm > P_['TH2'] * tau)
    sides = {}
    for s in (-1, 1):
        hs = [h for h, q in per.items() if q[0] == s]
        if not hs: continue
        tst = np.zeros((hh, ww), bool); sta = np.ones((hh, ww), bool); dif = np.ones((hh, ww), bool)
        for h in hs:
            _, ib, S_, D_ = per[h]; tst |= ib; sta &= S_ | ~ib; dif &= D_ | ~ib
        sides[s] = (tst, sta & tst, dif & tst, max(abs(h - g) for h in hs))
    ST['t'] += time.time() - t0
    return dict(box=(y0, y1, x0, x1), sides=sides, mr=mr, lg=Lg)


def frac(sides, sel):
    """per side (testable fraction, static fraction of testable, different fraction of testable) of the crop selection sel"""
    out = {}
    n = max(int(sel.sum()), 1)
    for s, (tst, sta, dif, L) in sides.items():
        nt = int((tst & sel).sum())
        out[s] = (nt / n, (sta & sel).sum() / max(nt, 1), (dif & sel).sum() / max(nt, 1), L)
    return out
