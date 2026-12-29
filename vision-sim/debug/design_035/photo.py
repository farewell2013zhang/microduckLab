"""Prediction test (035, analysis by synthesis): for a piece of frame k, how well does each explanation reproduce
its pixels from frame k-1? Replaces the flow-based motion cue (RAFT is used only to PROPOSE translations; the
pixels decide). Every scale is measured per frame on the background far from the object; nothing tuned by hand.

  object (O)   the pixels come from where the object's motion puts them (mask motion, src_O), up to a small own
               deviation of the face (turning, parallax): shift d ~ N(0, SIGMA_DEV) on a 1 px grid, plus DEV_OUT
               of faces moving anywhere (as 'something else')
  floor (S)    the floor texture moves with the camera only (src_S, static world), its brightness scaled by a
               local gain (a shadow, a light) with the chromaticity kept; or (1/2) a reflection moving with the
               object, also gain-scaled
  other (B)    its own translation anywhere in the disc of radius R_f (proposed by its median flow, refined on
               a 1 px grid; uniform prior over the disc)

Per pixel: Gaussian residual (sigma per channel from the background's residual under the static-world prediction),
or (eps, EM on the same background) anything: uniform over 0..255 per channel. Pixel log-likelihoods are summed
and divided by the area of one independent sample of those background residuals (they are spatially correlated:
interpolation, blur), as the flow cue does (A_f).
"""
import math

import cv2
import numpy as np

SHIFT = [(dx, dy) for dy in (-2, -1, 0, 1, 2) for dx in (-2, -1, 0, 1, 2)]


def sample(img, sx, sy):
    """Bilinear sample of img (H x W x 3 float32) at float positions (2-D maps); outside the frame -> NaN."""
    return cv2.remap(img, sx.astype(np.float32), sy.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(np.nan, np.nan, np.nan, np.nan))


def sample_pts(img, sx, sy):
    """The same at n points (1-D arrays) -> n x 3; in blocks of 256 (cv2.remap limits a map side to 32767)."""
    n = len(sx)
    m = -(-n // 256) * 256
    px = np.full(m, -10.0, np.float32)
    py = np.full(m, -10.0, np.float32)
    px[:n], py[:n] = sx, sy
    return sample(img, px.reshape(-1, 256), py.reshape(-1, 256)).reshape(-1, 3)[:n]


def context(cur, prev, bsx, bsy, bgq, independent_area):
    """Frame-level scales from the background far from the object, under the static-world prediction."""
    cur = cur.astype(np.float32)
    prev = prev.astype(np.float32)
    pw = sample(prev, np.where(np.isfinite(bsx), bsx, -10), np.where(np.isfinite(bsy), bsy, -10))
    ok = bgq & np.isfinite(pw).all(2)
    bc, bp = cur[ok].sum(1), pw[ok].sum(1)
    g0 = float(np.median(bc / np.maximum(bp, 1.0)))  # global light change (pulsing worlds)
    r = cur[ok] - g0 * pw[ok]
    sig = 1.4826 * np.median(np.abs(r - np.median(r, 0)), 0) + 0.5  # per channel; + quantisation
    # outlier share by EM (sigma fixed): Gaussian vs uniform over 256^3
    lg = (-0.5 * (r / sig) ** 2 - np.log(sig * math.sqrt(2 * math.pi))).sum(1)
    lu = -3 * math.log(256.0)
    eps = 0.01
    for _ in range(20):
        a = np.log(eps) + lu
        b = np.log(1 - eps) + lg
        eps = float(np.clip(np.mean(np.exp(a - np.logaddexp(a, b))), 1e-4, 0.5))
    res = np.zeros(cur.shape[:2])
    res[ok] = r.sum(1)
    A = float(independent_area(res, ok))
    # PROVISIONAL until measured on seed 300 (photo_calib.py, next step): spread of log local gain (shadow /
    # light on the floor) and of the static-world source position error (camera estimate), px
    return dict(cur=cur, prev=prev, g0=g0, sig=sig.astype(np.float32), eps=eps, A=max(A, 1.0), s_lg=0.5, s_cam=0.5)


def pix_ll(c, p, ctx):
    """Per-pixel log-likelihood of current c given predicted p (n x 3), robust; NaN prediction -> uniform."""
    sig, eps = ctx['sig'], ctx['eps']
    lu = -3 * math.log(256.0)
    lg = (-0.5 * ((c - p) / sig) ** 2 - np.log(sig * math.sqrt(2 * math.pi))).sum(1)
    out = np.logaddexp(math.log(1 - eps) + lg, math.log(eps) + lu)
    return np.where(np.isfinite(out), out, math.log(eps) + lu)


def shifted_ll(ys, xs, srcx, srcy, ctx, gain=None):
    """Summed log-likelihood for each 1 px shift of the source positions; gain None: global gain only,
    'fit': a local gain fitted per shift (returns the Laplace-marginal over log gain, prior N(0, s_lg))."""
    c = ctx['cur'][ys, xs]
    out = []
    for dx, dy in SHIFT:
        p = sample_pts(ctx['prev'], srcx + dx, srcy + dy) * ctx['g0']
        if gain == 'fit':
            okp = np.isfinite(p).all(1)
            num = float((c[okp] * p[okp]).sum())
            den = float((p[okp] ** 2).sum())
            if den > 0 and num > 0:
                g = num / den
                s2 = float(np.mean(ctx['sig'] ** 2))
                var_lg = s2 / den / g ** 2
                lp = -0.5 * (math.log(g) / ctx['s_lg']) ** 2 - math.log(ctx['s_lg'] * math.sqrt(2 * math.pi))
                ll = float(pix_ll(c, p * g, ctx).sum()) / ctx['A'] + lp + 0.5 * math.log(2 * math.pi * var_lg)
            else:
                ll = float(pix_ll(c, p, ctx).sum()) / ctx['A']
        else:
            ll = float(pix_ll(c, p, ctx).sum()) / ctx['A']
        out.append(ll)
    return np.array(out)


def gauss_grid(s):
    w = np.array([-0.5 * (dx * dx + dy * dy) / s ** 2 for dx, dy in SHIFT])
    return w - np.logaddexp.reduce(w)


def photo_ll(ys, xs, srcO, srcS, own, ctx, sigma_dev, dev_out, R_f):
    """Log-likelihoods of the piece's pixels (ys, xs) under O, S, B; srcO / srcS: (x, y) source arrays for those
    pixels; own: (tx, ty) its median flow translation (proposal for B)."""
    disc = math.log(math.pi * R_f ** 2)
    llO = shifted_ll(ys, xs, srcO[0], srcO[1], ctx)
    llB = shifted_ll(ys, xs, xs + own[0], ys + own[1], ctx)
    mB = float(np.logaddexp.reduce(llB)) - disc  # uniform over the disc, each 1 px cell 1 / (pi R_f^2)
    mO = float(np.logaddexp(math.log(1 - dev_out) + np.logaddexp.reduce(llO + gauss_grid(sigma_dev)), math.log(dev_out) + mB))
    llS = shifted_ll(ys, xs, srcS[0], srcS[1], ctx, gain='fit')
    llR = shifted_ll(ys, xs, srcO[0], srcO[1], ctx, gain='fit')
    s_cam = ctx.get('s_cam', 0.5)
    mS = float(np.logaddexp(np.logaddexp.reduce(llS + gauss_grid(s_cam)), np.logaddexp.reduce(llR + gauss_grid(sigma_dev))) - math.log(2))
    return mO, mS, mB, dict(pO=mO, pS=mS, pB=mB, pA=ctx['A'], peps=ctx['eps'])
