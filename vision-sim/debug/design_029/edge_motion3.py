"""Edge motion, third version: the reviewer's implementable variant (logs/iteration_029_edge_motion_review.md,
analysis script /tmp/rv029em/edges2.py 'IMPLEMENTABLE'), made into the detector's module.

  coarse match  edge_motion.edge_motion: nearest same-polarity derivative peak in t-1 to where the
                background's rotation puts the edge (known weakness: on textured floors a moving
                silhouette's nearest peak is often a texture seam - fixed in the next step, not here)
  sub-pixel     both frames: centroid of the derivative lobe around the edge (0.25 px samples within
                2.5 px; the lobe ends where the derivative falls below a quarter of its peak, so a
                neighbouring edge does not enter)
  not seen      either end of the edge's possible places in t-1 (any distance 0.1 m .. infinity) lies
                outside the previous frame
  error         per-edge localisation from the slopes, plus model error measured as the robust RMS
                about zero of the refined delta on edges whose distance does not matter

  python debug/design_029/edge_motion3.py world:frame [...]
"""

import math
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(ROOT / 'debug/design_027a4'))
import edge_motion as EM  # noqa: E402
import object_check_v1 as V1  # noqa: E402
import object_check_v5 as V5  # noqa: E402
from scipy_free import norm_cdf  # noqa: E402
from sensors import Inputs  # noqa: E402

H_, W_ = 360, 640
LOBE = 0.25  # the derivative lobe ends below this share of its peak (method choice of the centroid)
MATCH = 'appearance' if '--nearest' not in sys.argv else 'nearest'


def deriv_profiles(g, qx, qy, n, reach, step):
    offs = np.arange(-reach, reach + step / 2, step, dtype=np.float32)
    sx = (qx[:, None] + offs[None] * n[:, 0:1]).astype(np.float32)
    sy = (qy[:, None] + offs[None] * n[:, 1:2]).astype(np.float32)
    prof = np.concatenate([cv2.remap(g, sx[i:i + 20000], sy[i:i + 20000], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                                     borderValue=np.nan) for i in range(0, max(len(sx), 1), 20000)], 0) if len(sx) else np.zeros((0, len(offs)))
    return np.diff(prof, axis=1) / step, (offs[1:] + offs[:-1]) / 2


def lobe_centroid(der, mid, half=2.0):
    out = np.full(len(der), np.nan)
    D = np.nan_to_num(der, nan=0.0)
    win = np.nonzero(np.abs(mid) <= half)[0]
    for i in range(len(D)):
        j = win[np.argmax(D[i, win])]
        pk = D[i, j]
        if pk <= 0:
            continue
        a = j
        while a > 0 and D[i, a - 1] > LOBE * pk and D[i, a - 1] <= D[i, a] + LOBE * pk:
            a -= 1
        b = j
        while b < len(mid) - 1 and D[i, b + 1] > LOBE * pk and D[i, b + 1] <= D[i, b] + LOBE * pk:
            b += 1
        w = D[i, a:b + 1] - LOBE * pk
        out[i] = (w * mid[a:b + 1]).sum() / max(w.sum(), 1e-9)
    return out


SIDE = 4.0  # px of profile each side used to compare appearance (patch scale, declared)
ALIGN = 0.5  # px: alignment error allowed when comparing profiles (localisation scale; measured 0.2-0.5)


def appearance_match(g0, g1, xs, ys, n, qx, qy, a_n, sigma, reach, floor_pos, sig_floor, off_t):
    """Choose among the same-polarity peaks along the normal in t-1 by prior x appearance:
    prior: still (the edge lies in its still interval) or moving (anywhere in the reach), 1/2 each;
    appearance: the profile on each side, beyond the 1 px edge blend, out to SIDE px, compared with frame
    t's (one gain per side for light); both sides kept their look, or only one did and the other is
    unrelated (it was covered or uncovered: grey levels uniform), 1/3 each. Returns the coarse delta
    (nan when no peak)."""
    step = 0.5
    offs = np.arange(-reach - SIDE, reach + SIDE + step / 2, step, dtype=np.float32)
    p0 = np.concatenate([cv2.remap(g0, (qx[i:i + 20000, None] + offs[None] * n[i:i + 20000, 0:1]).astype(np.float32),
                                   (qy[i:i + 20000, None] + offs[None] * n[i:i + 20000, 1:2]).astype(np.float32), cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan) for i in range(0, len(xs), 20000)], 0)
    d0 = np.diff(p0, axis=1) / step
    mid = (offs[1:] + offs[:-1]) / 2
    sides = np.concatenate([np.arange(-SIDE, -1 + 1e-6, step), np.arange(1, SIDE + 1e-6, step)]).astype(np.float32)
    # frame t's profile centred on the edge's sub-pixel position (not the pixel centre: half a pixel of
    # misalignment on a fine texture would decide the match)
    ex, ey = xs + np.nan_to_num(off_t) * n[:, 0], ys + np.nan_to_num(off_t) * n[:, 1]
    pt = cv2.remap(g1, (ex[:, None] + sides[None] * n[:, 0:1]).astype(np.float32), (ey[:, None] + sides[None] * n[:, 1:2]).astype(np.float32),
                   cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan)
    # per sample, alignment error (ALIGN px, the localisation scale) times the local slope adds variance
    slope_t = np.abs(np.gradient(pt, step, axis=1))
    neg, pos = sides < 0, sides > 0
    sig_g = sigma / math.sqrt(3)
    var = 2 * sig_g ** 2
    per = 1.0 / step  # samples per independent pixel along the line
    norm = 0.5 * math.log(2 * math.pi * var)
    l_un = -(neg.sum() / per) * math.log(256.0)
    noise_d = sig_g * math.sqrt(2) / step
    peak = (d0[:, 1:-1] > d0[:, :-2]) & (d0[:, 1:-1] >= d0[:, 2:]) & (d0[:, 1:-1] > 3.29 * noise_d)
    inner = np.abs(mid[1:-1]) <= reach
    out = np.full(len(xs), np.nan)
    for i in range(len(xs)):
        if not np.isfinite(pt[i]).all():
            continue
        cand = np.nonzero(peak[i] & inner)[0] + 1
        lo, hi = min(0, a_n[i] * EM.RHO_MAX), max(0, a_n[i] * EM.RHO_MAX)
        span = max(hi - lo, 1.0)
        best = None
        for j in cand:
            # sub-sample peak position (Gaussian interpolation of the derivative)
            y0_, y1_, y2_ = d0[i, j - 1], d0[i, j], d0[i, j + 1]
            frac = 0.0
            if y0_ > 0 and y1_ > 0 and y2_ > 0:
                den = math.log(y0_) - 2 * math.log(y1_) + math.log(y2_)
                if abs(den) > 1e-9:
                    frac = float(np.clip(0.5 * (math.log(y0_) - math.log(y2_)) / den, -0.5, 0.5))
            c = mid[j] + frac * step
            prof = np.interp(c + sides, offs, p0[i])
            if not np.isfinite(prof).all():
                continue
            ll = []
            for sel in (neg, pos):
                a_, b_ = pt[i][sel], prof[sel]
                gain = float((a_ * b_).sum() / max((b_ * b_).sum(), 1e-6))
                v_ = var + (slope_t[i][sel] * ALIGN) ** 2
                ll.append(-float(((a_ - gain * b_) ** 2 / (2 * v_)).sum()) / per - float((0.5 * np.log(2 * math.pi * v_)).sum()) / per)
            app = float(np.logaddexp.reduce([ll[0] + ll[1], ll[0] + l_un, ll[1] + l_un])) - math.log(3)
            # prior over where the edge was: on the floor (its depth known from the floor plane), still at
            # some other distance (anywhere in the still interval), or moving (anywhere in the reach);
            # one third each
            dens = (1 / 3) / (2 * reach) + ((1 / 3) / span if lo - 1 <= c <= hi + 1 else 0.0)
            if np.isfinite(floor_pos[i]):
                dens += (1 / 3) * math.exp(-0.5 * ((c - floor_pos[i]) / sig_floor[i]) ** 2) / (math.sqrt(2 * math.pi) * sig_floor[i])
            prior = math.log(dens)
            score = app + prior
            if best is None or score > best[0]:
                best = (score, c)
        if best is not None:
            out[i] = best[1]
    return out


def edge_motion(fr, d, k, reach=40):
    em = EM.edge_motion(fr, d, k, reach)
    xs, ys, n, a_n = em['xs'], em['ys'], em['n'], em['a_n']
    g1 = np.asarray(d['noisy'][k], np.float32).mean(2)
    g0 = np.asarray(d['noisy'][k - 1], np.float32).mean(2)
    s0x, s0y, _, _ = EM.static_family(fr, d, k)
    qx, qy = s0x[ys, xs], s0y[ys, xs]
    # where a still edge on the floor would be, relative to s(0): the floor plane's prediction (camera
    # fitted on the images); NaN where the pixel's ray does not meet the floor in front
    K = d['K']
    P, R = V5.camera(fr.world, k)
    x_, y_ = (xs - K[0, 2]) / K[0, 0], (ys - K[1, 2]) / K[1, 1]
    ray = np.stack([x_, -y_, -np.ones_like(x_)], -1) @ R.T
    with np.errstate(divide='ignore', invalid='ignore'):
        tt = (0.0 - P[2]) / ray[:, 2]
    hits = tt > 0
    floor_pos = np.where(hits, (fr.bsx[ys, xs] - qx) * n[:, 0] + (fr.bsy[ys, xs] - qy) * n[:, 1], np.nan)
    # the floor plane is known to the kinematic offset (5 mm in height, 0.5 deg in tilt: a few per cent of
    # the floor parallax), plus the localisation error measured below (first pass: 0.5 px declared)
    sig_floor0 = np.sqrt(0.5 ** 2 + (0.03 * np.abs(np.nan_to_num(floor_pos))) ** 2)
    der_t0, mid_t0 = deriv_profiles(g1, xs.astype(np.float32), ys.astype(np.float32), n, 2.5, 0.25)
    off_t0 = lobe_centroid(der_t0, mid_t0)
    delta = appearance_match(g0, g1, xs.astype(np.float32), ys.astype(np.float32), n, qx, qy, a_n, fr.sigma, reach,
                             floor_pos, sig_floor0, off_t0) if MATCH == 'appearance' else em['delta']
    # sub-pixel in t (around the Canny pixel) and in t-1 (around the coarse match)
    der_t, mid_t = deriv_profiles(g1, xs.astype(np.float32), ys.astype(np.float32), n, 2.5, 0.25)
    off_t = lobe_centroid(der_t, mid_t)
    dfin = np.where(np.isfinite(delta), delta, 0.0)
    der_0, mid_0 = deriv_profiles(g0, (qx + dfin * n[:, 0]).astype(np.float32), (qy + dfin * n[:, 1]).astype(np.float32), n, 2.5, 0.25)
    off_0 = lobe_centroid(der_0, mid_0)
    xi = np.where(np.isfinite(delta), dfin + off_0 - off_t, np.nan)
    # not seen: either end of the still segment outside the previous frame
    e1x, e1y = qx + a_n * EM.RHO_MAX * n[:, 0], qy + a_n * EM.RHO_MAX * n[:, 1]
    inim = lambda x, y: (x > 2) & (x < W_ - 3) & (y > 2) & (y < H_ - 3)
    not_seen = ~(inim(qx, qy) & inim(e1x, e1y))
    # error: slopes + model error (robust RMS about zero on distance-insensitive edges)
    di = np.isfinite(xi) & (np.abs(a_n) * EM.RHO_MAX < 0.5) & ~not_seen
    s_meas = float(np.sqrt(np.nanmedian(xi[di] ** 2) / 0.455)) if di.sum() > 20 else 0.5  # 0.5 px declared if unmeasurable
    sig_pix = np.sqrt(np.maximum(em['sig_pos'] ** 2 - em['s_model'] ** 2, 0.0))
    sig = np.sqrt(sig_pix ** 2 + s_meas ** 2)
    lo, hi = np.minimum(0, a_n * EM.RHO_MAX), np.maximum(0, a_n * EM.RHO_MAX)
    span = np.maximum(np.abs(a_n) * EM.RHO_MAX, 1e-6)
    p_int = (norm_cdf((hi - xi) / sig) - norm_cdf((lo - xi) / sig)) / span
    p_int = np.where(np.abs(a_n) * EM.RHO_MAX < sig, np.exp(-0.5 * (xi / sig) ** 2) / (math.sqrt(2 * math.pi) * sig), p_int)
    sf = np.sqrt(sig ** 2 + (0.03 * np.abs(np.nan_to_num(floor_pos))) ** 2)
    p_floor = np.where(np.isfinite(floor_pos), np.exp(-0.5 * ((xi - np.nan_to_num(floor_pos)) / sf) ** 2) / (math.sqrt(2 * math.pi) * sf), 0.0)
    # priors 1/3 each: moving, still on the floor, still at another distance
    p_still = (p_int + p_floor) / 3
    p_move = (1 / 3) / (2 * reach)
    llr = np.where(np.isfinite(xi), np.log(p_move) - np.log(np.maximum(p_still, 1e-300)), np.nan)
    state = np.where(not_seen, 'not seen', np.where(~np.isfinite(xi), 'not found', np.where(llr > 0, 'moving', 'still')))
    return dict(xs=xs, ys=ys, n=n, delta=xi, sig=sig, a_n=a_n, llr_move=llr, state=state, s_meas=s_meas, off_t=off_t)


def main():
    for a in [x for x in sys.argv[1:] if not x.startswith('--')]:
        world, k = a.split(':')
        k = int(k)
        d = np.load(ROOT / f'data/seq029/{world}_s{V1.SEEDS[world]}.npz')
        inp = Inputs(d, world)
        fr = V5.Frame(inp, world, k)
        fr.world = world
        em = edge_motion(fr, inp, k)
        tg = int(d['target_geom'])
        tgt = cv2.dilate(((d['seg_id'][k] == tg) & (d['seg_type'][k] == 5)).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        # evaluation: the target's own shadow and reflection = scene with the target minus without
        effect = np.abs(d['clean'][k].astype(np.float32) - d['no_target'][k].astype(np.float32)).max(2) > 6
        on_t = tgt[em['ys'], em['xs']]
        on_eff = effect[em['ys'], em['xs']] & ~on_t
        rest = ~on_t & ~on_eff
        st = em['state']
        def f(sel):
            return ' '.join(f'{s} {int(((st == s) & sel).sum())}' for s in ('moving', 'still', 'not seen', 'not found')) + f' (of {int(sel.sum())})'
        bg_seen = rest & (st != 'not seen') & (st != 'not found')
        print(f'{world} {k}: model error {em["s_meas"]:.2f} px | background moving {100 * ((st == "moving") & rest).sum() / max(bg_seen.sum(), 1):.1f}% of seen+found')
        print(f'   target:            {f(on_t)}')
        print(f'   its shadow/refl.:  {f(on_eff)}')
        print(f'   background:        {f(rest)}')


if __name__ == '__main__':
    main()
