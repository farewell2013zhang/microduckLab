"""Edge motion, second version (review logs/iteration_029_edge_motion_review.md, fixes 2-5, 8).

For every reliable edge of frame t, relative to the still background, from robot inputs only:
  thresholds  Canny thresholds from this frame's noise, measured against the previous frame carried
              by the camera's motion (not the raw previous frame)
  position    sub-pixel in BOTH frames: centroid of the directional-derivative peak (+-1 sample of 0.5
              px), not a parabola (which snaps to the pixel grid on bilinear samples)
  normal      mapped into frame t-1 by the camera's motion
  not seen    the edge's place in t-1 (any distance along its ray) lies outside the previous frame
  match       every same-polarity derivative peak within the reach is a candidate; each is scored by
              the brightness profile across it against frame t's: the side in front must keep its
              appearance (the other side may be occluded), one free gain for light; the candidate with
              the highest likelihood is taken, 'not found' when even it is less likely than an
              unrelated profile (uniform grey levels)
  still       a still edge at inverse distance rho in [0, RHO_MAX] comes from s(0) + rho * t_disp
  error       localisation from the slopes (both frames) plus model error, measured as the RMS about
              zero of delta on edges whose distance does not matter, in three bands of image radius
Outcomes: moving / still / not seen / not found, with log LR moving : still.

  python debug/design_029/edge_motion2.py world:frame [...]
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
import scene_merge_toy as M  # noqa: E402
from scipy_free import norm_cdf  # noqa: E402
from sensors import Inputs  # noqa: E402

H_, W_ = 360, 640
RHO_MAX = EM.RHO_MAX  # 0.1 m nearest still thing (declared; to be replaced by depth learned over past frames)
STEP = 0.5
SIDE = 4.0  # px of profile on each side compared when matching (the patch scale of the report, declared)


def sample(g, px, py, nx, ny, offs):
    xs = (px[:, None] + offs[None] * nx[:, None]).astype(np.float32)
    ys = (py[:, None] + offs[None] * ny[:, None]).astype(np.float32)
    out = []
    for i in range(0, len(xs), 20000):
        out.append(cv2.remap(g, xs[i:i + 20000], ys[i:i + 20000], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan))
    return np.concatenate(out, 0) if out else np.zeros((0, len(offs)), np.float32)


def peak_centroid(der, j):
    """Sub-sample position of the derivative peak at sample j. A blurred edge's derivative is close to
    a Gaussian, so a parabola through the logarithms of the three samples locates it without the pull
    towards the sample grid that a plain parabola or a 3-sample centroid has."""
    if j <= 0 or j >= der.shape[-1] - 1:
        return float(j)
    y0, y1, y2 = der[j - 1], der[j], der[j + 1]
    if not (y0 > 0 and y1 > 0 and y2 > 0):
        den = y0 - 2 * y1 + y2
        return float(j + (np.clip(0.5 * (y0 - y2) / den, -0.5, 0.5) if abs(den) > 1e-9 else 0.0))
    l0, l1, l2 = math.log(y0), math.log(y1), math.log(y2)
    den = l0 - 2 * l1 + l2
    return float(j + (np.clip(0.5 * (l0 - l2) / den, -0.5, 0.5) if abs(den) > 1e-9 else 0.0))


def edge_motion(fr, d, k, reach):
    cur8, prev8 = np.asarray(d['noisy'][k], np.uint8), np.asarray(d['noisy'][k - 1], np.uint8)
    s0x, s0y, t_x, t_y = EM.static_family(fr, d, k)
    # thresholds against the previous frame carried by the camera (rotation-only part suffices here)
    prev_w = cv2.remap(prev8, s0x.astype(np.float32), s0y.astype(np.float32), cv2.INTER_LINEAR)
    thr = M.edge_thresholds(cur8, prev_w)
    soft = cv2.GaussianBlur(cur8, (5, 5), 0)
    edges = np.max([cv2.Canny(soft[..., c], *thr) for c in range(3)], axis=0) > 0
    g1 = cur8.astype(np.float32).mean(2)
    g0 = prev8.astype(np.float32).mean(2)
    gx, gy = cv2.Sobel(g1, cv2.CV_32F, 1, 0) / 8, cv2.Sobel(g1, cv2.CV_32F, 0, 1) / 8
    ys, xs = np.nonzero(edges)
    mag = np.hypot(gx[ys, xs], gy[ys, xs])
    sig_g = fr.sigma / math.sqrt(3)
    noise_d = sig_g * math.sqrt(2) / STEP
    keep = mag > 3.29 * noise_d  # findable again in t-1 (same test as the peaks below)
    ys, xs, mag = ys[keep], xs[keep], mag[keep]
    nx, ny = gx[ys, xs] / mag, gy[ys, xs] / mag  # dark -> bright
    # sub-pixel position in frame t along n
    offs_t = np.arange(-2, 2 + STEP / 2, STEP, dtype=np.float32)
    pt = sample(g1, xs.astype(np.float32), ys.astype(np.float32), nx, ny, offs_t)
    dt = np.diff(pt, axis=1) / STEP
    mid_t = (offs_t[1:] + offs_t[:-1]) / 2
    j0 = np.nanargmax(np.where(np.isfinite(dt), dt, -np.inf), 1)
    pos_t = np.array([mid_t[0] + STEP * peak_centroid(dt[i], j0[i]) for i in range(len(xs))], np.float32)
    px, py = xs + pos_t * nx, ys + pos_t * ny
    slope_t = dt[np.arange(len(xs)), j0]
    # into frame t-1: source of the edge point and of a point one px along n (normal mapped)
    def src(mx, my, ax, ay):
        return (cv2.remap(mx.astype(np.float32), ax[None].astype(np.float32), ay[None].astype(np.float32), cv2.INTER_LINEAR)[0],
                cv2.remap(my.astype(np.float32), ax[None].astype(np.float32), ay[None].astype(np.float32), cv2.INTER_LINEAR)[0])
    qx, qy = src(s0x, s0y, px, py)
    q2x, q2y = src(s0x, s0y, px + nx, py + ny)
    mx_, my_ = q2x - qx, q2y - qy
    mn = np.maximum(np.hypot(mx_, my_), 1e-6)
    n0x, n0y = mx_ / mn, my_ / mn
    tx, ty = src(t_x, t_y, px, py)
    a_n = tx * n0x + ty * n0y  # px of normal motion per unit inverse distance
    # not seen: the edge's possible places in t-1 (any distance) all outside the frame
    far = (qx + RHO_MAX * tx, qy + RHO_MAX * ty)
    inside = lambda x, y: (x >= 1) & (x <= W_ - 2) & (y >= 1) & (y <= H_ - 2)
    not_seen = ~(inside(qx, qy) | inside(*far))
    # candidates in t-1 along the mapped normal
    offs = np.arange(-reach - SIDE, reach + SIDE + STEP / 2, STEP, dtype=np.float32)
    p0 = sample(g0, qx, qy, n0x, n0y, offs)
    d0 = np.diff(p0, axis=1) / STEP
    mid = (offs[1:] + offs[:-1]) / 2
    # frame-t profile around the edge for matching, both sides
    side_offs = np.arange(-SIDE, SIDE + STEP / 2, STEP, dtype=np.float32)
    ptm = sample(g1, px, py, nx, ny, side_offs)
    ns = len(side_offs) // 2
    var_s = 2 * sig_g ** 2  # difference of two frames' grey samples
    a_corr = 1.0 / STEP  # samples 0.5 px apart: about two per independent pixel along the line
    # 'not found': the best candidate's front side is less likely than an unrelated profile (grey levels
    # uniform over 256), both with their normalising terms, per independent sample
    l_unif = -(ns / a_corr) * (math.log(256.0) - 0.5 * math.log(2 * math.pi * var_s))
    delta = np.full(len(xs), np.nan, np.float32)
    slope0 = np.full(len(xs), np.nan, np.float32)
    found = np.zeros(len(xs), bool)
    peak_ok = (d0[:, 1:-1] > d0[:, :-2]) & (d0[:, 1:-1] >= d0[:, 2:]) & (d0[:, 1:-1] > 3.29 * noise_d)
    inner = (np.abs(mid[1:-1]) <= reach)
    for i in range(len(xs)):
        if not_seen[i] or not np.isfinite(ptm[i]).all():
            continue
        cand = np.nonzero(peak_ok[i] & inner)[0] + 1
        best = None
        for j in cand:
            c = STEP * (peak_centroid(d0[i], j) - (len(mid) - 1) / 2)  # position of the candidate, px
            # t-1 profile around the candidate, both sides, resampled on side_offs
            src_o = c + side_offs
            prof = np.interp(src_o, offs, p0[i])
            if not np.isfinite(prof).all():
                continue
            ll_side = []
            for sl in (slice(0, ns), slice(ns + 1, None)):
                a_, b_ = ptm[i][sl], prof[sl]
                gain = float((a_ * b_).sum() / max((b_ * b_).sum(), 1e-6))
                ll_side.append(-float(((a_ - gain * b_) ** 2).sum()) / (2 * var_s) / a_corr
                               - (ns / a_corr) * 0.5 * math.log(2 * math.pi * var_s))
            # both sides kept their appearance (a still edge, or an edge between two things moving
            # together), or only the side in front did and the other is anything (it was covered or
            # uncovered: an unrelated profile). Equal prior on the three.
            la, lb = ll_side
            ll = float(np.logaddexp.reduce([la + lb, la + l_unif, lb + l_unif])) - math.log(3)
            if best is None or ll > best[0]:
                best = (ll, c, d0[i, j])
        if best is None or best[0] < 2 * l_unif:  # less likely than two unrelated sides
            continue
        found[i] = True
        delta[i] = best[1]
        slope0[i] = best[2]
    sig_pix = math.sqrt(2) * sig_g / np.maximum(np.minimum(np.abs(slope_t), np.nan_to_num(np.abs(slope0), nan=1e-3)), 1e-3)
    # Localisation error, measured: the robust RMS about zero of delta on edges whose distance does not
    # matter (a still one has delta = 0), per band of image radius - this already contains pixel noise,
    # sub-pixel bias and the camera fit's error; an edge whose own slope gives a larger error keeps that.
    r_img = np.hypot(px - W_ / 2, py - H_ / 2)
    bands = np.quantile(r_img, [0, 1 / 3, 2 / 3, 1]) if len(r_img) else np.array([0, 1, 2, 3])
    insens = found & (np.abs(a_n) * RHO_MAX < 0.5)
    rms = lambda z: math.sqrt(float(np.median(z ** 2)) / 0.455)  # median of chi^2(1) is 0.455
    pooled = rms(delta[insens]) if insens.sum() >= 20 else None
    s_meas = np.zeros(len(xs))
    for b in range(3):
        inb = (r_img >= bands[b]) & (r_img <= bands[b + 1])
        sel = insens & inb
        v = rms(delta[sel]) if sel.sum() >= 20 else (pooled if pooled is not None else 0.5)  # 0.5 px declared when unmeasurable
        s_meas[inb] = v
    s_model = s_meas
    sig_pos = np.maximum(s_meas, sig_pix)
    lo, hi = np.minimum(0, a_n * RHO_MAX), np.maximum(0, a_n * RHO_MAX)
    span = np.maximum(np.abs(a_n) * RHO_MAX, 1e-6)
    p_still = (norm_cdf((hi - delta) / sig_pos) - norm_cdf((lo - delta) / sig_pos)) / span
    narrow = np.abs(a_n) * RHO_MAX < sig_pos
    p_still = np.where(narrow, np.exp(-0.5 * (delta / sig_pos) ** 2) / (math.sqrt(2 * math.pi) * sig_pos), p_still)
    llr_move = np.log(1.0 / (2 * reach)) - np.log(np.maximum(p_still, 1e-300))
    state = np.where(not_seen, 'not seen', np.where(~found, 'not found', np.where(llr_move > 0, 'moving', 'still')))
    return dict(xs=xs, ys=ys, px=px, py=py, nx=nx, ny=ny, delta=delta, sig_pos=sig_pos, llr_move=llr_move, state=state,
                s_model=s_model, a_n=a_n, thr=thr)


def main():
    for a in sys.argv[1:]:
        world, k = a.split(':')
        k = int(k)
        d = np.load(ROOT / f'data/seq029/{world}_s{V1.SEEDS[world]}.npz')
        inp = Inputs(d, world)
        fr = V5.Frame(inp, world, k)
        fr.world = world
        em = edge_motion(fr, inp, k, reach=40)
        tg = int(d['target_geom'])
        tgt = cv2.dilate(((d['seg_id'][k] == tg) & (d['seg_type'][k] == 5)).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        effect = np.abs(d['clean'][k].astype(np.float32) - d['no_target'][k].astype(np.float32)).max(2) > 6
        on_t = tgt[em['ys'], em['xs']]
        on_eff = effect[em['ys'], em['xs']] & ~on_t
        rest = ~on_t & ~on_eff
        st = em['state']
        def f(sel):
            n = int(sel.sum())
            return ' '.join(f'{s} {int(((st == s) & sel).sum())}' for s in ('moving', 'still', 'not seen', 'not found')) + f' (of {n})'
        print(f'{world} {k}: thresholds {em["thr"][0]:.0f}/{em["thr"][1]:.0f}, model error {np.median(em["s_model"]):.2f} px')
        print(f'   target:            {f(on_t)}')
        print(f'   its shadow/refl.:  {f(on_eff)}')
        print(f'   background:        {f(rest)}')


if __name__ == '__main__':
    main()
