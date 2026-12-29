"""Edge ownership along an outline (detector v5, part 1), from two frames and the robot's inputs only.

For each point of the outline in frame t (normal from the outline's own direction):
  1. is there an edge here? the brightness profile across the outline is a step (blurred by the
     measured rim) vs a constant or a ramp (BIC), per stretch (object_check_v4.edge_evidence);
  2. whose edge is it? An occluding edge moves with the thing in front. Map the point back to frame
     t-1 by the object's motion and by the background's motion; along the same normal, locate the edge
     (the gradient extremum of the same polarity) near each back-projection. The owner's
     back-projection lands on the edge: offset ~ 0, within the edge-localisation noise
     sigma_pos = grey noise / |slope at the edge| (both frames). Only the normal component is seen
     (aperture): if the two motions agree along the normal, the point says nothing.
Evidence per stretch: sum over points of (off_b^2 - off_o^2) / (2 sigma_pos^2), divided by the points
per independent sample (sqrt of the measured independent-sample area). > 0: the edge is the object's.

  python debug/design_029/edge_ownership.py world:frame [...]
"""

import math
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(ROOT / 'debug/design_027a4'))
import object_check_v1 as V1  # noqa: E402
import object_check_v4 as V4  # noqa: E402
from sensors import Inputs  # noqa: E402


def normals(contour):
    pts = contour.astype(np.float32)
    n = len(pts)
    a, b = np.roll(pts, 3, 0), np.roll(pts, -3, 0)
    t = b - a
    t /= np.maximum(np.hypot(t[:, 0], t[:, 1])[:, None], 1e-6)
    return np.stack([t[:, 1], -t[:, 0]], 1)  # for OpenCV's contour order this points outward


def profile(g, p, nrm, offs):
    xs = (p[:, None, 0] + offs[None] * nrm[:, None, 0]).astype(np.float32)
    ys = (p[:, None, 1] + offs[None] * nrm[:, None, 1]).astype(np.float32)
    return cv2.remap(g, xs, ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def edge_pos(prof, offs, polarity):
    """Sub-pixel position of the steepest slope of the given sign in each profile, and the slope."""
    dp = np.diff(prof, axis=1)
    mid = (offs[1:] + offs[:-1]) / 2
    sd = dp * polarity[:, None]
    i = np.argmax(sd, 1)
    j = np.clip(i, 1, dp.shape[1] - 2)
    y0, y1, y2 = sd[np.arange(len(i)), j - 1], sd[np.arange(len(i)), j], sd[np.arange(len(i)), j + 1]
    den = y0 - 2 * y1 + y2
    frac = np.where(np.abs(den) > 1e-6, 0.5 * (y0 - y2) / den, 0.0)
    return mid[j] + np.clip(frac, -1, 1) * (offs[1] - offs[0]), sd[np.arange(len(i)), i]


def ownership(d, k, mask_prev, mask_cur, ms):
    """Per outline point: edge present (slope), log LR object-owned vs background-owned."""
    cur, prev = ms['cur'].mean(2).astype(np.float32), ms['prev'].mean(2).astype(np.float32)
    cs, _ = cv2.findContours(mask_cur.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    rim = ms['rim']
    reach = rim + 2  # the edge must be within its own blur of where the motion puts it
    offs = np.arange(-reach - 1, reach + 1.01, 0.5, dtype=np.float32)
    sig_g = ms['sigma'] / math.sqrt(3)  # grey of three channels
    out = []
    for c in cs:
        p = c[:, 0].astype(np.float32)
        nrm = normals(c[:, 0])
        pt = profile(cur, p, nrm, offs)
        # polarity and slope of the edge at the outline in frame t
        dp = np.diff(pt, axis=1)
        centre = np.abs((offs[1:] + offs[:-1]) / 2) <= rim
        k_ = np.argmax(np.abs(dp[:, centre]), 1)
        slope_t = dp[:, centre][np.arange(len(p)), k_]
        polarity = np.sign(slope_t)
        def back(sx, sy):
            xi, yi = np.clip(p[:, 0].astype(int), 0, 639), np.clip(p[:, 1].astype(int), 0, 359)
            q = np.stack([sx[yi, xi] + (p[:, 0] - xi), sy[yi, xi] + (p[:, 1] - yi)], 1).astype(np.float32)
            return q
        q_o, q_b = back(ms['osx'], ms['osy']), back(ms['bsx'], ms['bsy'])
        po, so = edge_pos(profile(prev, q_o, nrm, offs), offs, polarity)
        pb, sb = edge_pos(profile(prev, q_b, nrm, offs), offs, polarity)
        pos_t, _ = edge_pos(pt, offs, polarity)
        # localisation noise: per position estimate sig_g * sqrt(2) / slope (slope per 0.5 px step -> per px)
        step = offs[1] - offs[0]
        sl = lambda s: np.maximum(np.abs(s) / step, 1e-3)
        var = (math.sqrt(2) * sig_g) ** 2 * (1 / sl(slope_t) ** 2 + 1 / np.minimum(sl(so), sl(sb)) ** 2)
        off_o, off_b = po - pos_t, pb - pos_t
        llr = (off_b ** 2 - off_o ** 2) / (2 * var)
        # the two motions' normal components: if they agree, the point carries no evidence
        dn = ((q_o - q_b) * nrm).sum(1)
        out.append(dict(p=p, llr=llr, dn=dn, slope=np.abs(slope_t) / step, off_o=off_o, off_b=off_b, var=var))
    return out


def main():
    for a in sys.argv[1:]:
        world, k = a.split(':')
        k = int(k)
        d = np.load(ROOT / f'data/seq029/{world}_s{V1.SEEDS[world]}.npz')
        inp = Inputs(d, world)
        for which in ('tracker', 'true'):
            m = V4.masks_of(d, k, which)
            if m[0].sum() < 10 or m[1].sum() < 10:
                continue
            ms = V4.measure(inp, k, m[0], m[1])
            res = ownership(inp, k, m[0], m[1], ms)
            per = math.sqrt(ms['A_ph'])
            tg = int(d['target_geom'])
            for r in res:
                # evaluation only: is each outline point on the true target's boundary?
                xi, yi = r['p'][:, 0].astype(int), r['p'][:, 1].astype(int)
                tb = (d['seg_id'][k] == tg) & (d['seg_type'][k] == 5)
                ring = cv2.dilate(tb.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & ~cv2.erode(tb.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
                on_true = ring[yi, xi]
                inf = np.abs(r['dn']) > 2 * np.sqrt(r['var'])
                print(f'{world} {k} {which:7s}: {len(xi)} pts, informative {inf.sum()} | on true boundary: obj-owned LLR sum {r["llr"][on_true & inf].sum() / per:8.1f} ({(on_true & inf).sum()} pts) | elsewhere: {r["llr"][~on_true & inf].sum() / per:8.1f} ({(~on_true & inf).sum()} pts) | median slope {np.median(r["slope"]):.1f}')


if __name__ == '__main__':
    main()


# ---------------------------------------------------------------- edge or light transition

from statistics import NormalDist  # noqa: E402

_PHI = np.vectorize(NormalDist().cdf)


def camera_blur(g, sigma_n):
    """The camera's own blur (Gaussian sigma, px), measured on this frame's strongest edges: profiles
    across the top 0.5 % gradient pixels, each fitted by a blurred step of free width; the median width
    (the strongest edges are object outlines and creases far more often than soft light)."""
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0) / 8, cv2.Sobel(g, cv2.CV_32F, 0, 1) / 8
    mag = np.hypot(gx, gy)
    thr = np.quantile(mag, 0.995)
    ys, xs = np.nonzero(mag >= thr)
    if len(xs) > 400:
        sel = np.random.default_rng(0).choice(len(xs), 400, replace=False)
        ys, xs = ys[sel], xs[sel]
    nrm = np.stack([gx[ys, xs], gy[ys, xs]], 1) / np.maximum(mag[ys, xs][:, None], 1e-6)
    offs = np.arange(-5, 5.01, 0.5, dtype=np.float32)
    prof = profile(g, np.stack([xs, ys], 1).astype(np.float32), nrm.astype(np.float32), offs)
    widths = np.array([0.3, 0.5, 0.7, 1.0, 1.4, 2.0, 2.8, 4.0])
    best = []
    for pr in prof:
        errs = []
        for w in widths:
            X = np.stack([np.ones_like(offs), _PHI(offs / w)], 1)
            c, *_ = np.linalg.lstsq(X, pr, rcond=None)
            errs.append(((pr - X @ c) ** 2).sum())
        best.append(widths[int(np.argmin(errs))])
    return float(np.median(best))


def transition_kind(prof_mean, offs, var, blur):
    """Per stretch: is the brightness change across the outline a camera-sharp step (an edge), a
    broader transition (light and shade: a terminator, a soft shadow edge), or nothing (constant or a
    ramp)? BIC over: constant+ramp (2), +step at the camera blur (3), +transition of free width (4)."""
    one = np.ones_like(offs)
    def fit(cols):
        X = np.stack(cols, 1)
        c, *_ = np.linalg.lstsq(X, prof_mean, rcond=None)
        return float(((prof_mean - X @ c) ** 2).sum()) / (2 * var)
    n = len(offs)
    none = fit([one, offs]) + 1.0 * math.log(n)
    edge = fit([one, offs, _PHI(offs / blur)]) + 1.5 * math.log(n)
    soft = min(fit([one, offs, _PHI(offs / w)]) for w in (1.4 * blur, 2 * blur, 2.8 * blur, 4 * blur, 5.6 * blur, 8 * blur)) + 2.0 * math.log(n)
    return {'none': none, 'edge': edge, 'soft': soft}
