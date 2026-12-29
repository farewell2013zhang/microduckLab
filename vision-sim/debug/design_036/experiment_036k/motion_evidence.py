"""Did a thing move against the world? Measured along its own real sides.

A side is real when, in both frames, inside it is the thing and outside it is background that did not
change (or that the thing itself has just left). A side that borders a cover, the frame border or
anything that changed moves with that, not with the thing, so it is left out. Along each real side
the displacement across it is found by matching the picture across the edge, light-normalised and to
a fraction of a pixel; all sides together give a 2-D shift with a 2x2 covariance (motion along a side
is not seen by that side: the covariance says so). The earlier frame is first carried into this view
by the camera, so a still thing reads 0 up to the camera's error, which comes in as its own
covariance. Anything not measurable is no evidence of motion.

All test levels come from one false-claim rate ALPHA and the measured picture noise.
"""

from __future__ import annotations

import cv2
import numpy as np

ALPHA = 0.001  # the one stated rate: how often a still thing may be taken to move, per test
STEP = 0.5  # px, sampling along the normal
BAND = (3.0, 5.0)  # px from the edge: beyond the 5 px colour blur, so the bands are not blends
MODEL_FLOOR = 0.1  # px, smallest standard error of one side's displacement (interpolation, blur)
# Noise blurred by the 5x5 Gaussian (sigma 1.1 px, OpenCV's rule for size 5) is correlated: samples
# along a line are independent only about every 2 sqrt(pi) sigma. Tests count independent samples.
CORR_LEN = 2.0 * np.sqrt(np.pi) * 1.1
n_eff = lambda length: max(1.0, length / CORR_LEN)
CHI2_2DOF = lambda alpha: -2.0 * np.log(alpha)  # chi-squared with 2 degrees of freedom, upper alpha
Z = lambda alpha: float(np.sqrt(2.0) * _erfinv(1.0 - alpha))  # two-sided normal quantile


def _erfinv(y: float) -> float:
    a = 0.147
    l = np.log(1.0 - y * y)
    s = 2.0 / (np.pi * a) + l / 2.0
    return float(np.sign(y) * np.sqrt(np.sqrt(s * s - l / a) - s))


def features(rgb: np.ndarray) -> np.ndarray:
    """Brightness and colour mix, in grey levels: what the eye goes by at an edge."""
    soft = cv2.GaussianBlur(rgb, (5, 5), 0).astype(np.float32)
    grey = soft.mean(axis=2)
    mix = soft[..., :2] / (soft.sum(axis=2, keepdims=True) + 1.0)
    return np.dstack([grey, 255.0 * mix[..., 0], 255.0 * mix[..., 1]]).astype(np.float32)


def noise_levels(now: np.ndarray, before: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Per-channel noise of one frame, from how much the still majority differs between two frames."""
    d = np.abs(now[::4, ::4][valid[::4, ::4]] - before[::4, ::4][valid[::4, ::4]])
    # median |a-b| of two noisy copies is 0.954 sigma for Gaussian noise
    return np.maximum(np.median(d, axis=0) / 0.954, 0.05).astype(np.float32)  # a regular subsample is enough for a median


def outward_normals(poly: np.ndarray) -> np.ndarray:
    tangent = np.roll(poly, -1, axis=0) - np.roll(poly, 1, axis=0)
    normal = np.stack([tangent[:, 1], -tangent[:, 0]], axis=1)
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-6)
    x, y = poly.T
    area = 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)
    return normal if area > 0 else -normal


def _sample(image: np.ndarray, X: np.ndarray, Y: np.ndarray, nearest: bool = False) -> np.ndarray:
    flags = cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR
    return cv2.remap(image, X.astype(np.float32), Y.astype(np.float32), flags, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def coarse_shift(now_obj: np.ndarray, before_obj: np.ndarray, region: np.ndarray, reach: int) -> np.ndarray:
    """Where the thing's colour patch fits best in the earlier frame, whole pixels within `reach`:
    only a start for side_motion, which needs motion small against the thing's size."""
    ys, xs = np.nonzero(region)
    if not len(xs):
        return np.zeros(2)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    template = now_obj[y0:y1, x0:x1].astype(np.float32)
    image = np.pad(before_obj.astype(np.float32), reach)[y0 : y1 + 2 * reach, x0 : x1 + 2 * reach]
    wrong = cv2.matchTemplate(image, template, cv2.TM_SQDIFF)
    my, mx = np.unravel_index(int(np.argmin(wrong)), wrong.shape)
    return np.array([reach - mx, reach - my], float)  # earlier at p - shift: it moved by shift


def side_motion(poly, now, before, now_obj, before_obj, valid, sigma, reach: float = 24.0, points: int = 48, prior=(0.0, 0.0), sides_only: bool = False):
    """Shift of the thing outlined by `poly` from `before` (already in this view) to `now`, searched
    within `reach` around `prior` (a first guess of the motion).

    now, before: features(); now_obj, before_obj: where each frame looks like the thing (bool);
    valid: where `before` saw anything; sigma: noise_levels(). Returns (shift, covariance, sides used)
    or None when fewer than three real sides could be measured.
    """
    pts = poly[:: max(1, len(poly) // points)].astype(np.float64)
    n = outward_normals(pts)
    core = np.arange(-BAND[1], BAND[1] + STEP / 2, STEP)
    k = len(core)
    shifts = np.arange(-reach, reach + STEP / 2, STEP)
    t = np.arange(-reach - BAND[1], reach + BAND[1] + STEP / 2, STEP)
    prior = np.asarray(prior, float)
    # Earlier, the side was near p - prior: sample there.
    X, Y = pts[:, 0:1] - prior[0] + t[None] * n[:, 0:1], pts[:, 1:2] - prior[1] + t[None] * n[:, 1:2]
    Xc, Yc = pts[:, 0:1] + core[None] * n[:, 0:1], pts[:, 1:2] + core[None] * n[:, 1:2]
    b = _sample(before, X, Y)  # (P, T, 3)
    b_same = _sample(before, Xc, Yc)  # earlier, at the same place as now: was the background there?
    b_same_obj = _sample(before_obj.astype(np.uint8), Xc, Yc, True) > 0
    b_same_ok = _sample(valid.astype(np.uint8), Xc, Yc, True) > 0
    a = _sample(now, Xc, Yc)  # (P, K, 3)
    b_obj = _sample(before_obj.astype(np.uint8), X, Y, True) > 0
    a_obj = _sample(now_obj.astype(np.uint8), Xc, Yc, True) > 0
    b_ok = _sample(valid.astype(np.uint8), X, Y, True) > 0
    h, w = now.shape[:2]
    a_ok = (Xc >= 0) & (Xc < w - 1) & (Yc >= 0) & (Yc < h - 1)
    inner, outer = core <= -BAND[0], core >= BAND[0]
    # In noise units. Brightness also gain-normalised per side (light may change); the mix not.
    an = (a - a.mean(axis=1, keepdims=True)) / sigma
    # cost(d) = sum over the stretch of (now - earlier shifted by d)^2, both mean-removed, in noise
    # units, brightness also gain-matched; written with sliding sums instead of copies.
    a0 = a - a.mean(axis=1, keepdims=True)  # (P, K, 3)
    csum = np.concatenate([np.zeros((len(pts), 1, 3), np.float32), np.cumsum(b, axis=1)], axis=1)
    csq = np.concatenate([np.zeros((len(pts), 1, 3), np.float32), np.cumsum(b * b, axis=1)], axis=1)
    w_sum, w_sq = csum[:, k:] - csum[:, :-k], csq[:, k:] - csq[:, :-k]  # (P, D, 3)
    w_var = np.maximum(w_sq / k - (w_sum / k) ** 2, 0.0)
    windows = np.lib.stride_tricks.sliding_window_view(b, k, axis=1)  # (P, D, 3, K), a view
    dot = np.einsum("pkc,pdck->pdc", a0, windows, optimize=True)  # sum (a - mean a) * window
    a_var = (a0**2).mean(axis=1)[:, None]  # (P, 1, 3)
    gain = np.ones_like(w_var)
    gain[..., 0] = np.sqrt(a_var[..., 0] / np.maximum(w_var[..., 0], 1e-6))  # light may change brightness
    s2 = sigma**2
    cost = ((k * a_var + gain**2 * k * w_var - 2 * gain * dot) / s2).sum(axis=2)  # each term has noise variance 2
    best = cost.argmin(axis=1)
    P, D = cost.shape
    rows = np.arange(P)
    zero = int(round(reach / STEP))  # index of shift 0
    band_n = n_eff(BAND[1] - BAND[0])
    z_band = Z(ALPHA) * np.sqrt(2.0 / band_n)  # mean of a band of differences, two noisy frames
    inflate = k / n_eff(2 * BAND[1])  # samples per independent sample in the matched stretch
    jc = np.clip(best, 1, D - 2)
    span = jc[:, None] + np.arange(k)[None]  # (P, K) indices into t at the matched place
    at_best = lambda m: np.take_along_axis(m, span, axis=1)
    good = (best > 0) & (best < D - 1)  # at the edge of the search: not a minimum
    # An edge here at all, now: inside and outside bands differ beyond noise.
    good &= np.abs(an[:, inner].mean(axis=1) - an[:, outer].mean(axis=1)).max(axis=1) >= z_band
    good &= a_ok.all(axis=1) & at_best(b_ok).all(axis=1) & b_same_ok.all(axis=1)
    # Both frames: inside is the thing (before: at the matched place); outside, now, is not.
    good &= a_obj[:, inner].all(axis=1) & at_best(b_obj)[:, inner].all(axis=1) & ~a_obj[:, outer].any(axis=1)
    # Outside, before, at the same place: unchanged background, or the thing itself (it left).
    here = b_same[:, outer]
    changed = (np.abs((a[:, outer] - here).mean(axis=1) / sigma) > z_band).any(axis=1)
    good &= ~changed | b_same_obj[:, outer].all(axis=1)
    # Unique: a second explanation more than 2 px away, nearly as likely, leaves it unmeasured.
    far = np.abs(shifts[None] - shifts[best][:, None]) > 2.0
    rival = np.where(far, cost, np.inf).min(axis=1)
    good &= (rival - cost[rows, best]) / inflate >= 4.0 * np.log(1.0 / ALPHA)
    c0, cm, cp = cost[rows, jc], cost[rows, jc - 1], cost[rows, jc + 1]
    curve = (cm - 2 * c0 + cp) / STEP**2
    good &= curve > 0
    if good.sum() < 3:
        return None
    d = (shifts[jc] + 0.5 * STEP * (cm - cp) / np.where(curve > 0, cm - 2 * c0 + cp, 1.0))[good]
    var = np.maximum(4.0 * inflate / curve[good], MODEL_FLOOR**2)  # term variance 2: var = 2*2/H per independent sample
    N = n[good]
    if sides_only:  # each real side's own reading: displacement along its normal, its variance, where
        return prior, d, var, N, pts[good]
    # Start from what most sides agree on: a shift from each pair of crossing sides, scored by how
    # many sides it explains within their noise. A cover's edge read as a side then cannot pull it.
    tukey = 4.685
    I, J = np.triu_indices(len(d), 1)
    det = N[I, 0] * N[J, 1] - N[I, 1] * N[J, 0]
    keep = np.abs(det) > 0.5
    if not keep.any():
        return None
    I, J, det = I[keep], J[keep], det[keep]
    pick = np.random.default_rng(0).permutation(len(I))[:200]
    I, J, det = I[pick], J[pick], det[pick]
    vx = (d[I] * N[J, 1] - d[J] * N[I, 1]) / det
    vy = (N[I, 0] * d[J] - N[J, 0] * d[I]) / det
    inliers = (np.abs(d[None] - (vx[:, None] * N[None, :, 0] + vy[:, None] * N[None, :, 1])) / np.sqrt(var)[None] < tukey).sum(axis=1)
    top = int(inliers.argmax())
    if inliers[top] * 2 <= len(d):
        return None  # no motion that most of its sides agree on: not measured
    v = np.array([vx[top], vy[top]])
    r = (d - N @ v) / np.sqrt(var)
    weight = np.where(np.abs(r) < tukey, (1 - (r / tukey) ** 2) ** 2, 0.0)
    for _ in range(5):  # Tukey-weighted least squares: sides that disagree (an unseen cover) drop out
        A = (N * (weight / var)[:, None]).T @ N
        if np.linalg.cond(A) > 1e8:
            return None  # all sides parallel: no 2-D measurement
        v = np.linalg.solve(A, (N * (weight / var)[:, None]).T @ d)
        r = (d - N @ v) / np.sqrt(var)
        weight = np.where(np.abs(r) < tukey, (1 - (r / tukey) ** 2) ** 2, 0.0)
        if weight.sum() < 3:
            return None
    A = (N * (weight / var)[:, None]).T @ N
    dof = max(1.0, weight.sum() - 2)
    scale = max(1.0, float((weight * r**2).sum() / dof))  # sides scattering more than their noise say
    cov = np.linalg.inv(A) * scale
    # A side read at +d (past the prior) in the earlier frame: the thing came from there.
    return prior - v, cov, int((weight > 0).sum())


def moved(shift: np.ndarray, cov: np.ndarray, world_var: float, tests: int = 1) -> bool:
    """Is the shift more than the measurement and the camera's error explain? `tests`: how many
    times this question is asked about one thing (the threshold keeps the overall rate at ALPHA)."""
    total = cov + world_var * np.eye(2)
    d2 = float(shift @ np.linalg.solve(total, shift))
    return d2 > CHI2_2DOF(ALPHA / tests)


TUKEY = 4.685  # side_motion's own cut for a side that disagrees
# 036j: sides of one outline do not err independently. A thing's outline also bends in ways a shift and
# a 2x2 change do not hold (blur, light moving along its rim); neighbouring sides share that. Measured on
# 853 true single-object outlines of the 10 tuning worlds (affine residuals, 1 + 2 * sum of the positive
# lags of their autocorrelation along the outline): 2.4 sides per independent reading. With it, a true
# outline cut in two is called two things 0.35 % of the time (ALPHA 0.1 %; 6.9 % without it).
SIDE_CORR = 2.4


def chi2_sf(x: float, k: int) -> float:
    """Upper tail of chi-squared with k (whole) degrees of freedom, closed form."""
    x = max(float(x), 0.0)
    if k % 2 == 0:
        term, total = 1.0, 1.0
        for i in range(1, k // 2):
            term *= (x / 2) / i
            total += term
        return float(np.exp(-x / 2) * total)
    from math import erfc, sqrt, pi, exp
    total, term = erfc(sqrt(x / 2)), sqrt(2 * x / pi) * exp(-x / 2)
    for i in range(1, (k - 1) // 2 + 1):
        total += term
        term *= x / (2 * i + 1)
    return float(total)


def chi2_level(alpha: float, k: int) -> float:
    lo, hi = 0.0, 1000.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if chi2_sf(mid, k) > alpha else (lo, mid)
    return hi


def _robust_fit(d: np.ndarray, var: np.ndarray, A: np.ndarray) -> tuple[float, float]:
    """Least cost of one motion (columns of A) for these sides, Tukey's bounded cost in chi-squared
    units, free in whatever the sides can see; and the weight of the sides it keeps."""
    if len(d) == 0:
        return 0.0, 0.0
    rho = lambda r: np.where(np.abs(r) < TUKEY, TUKEY**2 / 3 * (1 - (1 - (r / TUKEY) ** 2) ** 3), TUKEY**2 / 3)
    sd = np.sqrt(var)
    best, kept = np.inf, 0.0
    v0 = np.linalg.lstsq(A / sd[:, None], d / sd, rcond=1e-3)[0]
    for v in [v0] + [np.linalg.lstsq(A[i :: 4] / sd[i :: 4, None], d[i :: 4] / sd[i :: 4], rcond=1e-3)[0] for i in range(4)]:
        for _ in range(8):
            w = np.where(np.abs((d - A @ v) / sd) < TUKEY, (1 - (((d - A @ v) / sd) / TUKEY) ** 2) ** 2, 0.0) / var
            if w.sum() == 0:
                break
            v = np.linalg.lstsq(A * np.sqrt(w)[:, None], d * np.sqrt(w), rcond=1e-3)[0]
        r = (d - A @ v) / sd
        cost = float(rho(r).sum())
        if cost < best:
            best, kept = cost, float((np.abs(r) < TUKEY).sum())
    return best, kept


def one_motion(d: np.ndarray, var: np.ndarray, N: np.ndarray, pts: np.ndarray, part: np.ndarray, tests: int = 1) -> tuple[bool, float]:
    """Does one motion of a thing explain the sides of both parts (part: 0/1 per side), or do they
    need one each? A thing's outline moves to first order affinely: a shift, and a 2x2 change that
    holds nearer-is-bigger, perspective and blur stretching it, turning (036j, tile_fast: a ball
    coming nearer and blurred along its path, cut in halves, fitted a shift each better than one).
    The two-motion fit can only be better; it must be better than its extra numbers explain (as many
    as the sides can see), at the one stated rate ALPHA. Sides scattering more than their noise say
    (as in side_motion) widen the test by the two-motion fit's own scatter.
    Returns (one explains it, the gain in the test's units)."""
    q = (pts - pts.mean(axis=0)) / max(1.0, float(np.abs(pts - pts.mean(axis=0)).max()))
    A = np.c_[N, N[:, :1] * q, N[:, 1:] * q]  # d = n.(v + M (p - c))
    rank = lambda m: int(np.linalg.matrix_rank(A[m] / np.sqrt(var[m])[:, None], tol=1e-3 * np.sqrt(len(A)) / np.sqrt(var).min())) if m.any() else 0
    one, _ = _robust_fit(d, var, A)
    c0, k0 = _robust_fit(d[part == 0], var[part == 0], A[part == 0])
    c1, k1 = _robust_fit(d[part == 1], var[part == 1], A[part == 1])
    r0, r1, r_all = rank(part == 0), rank(part == 1), rank(np.ones(len(d), bool))
    extra = max(1, r0 + r1 - r_all)
    dof = max(1.0, k0 + k1 - r0 - r1)
    scale = max(1.0, (c0 + c1) / dof)
    gain = (one - c0 - c1) / (scale * SIDE_CORR)
    return gain <= chi2_level(ALPHA / tests, extra), float(gain)
