"""Corners for edges (user, 2026-11-11: a straight edge fixes only its normal motion; take along the corners at
its ends, where the perpendicular edges meet it, so the edge and its corners fix both directions).

A corner's position: Foerstner's point, the least-squares meeting point of the gradient lines in a window,
x* = A^-1 b, A = sum w g g^T, b = sum w g g^T x (g the colour gradient, summed over channels, w a Gaussian
window of CORNER_SIGMA). Its error: s2 A^-1, s2 the gradient noise per unit, measured on still floor corners
(edge_ccalib.py) rather than guessed. A window holding one straight edge only has A of rank one: its error along
the edge is endless, so it fixes nothing there by itself (no gate needed).

Maps of A and b are made once per frame; reading them at any window centre is a bilinear look-up."""
import os

import cv2
import numpy as np

# the window reaches the two edges past the corner's own rounding: the corner's neighbours excluded from
# velocity (SMOOTH = 3 px) are where the outline is rounded
CORNER_SIGMA = float(os.environ.get("CORNER_SIGMA", "3.0"))


def maps(img, sigma=CORNER_SIGMA):
    """(h, w, 5) float64: A_xx, A_xy, A_yy, b_x, b_y, with x, y each pixel's coordinates."""
    f = img.astype(np.float64)
    gx = cv2.Sobel(f, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(f, cv2.CV_64F, 0, 1, ksize=3)
    xx, xy, yy = [(a * b).sum(-1) if a.ndim == 3 else a * b for a, b in ((gx, gx), (gx, gy), (gy, gy))]
    h, w = xx.shape
    Y, X = np.mgrid[0:h, 0:w].astype(np.float64)
    out = [xx, xy, yy, xx * X + xy * Y, xy * X + yy * Y]
    return np.stack([cv2.GaussianBlur(o, (0, 0), sigma) for o in out], -1)


def read(M, pts):
    """At window centres pts (m, 2): Foerstner points (m, 2) and A (m, 2, 2). Bilinear in the maps; b is
    shifted so the solve stays well conditioned (b - A c, solved for x - c)."""
    h, w = M.shape[:2]
    x = np.clip(pts[:, 0], 0, w - 1.001)
    y = np.clip(pts[:, 1], 0, h - 1.001)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    v = M[y0, x0] * (1 - fx) * (1 - fy) + M[y0, x0 + 1] * fx * (1 - fy) + M[y0 + 1, x0] * (1 - fx) * fy + M[y0 + 1, x0 + 1] * fx * fy
    A = np.stack([np.stack([v[:, 0], v[:, 1]], -1), np.stack([v[:, 1], v[:, 2]], -1)], -2)
    c = np.stack([x, y], 1)
    rhs = v[:, 3:5] - np.einsum("mij,mj->mi", A, c)
    sol = np.linalg.solve(A + 1e-6 * np.eye(2)[None] * (np.trace(A, axis1=1, axis2=2)[:, None, None] + 1), rhs[..., None])[..., 0]
    return c + sol, A


def window_valid(valid, sigma=CORNER_SIGMA):
    """Where a corner window (3 sigma) lies wholly on pixels seen in both frames: the earlier frame's edge
    beyond its warp is a black border whose gradient would pull the point (still floor calibration: the
    outliers looked at sat on it)."""
    r = int(np.ceil(3 * sigma)) + 1
    return cv2.erode((valid > 0).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0

# Measured on 2740 still floor corners (edge_ccalib.py, 2026-11-11, whole window seen in both frames): the
# error is C_NOISE x unit x (A_now^-1 + A_then^-1) plus a floor of C_SYS px each way (sub-pixel rendering,
# the warp's resampling); chi quantiles 50/90/99 then 1.12/4.55/10.88 against chi2(2)'s 1.39/4.61/9.21.
C_NOISE = float(os.environ.get("C_NOISE", "5.0"))
C_SYS = float(os.environ.get("C_SYS", "0.15"))

_cache = {}


def frame_maps(sn, st, valid):
    """The maps of both frames and where windows are wholly seen, made once per frame pair."""
    if _cache.get("sn") is not sn or _cache.get("st") is not st:
        _cache.clear()
        _cache.update(sn=sn, st=st, Mn=maps(sn), Mt=maps(st), vwin=window_valid(valid))
    return _cache["Mn"], _cache["Mt"], _cache["vwin"]
