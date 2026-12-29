"""Labels for the light-edge question from the clips themselves (no material picture).

An edge pixel's two sides (a, b: SIDE px either way along the gradient) are carried by depth and the
camera's motion into neighbouring frames. A surface's own edge stays on the surface: there its sides
show the same colours up to a common gain (the light may change): log(a'/b') = log(a/b) per channel.
A light edge (shade, shadow, highlight, mirror image) does not: the light moves over the surface, or
changes, and the ratio does not hold. A jump in depth is a boundary whatever the colours do.

Per edge pixel: 1 boundary, 0 light, -1 cannot tell (sides not seen again, or too faint to test).
All test levels from the one rate ALPHA and the measured picture noise.
"""

from __future__ import annotations

import cv2
import numpy as np

from motion_evidence import ALPHA, chi2_level
from scene_tracker import noise_sigma

SIDE = 3.0  # px either side of the edge: past the 5x5 blur, so the sides are not blends
NEIGHBOURS = (-4, -2, 2, 4)  # frames to compare with
BLUR = 1.1  # sigma of the 5x5 Gaussian (OpenCV's rule): blurred noise sd is sigma * NOISE_GAIN
NOISE_GAIN = 1.0 / (2.0 * np.sqrt(np.pi) * BLUR)  # sd of a Gaussian-blurred white noise image per unit sd
DEPTH_TOL = 0.03  # relative: a carried point counts as seen again when its depth matches this well


def soft(img: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(img.astype(np.float32), (5, 5), BLUR)


def edges(gray: np.ndarray, sigma: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Thin edges (gradient maxima along the gradient) stronger than noise at rate ALPHA.
    Returns ys, xs, unit normals (pointing to the brighter side)."""
    g = soft(gray)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3) / 8.0, cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    mag = np.hypot(gx, gy)
    # gradient of blurred noise: each component sd = sigma * NOISE_GAIN * sqrt(3/32) (Sobel/8 weights)
    sd = sigma * NOISE_GAIN * np.sqrt(3.0 / 32.0) * 2.0  # x2: Sobel smooths along the edge too; kept conservative
    strong = mag**2 / sd**2 > chi2_level(ALPHA, 2)
    nx, ny = gx / np.maximum(mag, 1e-6), gy / np.maximum(mag, 1e-6)
    h, w = g.shape
    ys, xs = np.nonzero(strong)
    keep = (ys > 4) & (ys < h - 5) & (xs > 4) & (xs < w - 5)
    ys, xs = ys[keep], xs[keep]
    m0 = mag[ys, xs]
    m1 = sample(mag, xs + nx[ys, xs], ys + ny[ys, xs])
    m2 = sample(mag, xs - nx[ys, xs], ys - ny[ys, xs])
    top = (m0 >= m1) & (m0 >= m2)
    ys, xs = ys[top], xs[top]
    return ys, xs, np.stack([nx[ys, xs], ny[ys, xs]], 1)


def sample(img: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Bilinear values at (x, y), any number of points (remap takes at most 32767 per row)."""
    n = len(x)
    cols = 1024
    rows = max(1, -(-n // cols))
    X = np.zeros(rows * cols, np.float32)
    Y = np.zeros(rows * cols, np.float32)
    X[:n], Y[:n] = x, y
    out = cv2.remap(img, X.reshape(rows, cols), Y.reshape(rows, cols), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return out.reshape(rows * cols, *img.shape[2:])[:n]


def to_world(K, cam_pos, cam_mat, x, y, z):
    """Pixel and depth (along the view axis) -> world point. MuJoCo camera: +x right, +y up, -z forward."""
    cx = (x - K[0, 2]) / K[0, 0] * z
    cy = -(y - K[1, 2]) / K[1, 1] * z
    return cam_pos + np.stack([cx, cy, -z], 1) @ cam_mat.T


def to_pixel(K, cam_pos, cam_mat, X):
    c = (X - cam_pos) @ cam_mat
    z = -c[:, 2]
    return K[0, 0] * c[:, 0] / z + K[0, 2], -K[1, 1] * c[:, 1] / z + K[1, 2], z


def depth_jump(depth: np.ndarray, x, y, n) -> np.ndarray:
    """A jump in depth across the edge. Inverse depth is linear across a plane, so its second
    difference over the two sides and the middle is ~0 on any plane, however slanted, and about the
    whole step at a step (the middle lies on one side or the other). Relative to the nearer side."""
    inv = 1.0 / np.maximum(depth, 1e-3)
    a = sample(inv, x - SIDE * n[:, 0], y - SIDE * n[:, 1])
    b = sample(inv, x + SIDE * n[:, 0], y + SIDE * n[:, 1])
    m = sample(inv, x, y)
    return np.abs(a + b - 2 * m) > 4 * DEPTH_TOL * np.maximum(a, b)


def teach(clip: dict, t: int) -> dict:
    """Labels for the edges of frame t of a clip (arrays as saved by gen_light_edges)."""
    K = clip["K"]
    img = clip["noisy"]
    gray = cv2.cvtColor(img[t], cv2.COLOR_RGB2GRAY)
    sigma = max(noise_sigma(gray), 0.5)
    ys, xs, n = edges(gray, sigma)
    x, y = xs.astype(np.float64), ys.astype(np.float64)
    depth = clip["depth"][t].astype(np.float32)
    jump = depth_jump(depth, x, y, n)
    sides = []
    for s in (-1.0, 1.0):
        sx, sy = x + s * SIDE * n[:, 0], y + s * SIDE * n[:, 1]
        sides.append((sx, sy, sample(depth, sx, sy)))
    here = soft(img[t])
    col = [sample(here, sx, sy) + 1.0 for sx, sy, _ in sides]  # (N, 3) each
    log_ratio = np.log(col[1]) - np.log(col[0])
    sd_pix = sigma * NOISE_GAIN
    var_here = sd_pix**2 * (1 / col[0] ** 2 + 1 / col[1] ** 2)
    chi = np.zeros(len(x))
    dof = np.zeros(len(x))
    for dt in NEIGHBOURS:
        s_ = t + dt
        if not 0 <= s_ < len(img):
            continue
        there, d_there = soft(img[s_]), clip["depth"][s_].astype(np.float32)
        seen = np.ones(len(x), bool)
        cols = []
        for sx, sy, sz in sides:
            X = to_world(K, clip["cam_pos"][t], clip["cam_mat"][t], sx, sy, sz)
            u, v, z = to_pixel(K, clip["cam_pos"][s_], clip["cam_mat"][s_], X)
            h, w = d_there.shape
            inside = (u > 2) & (u < w - 3) & (v > 2) & (v < h - 3) & (z > 0)
            seen &= inside & (np.abs(sample(d_there, u, v) - z) < DEPTH_TOL * z)
            cols.append(sample(there, u, v) + 1.0)
        lr = np.log(cols[1]) - np.log(cols[0])
        var = var_here + sd_pix**2 * (1 / cols[0] ** 2 + 1 / cols[1] ** 2)
        c = ((lr - log_ratio) ** 2 / var).sum(axis=1)
        chi += np.where(seen, c, 0.0)
        dof += np.where(seen, 3, 0)
    # can it tell at all: is the edge itself clear of the noise in its log ratio?
    clear = ((log_ratio**2) / var_here).sum(axis=1) > chi2_level(ALPHA, 3)
    level = np.array([chi2_level(ALPHA, int(k)) if k > 0 else np.inf for k in dof])
    label = np.where(chi <= level, 1, 0)
    label = np.where((dof == 0) | ~clear, -1, label)
    label = np.where(jump, 1, label)
    return {"ys": ys, "xs": xs, "n": n, "label": label, "chi": chi, "dof": dof, "jump": jump}


def truth(clip: dict, t: int, ys, xs, n) -> tuple[np.ndarray, np.ndarray]:
    """Evaluation only: 1 boundary (the material picture has an edge here, or the depth jumps),
    0 light; and 1 where a mover is on either side."""
    alb = soft(clip["albedo"][t])
    x, y = xs.astype(np.float64), ys.astype(np.float64)
    a = sample(alb, x - SIDE * n[:, 0], y - SIDE * n[:, 1])
    b = sample(alb, x + SIDE * n[:, 0], y + SIDE * n[:, 1])
    material = np.abs(a - b).max(axis=1) > 6.0  # grey levels in the noise-free material picture
    jump = depth_jump(clip["depth"][t].astype(np.float32), x, y, n)
    seg = clip["seg"][t]
    movers = np.isin(seg, clip["movers"])
    near = cv2.dilate(movers.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    return (material | jump).astype(int), near[ys, xs]
