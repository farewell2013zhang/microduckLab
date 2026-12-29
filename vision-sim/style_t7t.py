"""design 055 T7t: visual-style diversity for datagen.py seeds 5000-5099 (training only).

Scene look (textures): one style per scene - 'cartoon' (flat / posterised saturated faces), 'proc' (procedural: checker,
angled stripes, fractal noise, wood grain, weave, Voronoi cells, dots, gradients), 'iwork' (photo-like texture fills from
data/tex_iwork: Apple iWork's material images - NOT the Poly Haven photos of the photo_old / photo_gen test sets), 'mix'.
Camera look (applied to the stored pictures, per scene parameters, per frame where it depends on motion): white balance /
colour cast, exposure, contrast, gamma, low light (dim + shot / read noise + gain back), posterisation (+ ink outlines in
cartoon scenes), motion blur along the camera's own rotation during the exposure (gait shake, head turns), defocus,
vignetting, JPEG. Labels are untouched (they come from the truth).
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

import realistic_worlds as RW

T7T_FROM = 5000
IWORK = Path(__file__).resolve().parent / "data" / "tex_iwork"
IWORK_FLOOR = ("Wood", "Stained_Wood", "Concrete", "Granite", "Marble", "Slate", "Brushed_Metal", "Linen", "Corrugated_Paper",
               "Rough_Paper", "Speckled_Paper", "Stock_Paper")
SLOTS = ("wood", "carpet", "tiles", "plain", "stripes", "plaster", "cardboard", "books", "fabric", "ball", "mottle", "stripes2")
FLOOR_SLOTS = ("wood", "carpet", "tiles", "plain", "stripes", "plaster")
STYLES = ("cartoon", "proc", "iwork", "mix")


T7T3_FROM = 5100  # T7t3 (Be7t3): mild camera looks (low light / posterise <= 5 % each, weaker), big plain movers, dark plain floors


def is_t7t(seed):
    return T7T_FROM <= seed < T7T_FROM + 200


def is_v3(seed):
    return T7T3_FROM <= seed < T7T3_FROM + 100


def _col(rng, sat=(0.0, 1.0), val=(0.05, 1.0)):
    h, s, v = rng.random(), rng.uniform(*sat), rng.uniform(*val)
    return cv2.cvtColor(np.uint8([[[h * 179, s * 255, v * 255]]]), cv2.COLOR_HSV2RGB)[0, 0].astype(np.float32)


def _lerp(m, a, b):
    return np.asarray(b, np.float32)[None, None] + np.clip(m, 0, 1)[..., None] * (np.asarray(a, np.float32) - np.asarray(b, np.float32))[None, None]


def _grid(size):
    y, x = np.mgrid[0:size, 0:size].astype(np.float32)
    return x, y


def checker(rng, size, a, b):
    n = int(rng.integers(2, 17))
    x, y = _grid(size)
    m = ((x * n // size + y * n // size) % 2).astype(np.float32)
    img = _lerp(m, a, b)
    if rng.random() < 0.3:
        img = cv2.GaussianBlur(img, (0, 0), float(rng.uniform(0.5, 2.5)))
    return img


def angled(rng, size, a, b):
    th = rng.uniform(0, np.pi)
    per = size * rng.uniform(0.03, 0.3)
    x, y = _grid(size)
    s = (np.cos(th) * x + np.sin(th) * y) % per
    m = (s < rng.uniform(0.2, 0.8) * per).astype(np.float32)
    return _lerp(m, a, b)


def fractal(rng, size, a, b):
    m = RW._noise(rng, size, size, rng.uniform(8, 200), int(rng.integers(2, 7)))
    m = m ** rng.uniform(0.5, 2.0)
    img = _lerp(m, a, b)
    if rng.random() < 0.4:  # a third colour where the noise is high
        img = np.where((m > rng.uniform(0.6, 0.85))[..., None], _col(rng)[None, None], img)
    return img


def grain(rng, size, a, b):
    x, y = _grid(size)
    cx, cy = rng.uniform(-size, 2 * size, 2)
    k = rng.uniform(0.02, 0.3)
    d = np.sqrt(((x - cx) * k) ** 2 + (y - cy) ** 2)
    n = RW._noise(rng, size, size, rng.uniform(30, 150), 3)
    v = 0.5 + 0.5 * np.sin(d * rng.uniform(0.05, 0.4) + n * rng.uniform(2, 12))
    v = v ** rng.uniform(0.5, 3)
    return _lerp(v * (0.85 + 0.15 * RW._noise(rng, size, size, 4, 2)), a, b)


def weave(rng, size, a, b):
    p = int(rng.integers(4, 20))
    x, y = _grid(size)
    over = ((x // p + y // p) % 2).astype(bool)
    warp = 0.5 + 0.5 * np.cos(2 * np.pi * (y % p) / p)
    weft = 0.5 + 0.5 * np.cos(2 * np.pi * (x % p) / p)
    m = np.where(over, warp, weft) * (0.8 + 0.2 * RW._noise(rng, size, size, 40, 3))
    return _lerp(m, a, b)


def cells(rng, size, a, b):
    n = int(rng.integers(8, 120))
    canvas = np.ones((size, size), np.uint8)
    pts = rng.integers(0, size, (n, 2))
    canvas[pts[:, 1], pts[:, 0]] = 0
    dist, lab = cv2.distanceTransformWithLabels(canvas, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    t = rng.random(n + 2).astype(np.float32)
    img = _lerp(t[lab], a, b)
    if rng.random() < 0.6:  # grout / borders between the cells
        e = cv2.morphologyEx(lab.astype(np.float32), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
        img[e] = img[e] * rng.uniform(0.2, 0.6)
    return img


def dots(rng, size, a, b):
    per = int(size * rng.uniform(0.04, 0.2))
    r = per * rng.uniform(0.15, 0.45)
    x, y = _grid(size)
    jx = (x % per) - per / 2
    jy = ((y + (x // per % 2) * per / 2 * (rng.random() < 0.5)) % per) - per / 2
    return _lerp((np.hypot(jx, jy) < r).astype(np.float32), a, b)


def gradient(rng, size, a, b):
    x, y = _grid(size)
    if rng.random() < 0.5:
        th = rng.uniform(0, 2 * np.pi)
        m = (np.cos(th) * x + np.sin(th) * y) / size
        m = (m - m.min()) / (m.max() - m.min())
    else:
        c = rng.uniform(0, size, 2)
        m = np.hypot(x - c[0], y - c[1]) / size
        m = np.clip(m / m.max(), 0, 1)
    return _lerp(m, a, b)


PROC = (checker, angled, fractal, grain, weave, cells, dots, gradient)


def posterise(img, levels):
    q = 255.0 / (levels - 1)
    return np.round(np.clip(img, 0, 255) / q) * q


def _iwork(rng, floor):
    ps = sorted(IWORK.glob("*.jpg"))
    if floor:
        ps = [p for p in ps if p.name.split("__")[0] in IWORK_FLOOR] or ps
    img = cv2.cvtColor(cv2.imread(str(ps[int(rng.integers(len(ps)))])), cv2.COLOR_BGR2RGB).astype(np.float32)
    h, w = img.shape[:2]
    c = int(min(h, w) * rng.uniform(0.4, 1.0))
    y, x = int(rng.integers(0, h - c + 1)), int(rng.integers(0, w - c + 1))
    img = cv2.resize(img[y:y + c, x:x + c], (512, 512), interpolation=cv2.INTER_AREA)
    if rng.random() < 0.35:  # another hue (keeps the photo's structure)
        hsv = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.int32)
        hsv[..., 0] = (hsv[..., 0] + int(rng.integers(0, 180))) % 180
        img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32)
    return img


def textures(rng, style):
    """-> {slot: float32 RGB image} for every datagen slot, in this scene's style."""
    palette = [_col(rng, sat=(0.5, 1.0), val=(0.3, 1.0)) for _ in range(int(rng.integers(3, 7)))]
    pal = lambda: palette[int(rng.integers(len(palette)))]
    made = {}
    for k in SLOTS:
        st = style if style != "mix" else str(rng.choice(["cartoon", "proc", "iwork"]))
        size = 512
        if st == "cartoon":
            if rng.random() < 0.6:
                made[k] = np.ones((64, 64, 3), np.float32) * pal()[None, None]
            else:
                made[k] = posterise(PROC[int(rng.integers(len(PROC)))](rng, size, pal(), pal()), int(rng.integers(2, 5)))
        elif st == "proc":
            made[k] = PROC[int(rng.integers(len(PROC)))](rng, size, _col(rng), _col(rng))
        else:
            made[k] = _iwork(rng, k in FLOOR_SLOTS)
    return made


# ------------------------------------------------------------------ the camera's look
def camera_params(rng, style, mild=False):
    p = dict(gains=None, expo=float(np.exp(rng.uniform(np.log(0.55), np.log(1.7)))), contrast=float(rng.uniform(0.6, 1.5)),
             gamma=float(rng.uniform(0.65, 1.5)), noise=float(rng.uniform(0.5, 5.0)), low=None, poster=None, ink=False,
             blur_exp=None, defocus=None, jpeg=None, vignette=None)
    if rng.random() < 0.7:  # white balance / colour cast
        g = np.exp(rng.normal(0, 0.18, 3))
        p["gains"] = [float(x) for x in np.clip(g / g[1], 0.55, 1.6)]
    if mild:  # T7t3: low light 5 % (dimmed 2-3x, weaker noise), posterise 5 % (5-8 levels, no ink), JPEG >= 30
        p["noise"] = float(rng.uniform(0.5, 3.0))
        if rng.random() < 0.05:
            p["low"] = dict(dim=float(rng.uniform(0.3, 0.5)), shot=float(rng.uniform(0.2, 0.5)), read=float(rng.uniform(1.0, 2.0)))
        if rng.random() < 0.05:
            p["poster"] = int(rng.integers(5, 9))
    elif rng.random() < 0.25:  # low light: dimmed 3-8x, shot + read noise, gained back
        p["low"] = dict(dim=float(rng.uniform(0.12, 0.35)), shot=float(rng.uniform(0.3, 1.2)), read=float(rng.uniform(1.0, 4.0)))
    if not mild and rng.random() < (0.5 if style == "cartoon" else 0.12):
        p["poster"] = int(rng.integers(3, 9))
        p["ink"] = bool(style == "cartoon" and rng.random() < 0.4)
    if rng.random() < 0.55:
        p["blur_exp"] = float(rng.uniform(0.2, 1.0))  # share of the frame time the shutter is open
    if rng.random() < 0.3:
        p["defocus"] = float(rng.uniform(0.5, 1.8))  # px at the stored (half) size
    if rng.random() < 0.4:
        p["jpeg"] = (int(rng.integers(30, 50)), int(rng.integers(50, 90))) if mild else (int(rng.integers(12, 45)), int(rng.integers(45, 85)))
    if rng.random() < 0.5:
        p["vignette"] = float(rng.uniform(0.2, 0.7))
    return p


def _line_kernel(dx, dy):
    L = float(np.hypot(dx, dy))
    if L < 0.7:
        return None
    n = int(np.ceil(L)) | 1
    k = np.zeros((n + 2, n + 2), np.float32)
    c = (n + 1) / 2
    for s in np.linspace(-0.5, 0.5, 4 * n + 1):
        x, y = c + s * dx, c + s * dy
        x0, y0 = int(np.floor(x)), int(np.floor(y))
        fx, fy = x - x0, y - y0
        for yy, xx, w in ((y0, x0, (1 - fx) * (1 - fy)), (y0, x0 + 1, fx * (1 - fy)), (y0 + 1, x0, (1 - fx) * fy), (y0 + 1, x0 + 1, fx * fy)):
            if 0 <= yy < n + 2 and 0 <= xx < n + 2:
                k[yy, xx] += w
    return k / k.sum()


def apply(img, p, R_step, fx, rng):
    """img float32 RGB (stored size); R_step the camera's rotation over the last frame (cv2 axes); fx at this size."""
    a = img.astype(np.float32)
    if p["defocus"]:
        a = cv2.GaussianBlur(a, (0, 0), p["defocus"])
    if p["blur_exp"]:
        w = cv2.Rodrigues(np.asarray(R_step, np.float64))[0].ravel()
        k = _line_kernel(fx * w[1] * p["blur_exp"], fx * w[0] * p["blur_exp"])
        if k is not None:
            a = cv2.filter2D(a, -1, k, borderType=cv2.BORDER_REFLECT)
    h, w_ = a.shape[:2]
    if p["vignette"]:
        y, x = np.mgrid[0:h, 0:w_].astype(np.float32)
        r2 = ((x - w_ / 2) / (w_ / 2)) ** 2 + ((y - h / 2) / (h / 2)) ** 2
        a = a * (1 - p["vignette"] * np.clip(r2 / 2, 0, 1))[..., None]
    a = a * p["expo"]
    if p["low"]:
        L = p["low"]
        d = np.clip(a * L["dim"], 0, 255)
        d = d + rng.normal(0, 1, d.shape) * np.sqrt(L["shot"] * d + L["read"] ** 2)
        a = np.round(np.clip(d, 0, 255)) / L["dim"]
    else:
        a = a + rng.normal(0, p["noise"], a.shape)
    if p["gains"]:
        a = a * np.asarray(p["gains"], np.float32)[None, None]
    a = 255 * (np.clip(a, 0, 255) / 255) ** p["gamma"]
    a = np.clip(128 + (a - 128) * p["contrast"], 0, 255)
    if p["poster"]:
        a = posterise(a, p["poster"])
    if p["ink"]:
        e = cv2.Canny(cv2.GaussianBlur(a.astype(np.uint8), (0, 0), 1.0), 40, 100) > 0
        a[e] = a[e] * 0.15
    if p["jpeg"]:
        q = int(rng.integers(p["jpeg"][0], p["jpeg"][1] + 1))
        a = cv2.imdecode(cv2.imencode(".jpg", np.clip(a, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_UNCHANGED).astype(np.float32)
    return np.clip(a, 0, 255).astype(np.uint8)
