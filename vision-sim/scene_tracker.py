"""Objects first, motion second, and a reason for every loss.

One frame's network gives a first division into objects. Regions are then followed from frame to
frame; what the camera's own motion cannot explain is a moving candidate. Light changes brightness,
not position, so it never counts. A target that is not found is not given up: first ask why.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch

from scene_belief import SceneBelief
from tracker import Look, Observation, apply_h, combined, homography, likeness, look_of
from train_concepts import ConceptNet

OBJECT = 1
FLOOR = 2
NET_SIZE = (90, 160)  # (width, height): upright frames, quartered


class SurfaceNet:
    def __init__(self, path: str = "models/single_w32/best.pt"):
        saved = torch.load(Path(__file__).parent / path, weights_only=False, map_location="cpu")
        self.net = ConceptNet(width=saved["width"])
        self.net.load_state_dict(saved["state"])
        self.net.eval()

    def objects(self, rgb: np.ndarray) -> np.ndarray:
        """Full-size chance that each pixel belongs to an object."""
        small = cv2.resize(rgb, NET_SIZE, interpolation=cv2.INTER_AREA)
        with torch.no_grad():
            surface, over = self.net(torch.from_numpy(small).permute(2, 0, 1)[None].float() / 255)
            chance = torch.softmax(surface, 1)[0, OBJECT].numpy()
            light = torch.sigmoid(over)[0].max(0).values.numpy()  # shade or reflection, whichever
            floor = torch.softmax(surface, 1)[0, FLOOR].numpy()
        size = (rgb.shape[1], rgb.shape[0])
        self.last_light = cv2.resize(light, size, interpolation=cv2.INTER_LINEAR)
        self.last_floor = cv2.resize(floor, size, interpolation=cv2.INTER_LINEAR)
        return cv2.resize(chance, size, interpolation=cv2.INTER_LINEAR)


@dataclass
class Region:
    u: float
    v: float
    half: int
    area: float
    look: Look
    mask: np.ndarray  # bool, full size
    moving: bool = False


@dataclass
class Trail:
    """One object followed through time, in current image coordinates."""

    u: float
    v: float
    look: Look
    start_u: float
    start_v: float
    area: float
    half: int
    vel: np.ndarray = field(default_factory=lambda: np.zeros(2))
    hits: int = 1
    misses: int = 0
    path: float = 0.0
    moving_frames: int = 0
    pixels: np.ndarray | None = None  # what it looked like, last time it stood alone
    shape: np.ndarray | None = None

    @property
    def net(self) -> float:
        return float(np.hypot(self.u - self.start_u, self.v - self.start_v))

    @property
    def speed(self) -> float:
        return float(np.hypot(*self.vel))

    def carry(self, H: np.ndarray) -> None:
        self.u, self.v = apply_h(H, self.u, self.v)
        self.start_u, self.start_v = apply_h(H, self.start_u, self.start_v)


class PointMotion:
    """Points on objects, followed one frame: does the camera explain where they went?"""

    def __init__(self, unexplained_px: float = 2.5):
        self.unexplained_px = unexplained_px
        self.previous: np.ndarray | None = None

    def update(self, gray: np.ndarray, objects: np.ndarray, H: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Current positions of points, and how far each moved beyond what the camera did."""
        empty = np.zeros((0, 2)), np.zeros(0)
        before, self.previous = self.previous, gray
        if before is None:
            return empty
        seeds = cv2.dilate(objects.astype(np.uint8), np.ones((9, 9), np.uint8)) * 255
        points = cv2.goodFeaturesToTrack(before, 300, 0.01, 5, mask=seeds, blockSize=5)
        if points is None:
            return empty
        moved, found, _ = cv2.calcOpticalFlowPyrLK(before, gray, points, None, winSize=(15, 15), maxLevel=3)
        keep = found.ravel() == 1
        old, new = points[keep].reshape(-1, 2), moved[keep].reshape(-1, 2)
        if len(old) == 0:
            return empty
        expected = cv2.perspectiveTransform(old[None].astype(np.float64), H)[0]
        return new, np.linalg.norm(new - expected, axis=1)


# 036d: which points can say anything, and how much. A point measures motion only along directions
# where the picture has more structure than the camera's own noise could make; on a plain surface
# "corners" are made by that noise, change every frame, and their flow is random. Each point is then
# tested against its own measurement error, so no fixed pixel tolerance is needed.
LAPLACE_3 = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)  # sum of squares 36


def noise_sigma(gray: np.ndarray) -> float:
    """Pixel noise of one frame, grey levels (Immerkaer's operator, median instead of mean so that
    edges and texture do not count). Pure Gaussian noise of sigma s gives |response| with median
    0.6745 * 6 s."""
    r = cv2.filter2D(gray.astype(np.float32), -1, LAPLACE_3)[1:-1, 1:-1]
    return float(np.median(np.abs(r))) / (0.6745 * 6.0)


def structure(gray: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per pixel, the summed gradient products over the tracking window (grey levels^2 per px^2)."""
    g = gray.astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    box = lambda a: cv2.boxFilter(a, -1, (window, window), normalize=False)
    return box(gx * gx), box(gx * gy), box(gy * gy)


def eig2(a, b, c):
    """Eigenvalues (large, small) and the large one's unit direction of [[a, b], [b, c]]."""
    half_tr, root = (a + c) / 2, np.sqrt(((a - c) / 2) ** 2 + b**2)
    big, small = half_tr + root, half_tr - root
    ang = 0.5 * np.arctan2(2 * b, a - c)
    return big, small, np.stack([np.cos(ang), np.sin(ang)], -1)


def _noise_ceiling(window: int, false_alarm: float, size: int = 512) -> float:
    """Largest structure eigenvalue that unit-sigma noise alone reaches, at the declared
    false-alarm rate: worked out once by drawing that noise (fixed seed)."""
    noise = np.random.default_rng(0).normal(0, 1, (size, size)).astype(np.float32)
    big, _, _ = eig2(*structure(noise, window))
    return float(np.quantile(big[window:-window, window:-window], 1 - false_alarm))



def _cell_ceiling(window: int, cell: int, false_alarm: float) -> float:
    """The same, for the STRONGEST site of a cell x cell block (036h): taking the maximum over a
    cell's ~cell^2 sites lets noise alone pass the per-site ceiling far more often than declared
    (plain_crossing: 64 of 221 points were noise, 2/3 of them followed wrongly). Worked out by drawing
    unit noise (fixed seed) and taking each cell's maximum."""
    rng = np.random.default_rng(0)
    maxima = []
    while len(maxima) < 20 / false_alarm:
        noise = rng.normal(0, 1, (1024, 1024)).astype(np.float32)
        big, _, _ = eig2(*structure(noise, window))
        b = big[window : 1024 - window, window : 1024 - window]
        n = b.shape[0] // cell
        b = b[: n * cell, : n * cell].reshape(n, cell, n, cell).max(axis=(1, 3))
        maxima.extend(b.ravel().tolist())
    return float(np.quantile(maxima, 1 - false_alarm))


BORDER_FULL = True
EXTRA_PX = 0.414  # unmodelled tracking error per point, calibrated on seed-300 still objects (036d)
# 036f: a region's own-shift measurement is right to within its stated error, or (rarely) grossly
# wrong. Calibrated by maximum likelihood on the still objects of the ten seed-300/301 worlds with the
# flow-parsing camera map (calib_mix.py): gross with probability MIX_EPS, then spread MIX_BROAD_PX.
# 036h: recalibrated in 3D (shift + growth) on data/seq036h (one simulated robot, kinematic sensor
# prior, flow parsing as the tracker had it; scratchpad calib036h.py): extra s = 0 (EXTRA_PX holds),
# 78 of 1666 still-region measurements gross.
MIX_EPS = 0.046
MIX_BROAD_PX = 21.0
NEAREST_DEPTH_M = 0.1  # declared: nothing the camera sees is nearer than this (the head's own size)


def parallax_extent(K: np.ndarray, H: np.ndarray, t: np.ndarray | None, u: float, v: float) -> np.ndarray | None:
    """Image shift at (u, v), beyond the rotation map H, of a STILL point at the nearest possible
    depth, when the camera also moved by t (metres, current camera axes: X_now = R X_before + t)."""
    if t is None:
        return None
    R = np.linalg.inv(K) @ H @ K
    ray = R @ np.linalg.inv(K) @ np.array([u, v, 1.0])
    rot = K @ ray
    near = K @ (ray * NEAREST_DEPTH_M / max(ray[2], 1e-6) + t)  # (depth measured along the axis)
    if near[2] <= 0:
        return None
    return near[:2] / near[2] - rot[:2] / rot[2]


def region_parallax(K: np.ndarray, H: np.ndarray, t: np.ndarray | None, centre: tuple) -> np.ndarray | None:
    """A still region at the nearest possible depth, the camera translating by t: its shift (at the
    centre) and its growth (outline at the radius moving outwards, px), as one 3-vector (036h)."""
    cu, cv, rad = centre
    mid = parallax_extent(K, H, t, cu, cv)
    if mid is None:
        return None
    grow = []
    for du, dv in ((rad, 0.0), (-rad, 0.0), (0.0, rad), (0.0, -rad)):
        p = parallax_extent(K, H, t, cu + du, cv + dv)
        if p is None:
            return None
        grow.append((p - mid) @ np.array([du, dv]) / max(rad, 1.0))
    return np.r_[mid, np.mean(grow)]


class PointEvidence:
    """Does the camera's motion explain where an object's own points went?

    Points: every grid site on the object's outline or inside it whose structure beats noise in at
    least one direction (an edge: one direction; a corner or texture: two). Each is followed with
    pyramidal Lucas-Kanade from where the camera's motion says it should be. Its excess is tested
    only along its measurable directions, against Var = 2 sigma^2 / lambda (Lucas-Kanade's error
    for noise sigma in both frames) plus the camera model's own error, read off the background
    points of the same frame. False-alarm rate declared: 1e-3 per point.
    """

    def __init__(self, window: int = 15, false_alarm: float = 1e-3, step: int = 3, refit: bool = False, relative: bool = False):
        self.window, self.false_alarm, self.step = window, false_alarm, step
        self.relative = relative
        self.refit = refit  # also refit the camera map on the background (a similarity), or trust H
        self.ceiling_unit = _noise_ceiling(window, false_alarm)
        from statistics import NormalDist

        z = NormalDist().inv_cdf(1 - false_alarm / 2)
        self.limit = {1: z * z, 2: -2.0 * np.log(false_alarm)}  # chi-square quantiles, 1 and 2 dof
        self.previous: np.ndarray | None = None

    def _density(self, r: np.ndarray, cov: np.ndarray) -> float:
        n = len(r)
        def g(T):
            return float(np.exp(-0.5 * r @ np.linalg.solve(T, r)) / np.sqrt((2 * np.pi) ** n * np.linalg.det(T)))
        return (1 - MIX_EPS) * g(cov) + MIX_EPS * g(cov + MIX_BROAD_PX**2 * np.eye(n))

    def log_lr(
        self, own: np.ndarray, cov: np.ndarray, claim: np.ndarray, parallax: np.ndarray | None = None, relative: bool = False
    ) -> float:
        """log P(measured | moving as claimed) - log P(measured | still), each with the gross-error
        mixture; 'still' at its best depth along the parallax segment. The gross-error part keeps one
        bad frame from saying much; a precise measurement can still be decisive on its own."""
        inv = np.linalg.inv(cov)
        nearest = np.zeros(len(own))
        if parallax is not None and parallax @ parallax > 0:
            lam = float(np.clip((parallax @ inv @ own) / (parallax @ inv @ parallax), -1.0 if relative else 0.0, 1.0))
            nearest = lam * parallax
        return float(np.log(self._density(own - claim, cov) + 1e-300) - np.log(self._density(own - nearest, cov) + 1e-300))

    def still_or_moving(
        self, own: np.ndarray, cov: np.ndarray, claim: np.ndarray, parallax: np.ndarray | None = None, relative: bool = False
    ) -> bool | None:
        """Moving (False) when no still explanation stands at the declared false-alarm rate,
        whatever was claimed; still (True) when one stands and the claimed motion is rejected;
        otherwise None (the measurement cannot tell the two apart).

        A still thing does not stay put in the picture when the camera also translates: it slides
        along the parallax direction by f |t| / depth. `parallax` is that shift at the nearest
        possible depth, so the still explanations are the segment from 0 (far) to `parallax`."""
        inv = np.linalg.inv(cov)
        nearest = np.zeros(len(own))
        if parallax is not None and parallax @ parallax > 0:
            # against its surroundings, which may be nearer or farther: the segment runs both ways
            lam = float(np.clip((parallax @ inv @ own) / (parallax @ inv @ parallax), -1.0 if relative else 0.0, 1.0))
            nearest = lam * parallax
        off0 = own - nearest
        if off0 @ inv @ off0 > self.limit[2]:
            return False
        off = own - claim
        return True if off @ inv @ off > self.limit[2] else None

    def _sites(self, gray, region, sigma):
        a, b, c = structure(gray, self.window)
        big, small, d_big = eig2(a, b, c)
        ceiling = self.ceiling_unit * sigma**2
        h, w = gray.shape
        r = self.window if BORDER_FULL else self.window // 2 + 1  # (036d A/B)
        ys, xs = np.mgrid[r : h - r : self.step, r : w - r : self.step]
        ys, xs = ys.ravel(), xs.ravel()
        keep = (region[ys, xs] > 0) & (big[ys, xs] > ceiling)
        ys, xs = ys[keep], xs[keep]
        two = small[ys, xs] > ceiling
        return xs, ys, big[ys, xs], small[ys, xs], d_big[ys, xs], two

    def _follow(self, before, gray, xs, ys, H):
        old = np.stack([xs, ys], 1).astype(np.float32)
        expected = cv2.perspectiveTransform(old[None].astype(np.float64), H)[0].astype(np.float32)
        new, found, _ = cv2.calcOpticalFlowPyrLK(
            before, gray, old, expected.copy(), winSize=(self.window, self.window), maxLevel=3,
            flags=cv2.OPTFLOW_USE_INITIAL_FLOW, minEigThreshold=1e-6,
        )
        return (new - expected), found.ravel() == 1

    def update(self, gray: np.ndarray, region: np.ndarray, H: np.ndarray, others: np.ndarray | None = None) -> dict | None:
        """Per point: explained by the camera or not. None when nothing could be measured."""
        before, self.previous = self.previous, gray
        if before is None or region is None or not region.any():
            return None
        return self.measure(before, gray, region, H, others)

    def _fit(self, before, gray, sites, H, sigma, centre=None):
        """Common image motion of a set of sites (beyond H), its covariance (block jackknife over
        window-sized blocks, never below the pixel-noise covariance), or (None, None).

        With `centre` = (cu, cv, radius): shift AND growth about the centre (036h: what comes nearer
        swells without moving its centre). Growth is stated as how far the outline at `radius` moves
        outwards (px), so all three numbers are pixels. Declared physical bound, as a prior: in one
        frame a thing cannot grow by its own size (it would reach the camera), sd = radius."""
        xs, ys, big, small, d_big, two = sites
        if len(xs) == 0:
            return None, None, None
        e, ok = self._follow(before, gray, xs, ys, H)
        if ok.sum() < 3:
            return None, None, None
        d_small = np.stack([-d_big[:, 1], d_big[:, 0]], 1)
        n_big, n_small = (e * d_big).sum(1), (e * d_small).sum(1)
        two_ok = two[ok]
        A = np.concatenate([d_big[ok], d_small[ok][two_ok]])
        prior = None
        pts = np.stack([xs, ys], 1)[ok].astype(float)
        if centre is not None:
            cu, cv, rad = centre
            rel = np.concatenate([pts, pts[two_ok]]) - np.array([cu, cv])
            A = np.c_[A, (A * rel).sum(1) / max(rad, 1.0)]
            prior = np.diag([0.0, 0.0, 1.0 / max(rad, 1.0) ** 2])
        y = np.concatenate([n_big[ok], n_small[ok][two_ok]])
        v = np.concatenate([2 * sigma**2 / big[ok], 2 * sigma**2 / np.maximum(small[ok][two_ok], 1e-9)]) + EXTRA_PX**2
        pidx = np.concatenate([np.arange(ok.sum()), np.arange(ok.sum())[two_ok]])
        xy = np.stack([xs, ys], 1)[ok]
        use = np.ones(len(y), bool)
        own, cov = None, None
        add = prior if prior is not None else 0.0
        for _ in range(4):
            W = 1 / v[use]
            info = (A[use] * W[:, None]).T @ A[use] + add
            if np.linalg.cond(info) > 1e8:
                return None, None, xy
            cov = np.linalg.inv(info)
            own = cov @ ((A[use] * W[:, None]).T @ y[use])
            nxt = (y - A @ own) ** 2 / v <= self.limit[1]
            if nxt.sum() < 3:
                break
            use = nxt
        # points one window apart share pixels: not independent. Leave out one window-sized block at
        # a time; if one block alone fixes a direction, that direction is not measured.
        rb = ((xy[:, 0] // self.window) * 10000 + xy[:, 1] // self.window)[pidx]
        blocks = np.unique(rb[use])
        if len(blocks) < 2:
            return None, None, xy
        outs = []
        for b in blocks:
            keep = use & (rb != b)
            W = 1 / v[keep]
            info = (A[keep] * W[:, None]).T @ A[keep] + add
            if np.linalg.cond(info) > 1e8:
                return None, None, xy
            outs.append(np.linalg.solve(info, (A[keep] * W[:, None]).T @ y[keep]))
        outs = np.array(outs)
        dev = outs - outs.mean(0)
        return own, cov + (len(outs) - 1) / len(outs) * dev.T @ dev, xy

    def measure(
        self, before: np.ndarray, gray: np.ndarray, region: np.ndarray, H: np.ndarray, others: np.ndarray | None = None,
        map_cov: np.ndarray | None = None,
    ) -> dict | None:
        """The region's own image shift between two frames: `region` lies in `before`, H maps
        `before` to `gray`.

        Edges belong to the surface in front. `others`: pixels whose edges may not be the region's
        own: other objects (either may be in front until the order is known), shadows and reflections
        (a shadow's edge is the light's, not the surface's). A point whose window touches them says
        nothing. Nor do points within a window of the picture's edge.

        Measured against the region's surroundings (a ring of still-looking background around it,
        the same rule for its points): the camera map's error is much the same over a small area and
        cancels, so its size need not be guessed. Without a usable ring, against H alone, with the
        camera map's error read off far background points."""
        if region is None or not region.any():
            return None
        region = region.astype(np.uint8)
        sigma = max(noise_sigma(before), 0.5)
        kernel = np.ones((self.window, self.window), np.uint8)
        bad = np.zeros_like(region)
        if others is not None:
            bad = cv2.dilate((others.astype(bool) & (region == 0)).astype(np.uint8), kernel)
        outline = cv2.dilate(region, np.ones((3, 3), np.uint8)) & (bad == 0)
        ys_, xs_ = np.nonzero(region)
        centre = (float(xs_.mean()), float(ys_.mean()), float(np.sqrt(len(xs_) / np.pi)))
        own, cov, xy = self._fit(before, gray, self._sites(before, outline, sigma), H, sigma, centre)
        if own is None:
            return None
        grown = cv2.dilate(region, kernel)
        ring = cv2.dilate(region, np.ones((3 * self.window, 3 * self.window), np.uint8)) & (grown == 0) & (bad == 0)
        r_own = None
        if self.relative:  # 036d: tried; its ring is mostly floor at many depths, a poor reference
            r_own, r_cov, _ = self._fit(before, gray, self._sites(before, ring, sigma), H, sigma)
        if r_own is not None:
            r3, c3 = np.r_[r_own, 0.0], np.zeros((3, 3))
            c3[:2, :2] = r_cov
            return {"own": own - r3, "cov": cov + c3, "relative": True, "xy": xy, "sigma": sigma, "centre": centre}
        if map_cov is not None:  # the camera map's own error, as its estimator states it (036e)
            mc = np.zeros((3, 3))
            mc[:2, :2] = map_cov  # (it shifts; its share in growth is negligible)
            return {"own": own, "cov": cov + mc, "relative": False, "xy": xy, "sigma": sigma, "centre": centre}
        away = (cv2.dilate(region, np.ones((31, 31), np.uint8)) == 0) & (bad == 0)
        bx, by, bbig, _, bdir, _ = self._sites(before, away.astype(np.uint8), sigma)
        model_var = 0.0
        if len(bx) >= 20:
            pick = np.argsort(-bbig)[:200]
            e, ok = self._follow(before, gray, bx[pick], by[pick], H)
            if ok.sum() >= 10:
                along = np.abs((e * bdir[pick]).sum(1))[ok]
                noise = 2 * sigma**2 / bbig[pick][ok]
                model_var = max(0.0, (1.4826 * float(np.median(along))) ** 2 - float(np.median(noise)))
        mv = np.diag([model_var, model_var, 0.0])
        return {"own": own, "cov": cov + mv, "relative": False, "xy": xy, "sigma": sigma, "centre": centre}


class SceneTracker:
    def __init__(
        self,
        K: np.ndarray,
        object_cut: float = 0.5,
        min_area: int = 40,
        match_score: float = 0.5,
        moving_needed: int = 4,
        inside_match: float = 0.7,
        inside_colour: float = 0.6,
        give_up_frames: int = 45,
        still_frames: int = 45,
        still_pixels: float = 8.0,
    ):
        self.K = K
        self.net = SurfaceNet()
        self.object_cut = object_cut
        self.min_area = min_area
        self.match_score = match_score
        self.moving_needed = moving_needed
        self.points = PointMotion()
        self.inside_match = inside_match
        self.inside_colour = inside_colour
        self.give_up_frames = give_up_frames
        self.still_frames = still_frames
        self.still_pixels = still_pixels
        self.trails: list[Trail] = []
        self.target: Trail | None = None
        self.first_look: Look | None = None
        self.state = "search"  # search, tracked, out_of_view, hidden, faint
        self.missing = 0
        self.motion: list[tuple[float, float]] = []
        self.belief = SceneBelief()
        self.drops: dict[str, int] = {}
        self.object_mask: np.ndarray | None = None
        self.make_follower = None
        self.motion_marks = None
        self.follower = None
        self.u = self.v = 0.0
        self.half = 0
        self.vel = np.zeros(2)

    @property
    def tracking(self) -> bool:
        return self.target is not None and self.state == "tracked"

    @property
    def candidates(self) -> list[Trail]:
        return self.trails

    @property
    def still_looking(self) -> tuple[float, float] | None:
        return (self.u, self.v) if self.target is not None and self.state != "tracked" else None

    def _count(self, reason: str) -> None:
        self.drops[reason] = self.drops.get(reason, 0) + 1

    def reject(self, reason: str = "floor") -> None:
        self._count(reason)
        self.trails = [t for t in self.trails if t is not self.target]
        self.target = None
        self.state = "search"

    def _regions(self, rgb: np.ndarray, H: np.ndarray) -> list[Region]:
        """The network's objects, split where part of one moves and part of it does not."""
        chance = self.net.objects(rgb)
        solid = chance > self.object_cut
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        points, excess = self.points.update(gray, solid, H)
        h, w = solid.shape
        inside = (0 <= points[:, 0]) & (points[:, 0] < w) & (0 <= points[:, 1]) & (points[:, 1] < h)
        points, excess = points[inside], excess[inside]
        split = solid.copy()
        moving_points = np.zeros((h, w), np.uint8)
        for (x, y), e in zip(points.astype(int), excess):
            if e > self.points.unexplained_px:
                cv2.circle(moving_points, (int(x), int(y)), 9, 1, -1)
        count, labels = cv2.connectedComponents(solid.astype(np.uint8))
        for i in range(1, count):
            mine = labels == i
            ys, xs = points[:, 1].astype(int), points[:, 0].astype(int)
            on = mine[ys, xs]
            still = (excess[on] <= self.points.unexplained_px).sum()
            going = (excess[on] > self.points.unexplained_px).sum()
            if still >= 5 and going >= 4:
                # Part of it stays and part of it goes: two things, not one.
                edge = cv2.dilate((mine & (moving_points > 0)).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                near_still = np.zeros((h, w), np.uint8)
                for (x, y), e in zip(points[on].astype(int), excess[on]):
                    if e <= self.points.unexplained_px:
                        cv2.circle(near_still, (int(x), int(y)), 6, 1, -1)
                split[mine & edge & (cv2.dilate(near_still, np.ones((3, 3), np.uint8)) > 0)] = False
                split[mine & (cv2.morphologyEx(edge.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0)] = False
        count, labels, stats, centroids = cv2.connectedComponentsWithStats(split.astype(np.uint8))
        regions = []
        for i in range(1, count):
            area = float(stats[i, cv2.CC_STAT_AREA])
            if area < self.min_area:
                continue
            x, y, w, h = stats[i, :4]
            mask = labels == i
            look = look_of(rgb[y : y + h, x : x + w], mask[y : y + h, x : x + w].astype(np.uint8))
            on = mask[points[:, 1].astype(int).clip(0, mask.shape[0] - 1), points[:, 0].astype(int).clip(0, mask.shape[1] - 1)]
            moving = on.sum() >= 3 and (excess[on] > self.points.unexplained_px).mean() >= 0.5
            regions.append(Region(float(centroids[i][0]), float(centroids[i][1]), int(max(w, h) / 2) + 1, area, look, mask, bool(moving)))
        return regions

    def _remember_pixels(self, trail: Trail, region: Region, rgb: np.ndarray) -> None:
        ys, xs = np.nonzero(region.mask)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        trail.pixels = rgb[y0:y1, x0:x1].copy()
        trail.shape = region.mask[y0:y1, x0:x1].astype(np.float32)

    def _find_inside(self, trail: Trail, regions: list[Region], rgb: np.ndarray) -> Region | None:
        """It has no region of its own: is it part of a bigger one? Look for it by its own pixels."""
        if trail.pixels is None or not (trail is self.target or trail.moving_frames > 0):
            return None  # a still object is where the camera's motion says; nothing to search for
        th, tw = trail.pixels.shape[:2]
        reach = trail.half * 3 + 60 + 2 * trail.speed
        best, best_match = None, self.inside_match
        for region in regions:
            if region.area < 1.3 * trail.area or np.hypot(region.u - trail.u, region.v - trail.v) > reach + region.half:
                continue
            ys, xs = np.nonzero(region.mask)
            pad = 8
            x0, x1 = max(0, xs.min() - pad), min(rgb.shape[1], xs.max() + pad + 1)
            y0, y1 = max(0, ys.min() - pad), min(rgb.shape[0], ys.max() + pad + 1)
            if x1 - x0 <= tw or y1 - y0 <= th:
                continue
            mask = np.dstack([trail.shape] * 3)
            result = np.nan_to_num(cv2.matchTemplate(rgb[y0:y1, x0:x1], trail.pixels, cv2.TM_CCOEFF_NORMED, mask=mask), posinf=0.0, neginf=0.0)
            _, match, _, spot = cv2.minMaxLoc(result)
            if match < best_match:
                continue
            px, py = x0 + spot[0], y0 + spot[1]
            cut = np.zeros(rgb.shape[:2], bool)
            cut[py : py + th, px : px + tw] = trail.shape > 0
            cut &= region.mask
            if cut.sum() < 0.5 * trail.area:
                continue
            area = float(cut.sum())
            cy, cx = np.nonzero(cut)
            look = look_of(rgb[cy.min() : cy.max() + 1, cx.min() : cx.max() + 1], cut[cy.min() : cy.max() + 1, cx.min() : cx.max() + 1].astype(np.uint8))
            if likeness(look, trail.look)[0] < self.inside_colour:
                continue  # the pattern fits but it is not the same colour: not the same thing
            best = Region(float(cx.mean()), float(cy.mean()), trail.half, area, look, cut, region.moving)
            best_match = match
        return best

    def _fit(self, trail: Trail, region: Region, reach: float) -> float:
        pred_u, pred_v = trail.u + trail.vel[0], trail.v + trail.vel[1]
        away = float(np.hypot(region.u - pred_u, region.v - pred_v))
        if away > reach:
            return 0.0
        return combined(*likeness(region.look, trail.look), float(np.exp(-((away / max(reach * 0.6, 1.0)) ** 2))))

    def _follow(self, regions: list[Region], rgb: np.ndarray) -> dict[int, Region]:
        """Pair trails with this frame's regions, the target first, best fits first."""
        taken: set[int] = set()
        paired: dict[int, Region] = {}
        order = sorted(self.trails, key=lambda t: t is not self.target)
        for trail in order:
            reach = trail.half * 2.0 + 40 + 2 * trail.speed
            fits = [(self._fit(trail, r, reach), i) for i, r in enumerate(regions) if i not in taken]
            if not fits:
                continue
            score, i = max(fits)
            if score >= self.match_score:
                taken.add(i)
                paired[id(trail)] = regions[i]
                self._remember_pixels(trail, regions[i], rgb)
        for trail in order:
            if id(trail) not in paired:
                inside = self._find_inside(trail, regions, rgb)
                if inside is not None:
                    paired[id(trail)] = inside
                    self._count("found_inside")
        for trail in self.trails:
            region = paired.get(id(trail))
            if region is None:
                trail.misses += 1
                continue
            moved = np.array([region.u - trail.u, region.v - trail.v])
            trail.vel = moved if trail.hits == 1 else 0.6 * trail.vel + 0.4 * moved
            trail.path += float(np.hypot(*moved))
            trail.u, trail.v = region.u, region.v
            trail.look = trail.look.blended(region.look, 0.2)
            trail.area, trail.half = region.area, region.half
            trail.hits += 1
            trail.misses = 0
            trail.moving_frames = trail.moving_frames + 1 if region.moving else max(0, trail.moving_frames - 1)
        for i, region in enumerate(regions):
            if i not in taken:
                self.trails.append(Trail(region.u, region.v, region.look, region.u, region.v, region.area, region.half))
        self.trails = [t for t in self.trails if t.misses <= 3 or t is self.target]
        return paired

    def _moving(self) -> list[Trail]:
        """What the camera cannot explain: it went somewhere, mostly in one direction."""
        ranked = [t for t in self.trails if t.moving_frames >= self.moving_needed and t.misses == 0]
        return sorted(ranked, key=lambda t: t.speed, reverse=True)

    def _lock(self, trail: Trail, rgb: np.ndarray, region: Region | None) -> None:
        self.target, self.first_look, self.state = trail, trail.look, "tracked"
        self.missing = 0
        self.motion = []
        self.belief.reset()
        if self.make_follower is not None:
            self.follower = self.make_follower()
            side = 2 * trail.half + 1
            box = (max(0, int(trail.u) - trail.half), max(0, int(trail.v) - trail.half), side, side)
            self.follower.init(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), box)

    def _follower_spot(self, rgb: np.ndarray) -> tuple[float, float] | None:
        if self.follower is None:
            return None
        found, box = self.follower.update(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        if not found or self.follower.getTrackingScore() < 0.6:
            return None
        return box[0] + box[2] / 2, box[1] + box[3] / 2

    def _why_missing(self, rgb: np.ndarray, regions: list[Region], spot) -> str:
        """Not found. Why? The answer decides what to do next, not the fact of the miss."""
        h, w = rgb.shape[:2]
        if not (-5 <= self.u < w + 5 and -5 <= self.v < h + 5):
            return "out_of_view"
        x, y = int(np.clip(self.u, 0, w - 1)), int(np.clip(self.v, 0, h - 1))
        for region in regions:
            if region.mask[y, x] and region.area > 1.8 * self.target.area:
                return "hidden"  # something bigger stands where it should be
        return "faint"

    def update(self, rgb, R_prev_to_curr, detect=True, H=None, blobs=None, up=None, object_map=None, fovea=None) -> Observation:
        H = homography(self.K, R_prev_to_curr) if H is None else H
        self.belief.new_frame()
        self.object_mask = None
        for trail in self.trails:
            trail.carry(H)
        regions = self._regions(rgb, H)
        paired = self._follow(regions, rgb)
        if self.target is None:
            moving = self._moving()
            if detect and moving:
                self._lock(moving[0], rgb, paired.get(id(moving[0])))
            else:
                return Observation("acquire")
        spot = self._follower_spot(rgb)
        region = paired.get(id(self.target))
        trail = self.target
        if region is not None:
            self.state, self.missing = "tracked", 0
            self.u, self.v, self.half, self.vel = trail.u, trail.v, trail.half, trail.vel
            self.object_mask = region.mask.astype(np.uint8)
            self.motion = (self.motion + [tuple(trail.vel)])[-self.still_frames :]
            walked = np.cumsum(self.motion, axis=0)
            if len(self.motion) == self.still_frames and np.hypot(*walked.T).max() < self.still_pixels:
                self._count("still")
                self.trails.remove(trail)
                self.target, self.state = None, "search"
                return Observation("acquire")
            self.belief.step()
            return Observation("track", self.u, self.v, 1.0, self.half)
        # Not found: keep believing in it, and find out why.
        self.missing += 1
        self.u, self.v = trail.u + trail.vel[0], trail.v + trail.vel[1]
        trail.u, trail.v = self.u, self.v
        trail.vel = trail.vel * 0.95
        self.vel = trail.vel
        self.state = self._why_missing(rgb, regions, spot)
        self._count(self.state)
        if spot is not None and self.state == "faint":
            self.u, self.v = float(spot[0]), float(spot[1])
            trail.u, trail.v = self.u, self.v
        if self.missing >= self.give_up_frames:
            self._count("gone")
            self.trails = [t for t in self.trails if t is not trail]
            self.target, self.state = None, "search"
            return Observation("acquire")
        return Observation("acquire", score=0.0)
