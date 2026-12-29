"""The target's outline, kept as a polygon and rebuilt from every new frame.

Carrying only predicts. The polygon may leave the picture and come back. Each frame it is tried at
nearby positions and sizes, judged around the outline by sector, then every point moves to a real
edge of this frame if inside and outside support it. Points with no such edge keep the prediction.
"""

from __future__ import annotations

import cv2
import numpy as np

import motion_evidence as ME

SECTORS = 8
POINTS = 96


def chroma(rgb: np.ndarray) -> np.ndarray:
    """Colour without light: shade and highlight change brightness, much less the mix."""
    soft = cv2.GaussianBlur(rgb, (5, 5), 0).astype(np.float32) + 1.0
    return soft[..., :2] / soft.sum(axis=2, keepdims=True)


def resample(poly: np.ndarray, n: int = POINTS) -> np.ndarray:
    closed = np.vstack([poly, poly[:1]])
    lengths = np.hypot(*np.diff(closed, axis=0).T)
    along = np.concatenate([[0], np.cumsum(lengths)])
    if along[-1] <= 0:
        return poly[:1].repeat(n, axis=0)
    wanted = np.linspace(0, along[-1], n, endpoint=False)
    return np.stack([np.interp(wanted, along, closed[:, i]) for i in (0, 1)], axis=1)


def crosses_itself(poly: np.ndarray) -> bool:
    a, b = poly, np.roll(poly, -1, axis=0)
    d = b - a
    n = len(poly)
    cross = lambda u, v: u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]
    r = a[None, :, :] - a[:, None, :]
    den = cross(d[:, None, :], d[None, :, :])
    with np.errstate(divide="ignore", invalid="ignore"):
        t = cross(r, d[None, :, :]) / den
        u = cross(r, d[:, None, :]) / den
    i, j = np.indices((n, n))
    gap = np.minimum((j - i) % n, (i - j) % n)
    return bool(np.any((gap > 1) & (t > 0) & (t < 1) & (u > 0) & (u < 1)))


def simple(poly: np.ndarray) -> np.ndarray:
    """An outline that crosses itself has no inside; its outer boundary is the outline."""
    if not crosses_itself(poly):
        return poly
    low = np.floor(poly.min(axis=0)).astype(int) - 2
    size = np.ceil(poly.max(axis=0)).astype(int) - low + 3
    canvas = np.zeros((size[1] + 2, size[0] + 2), np.uint8)
    cv2.polylines(canvas[1:-1, 1:-1], [(poly - low).round().astype(np.int32)], True, 1)
    outside = canvas.copy()
    cv2.floodFill(outside, None, (0, 0), 2)
    filled = (outside != 2).astype(np.uint8)[1:-1, 1:-1]
    contours, _ = cv2.findContours(filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return resample(max(contours, key=len).reshape(-1, 2).astype(np.float64) + low)


def centre_all_fit(poly: np.ndarray, s: float, move: np.ndarray) -> np.ndarray:
    centre = poly.mean(axis=0)
    return centre + s * (poly - centre) + move


def outward_normals(poly: np.ndarray) -> np.ndarray:
    tangent = np.roll(poly, -2, axis=0) - np.roll(poly, 2, axis=0)
    normal = np.stack([tangent[:, 1], -tangent[:, 0]], axis=1)
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-3)
    x, y = poly.T
    signed_area = 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)
    return normal if signed_area > 0 else -normal


class CarriedMask:
    def __init__(self, mask: np.ndarray, rgb: np.ndarray, reach: int = 24, warp_sd: float = 1.2, fps: float = 15.0, max_speed: float = 64.0):
        """warp_sd: standard error per frame of the camera map handed to update(), in pixels (the gyro
        spec, 0.5 deg/s per axis at 532 px focal length, gives about 1.2); fps: frames per second;
        max_speed: the fastest image motion to be followed, px/frame (64 at 15 fps is ~1000 px/s, a
        ball thrown past close to the robot; to be measured on the robot)."""
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        self.poly = resample(max(contours, key=len).reshape(-1, 2).astype(np.float64))
        self.shape = mask.shape
        self.reach = reach
        self.flow = np.zeros(2)
        own = chroma(rgb)[mask > 0]
        self.colour = np.median(own, axis=0)
        self.spread = max(0.012, float(np.percentile(np.linalg.norm(own - self.colour, axis=1), 90)))
        self.state, self.note, self.score, self.weak = "seen", "started", 1.0, 0
        self.previous = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        self.previous_rgb = rgb
        self.warp_var, self.wait, self.max_speed = warp_sd**2, int(round(fps)), max_speed  # an undecided thing is watched 1 s at most
        # Proven: the outline is on the object it started on. Lost and then placed on something
        # found again, it is unproven until that thing is seen to move by itself.
        self.proven = True
        self.held: np.ndarray | None = None  # where it was last believed to be, while unproven
        self.held_age = 0  # frames since held was last seen there
        # While unproven, the frame it was first found in (picture, map to now, frames since):
        # motion too slow to show in one frame adds up, and shows against it.
        self.reference: list | None = None

    @property
    def mask(self) -> np.ndarray:
        """What is claimed as the object this frame. Nothing while it is only predicted."""
        if self.state != "seen":
            return np.zeros(self.shape, bool)
        return self.predicted_mask

    @property
    def predicted_mask(self) -> np.ndarray:
        canvas = np.zeros(self.shape, np.uint8)
        cv2.fillPoly(canvas, [self.poly.round().astype(np.int32)], 1)
        return canvas > 0

    def _belongs(self, colours: np.ndarray) -> np.ndarray:
        return np.exp(-((np.linalg.norm(colours - self.colour, axis=-1) / (1.5 * self.spread)) ** 2))

    def _sides(self, colour_map, at, normal, gap=3):
        h, w = self.shape
        x, y = at[:, 0], at[:, 1]
        inner = colour_map[np.clip((y - gap * normal[:, 1]).astype(int), 0, h - 1), np.clip((x - gap * normal[:, 0]).astype(int), 0, w - 1)]
        outer = colour_map[np.clip((y + gap * normal[:, 1]).astype(int), 0, h - 1), np.clip((x + gap * normal[:, 0]).astype(int), 0, w - 1)]
        return self._belongs(inner), 1 - self._belongs(outer)

    def _judge(self, poly, normal, centre, lab, distance):
        h, w = self.shape
        seen = (poly[:, 0] >= 4) & (poly[:, 0] < w - 4) & (poly[:, 1] >= 4) & (poly[:, 1] < h - 4)
        if seen.sum() < 12:
            return -1.0, 0
        at, n = poly[seen], normal[seen]
        near = np.exp(-((distance[at[:, 1].astype(int), at[:, 0].astype(int)] / 2.5) ** 2))
        inside, outside = self._sides(lab, at, n)
        each = 0.4 * near + 0.3 * inside + 0.3 * outside
        angles = np.arctan2(*(at - centre).T[::-1])
        sector = ((angles + np.pi) / (2 * np.pi) * SECTORS).astype(int) % SECTORS
        total, count = np.bincount(sector, weights=each, minlength=SECTORS), np.bincount(sector, minlength=SECTORS)
        use = count >= 2
        return (float((total[use] / count[use]).mean()), int(use.sum())) if use.any() else (-1.0, 0)

    def _inside_member(self, poly: np.ndarray, colour_map: np.ndarray) -> float:
        """How much what the outline holds in view looks like the object, 0..1."""
        canvas = np.zeros(self.shape, np.uint8)
        cv2.fillPoly(canvas, [poly.round().astype(np.int32)], 1)
        return float(self._belongs(colour_map[canvas > 0]).mean()) if canvas.any() else 0.0

    def _inside_region(self, poly: np.ndarray, colour_map: np.ndarray) -> np.ndarray:
        """The pixels in view the outline holds that look like the object."""
        canvas = np.zeros(self.shape, np.uint8)
        cv2.fillPoly(canvas, [poly.round().astype(np.int32)], 1)
        return (canvas > 0) & (self._belongs(colour_map) > 0.5)

    def _motion(self, poly: np.ndarray, rgb: np.ndarray, before: np.ndarray, H: np.ndarray, frames: int, tests: int = 1):
        """Did what `poly` outlines in `rgb` move against the world since `before` (H: before -> now,
        `frames` apart)? Returns (moved, shift per frame, measured). Only a window around it is used."""
        h, w = self.shape
        reach = self.max_speed if frames == 1 else 2 * self.reach  # one frame: any speed it may have
        pad = int(reach) + 8
        x0, y0 = np.maximum(np.floor(poly.min(axis=0)).astype(int) - pad, 0)
        x1, y1 = np.minimum(np.ceil(poly.max(axis=0)).astype(int) + pad, [w, h])
        if x1 - x0 < 8 or y1 - y0 < 8:
            return False, np.zeros(2), False
        shift = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], float)
        Hc = shift @ H
        now = rgb[y0:y1, x0:x1]
        earlier = cv2.warpPerspective(before, Hc, (x1 - x0, y1 - y0))
        valid = cv2.warpPerspective(np.ones(before.shape[:2], np.uint8), Hc, (x1 - x0, y1 - y0), flags=cv2.INTER_NEAREST) > 0
        fn, fb = ME.features(now), ME.features(earlier)
        sigma = ME.noise_levels(fn, fb, valid)
        own_now, own_before = self._belongs(chroma(now)) > 0.5, self._belongs(chroma(earlier)) > 0.5
        local = poly - (x0, y0)
        inside = np.zeros(own_now.shape, np.uint8)
        cv2.fillPoly(inside, [local.round().astype(np.int32)], 1)
        prior = ME.coarse_shift(own_now & (inside > 0), own_before & valid, inside > 0, int(reach))
        result = ME.side_motion(local, fn, fb, own_now, own_before & valid, valid, sigma, reach=self.reach, prior=prior)
        if result is None:
            return False, np.zeros(2), False
        v, cov, _ = result
        return ME.moved(v, cov, self.warp_var * frames, tests), v / frames, True

    def _moving_places(self, grey: np.ndarray, H: np.ndarray, colour_map: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
        """Where something of the object's colour really moved since the last frame: places to look again.

        Frame difference shows only what changed. An object of one colour changes at its leading and
        trailing strips, not inside, so the change only says where; how much of it there is comes
        from this frame: the connected region of its colour holding the changed pixels.
        Change also comes from a still thing being uncovered (by the camera's motion, or from behind
        something nearer). So a region counts only if it moved itself, or was not there last frame:
        then it is new, and only a candidate until it is seen to move.
        Returns each region, the shift that carries last frame's region onto it, and whether it is new.
        """
        if self.previous is None:
            return []
        h, w = self.shape
        before = cv2.warpPerspective(self.previous, H, (w, h))
        seen = cv2.warpPerspective(np.full((h, w), 255, np.uint8), H, (w, h)) > 0
        difference = cv2.absdiff(grey, before)
        # Most of the picture did not move: its difference is the noise floor. Well above it is change.
        floor = float(np.median(difference[seen])) + 1.0
        changed = (difference > 6 * floor) & cv2.erode(seen.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
        own_now = self._belongs(colour_map) > 0.5  # more like the object than not
        count, regions, stats, _ = cv2.connectedComponentsWithStats(own_now.astype(np.uint8))
        hit = np.unique(regions[changed & own_now])
        low = np.floor(self.poly.min(axis=0)).astype(int)
        size = np.ceil(self.poly.max(axis=0)).astype(int) - low + 2
        canvas = np.zeros((size[1], size[0]), np.uint8)
        cv2.fillPoly(canvas, [(self.poly - low).round().astype(np.int32)], 1)
        area = max(1.0, float(canvas.sum()))  # what the outline holds, in view or not
        here = self.poly.mean(axis=0)
        places = []
        for i in hit[hit > 0]:
            x, y, bw, bh, n = stats[i]
            moved = int((changed & (regions == i)).sum())
            if moved < 12:
                continue
            # Cut by the frame border, it shows only part of itself: then only "not much bigger" applies.
            clipped = x <= 1 or y <= 1 or x + bw >= w - 1 or y + bh >= h - 1
            if n > 3.0 * area or (not clipped and n < 0.2 * area):
                continue
            region = regions == i
            if np.hypot(*(np.array([x + bw / 2, y + bh / 2]) - here)) > 4 * np.sqrt(area) + 40:
                continue
            contours, _ = cv2.findContours(region.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            outline = resample(max(contours, key=len).reshape(-1, 2).astype(np.float64))
            moved, step, measured = self._motion(outline, self.rgb_now, self.previous_rgb, H, 1)
            if moved or not measured:
                # Moved: a place to look. Not measurable (e.g. just come into view): only a candidate.
                places.append((region, step if moved else np.zeros(2), not moved))
        return places

    def _look_again(self, grey, H, colour_map, distance, elsewhere_than: np.ndarray | None = None) -> bool:
        """Lost: try the outline where moving things of its colour are, before believing it gone."""
        h, w = self.shape
        sampled = self.poly[::2]
        normal = outward_normals(sampled)
        centre = sampled.mean(axis=0)
        area = max(1.0, abs(0.5 * float(np.sum(sampled[:, 0] * np.roll(sampled[:, 1], -1) - np.roll(sampled[:, 0], -1) * sampled[:, 1]))))
        best, best_score = None, 0.6
        for region, step, new in self._moving_places(grey, H, colour_map):
            if elsewhere_than is not None and new:
                continue  # while waiting on one thing, only something shown to move counts (there or elsewhere)
            ys, xs = np.nonzero(region)
            r_lo, r_hi = np.array([xs.min(), ys.min()]), np.array([xs.max(), ys.max()])
            cut_x, cut_y = r_lo[0] <= 1 or r_hi[0] >= w - 2, r_lo[1] <= 1 or r_hi[1] >= h - 2
            # Size may have changed while it was lost (nearer, farther). Whole in view: its area says
            # how much; cut by the border: the side running along the border is whole.
            span = sampled.max(axis=0) - sampled.min(axis=0) + 1
            if not (cut_x or cut_y):
                guess = np.sqrt(len(xs) / area)
            elif cut_x and not cut_y:
                guess = (r_hi[1] - r_lo[1] + 1) / span[1]
            elif cut_y and not cut_x:
                guess = (r_hi[0] - r_lo[0] + 1) / span[0]
            else:
                guess = 1.0
            scales = sorted({1.0, float(np.clip(guess, np.sqrt(0.2), np.sqrt(3.0)))})
            for sc in scales:
                shaped = centre + sc * (sampled - centre)
                lo, hi = shaped.min(axis=0), shaped.max(axis=0)
                # A region cut by the border has a biased centre; its sides away from the border are real.
                anchors = [
                    np.array([xs.mean(), ys.mean()]) - centre,
                    np.array([r_lo[0] - lo[0], ys.mean() - centre[1]]),
                    np.array([r_hi[0] - hi[0], ys.mean() - centre[1]]),
                    np.array([xs.mean() - centre[0], r_lo[1] - lo[1]]),
                    np.array([xs.mean() - centre[0], r_hi[1] - hi[1]]),
                ]
                for anchor in anchors:
                    for dy in range(-8, 9, 4):
                        for dx in range(-8, 9, 4):
                            move = anchor + (dx, dy)
                            score, sectors = self._judge(shaped + move, normal, centre + move, colour_map, distance)
                            if score > best_score and sectors >= 3:
                                # As in the fit: edges around it are not enough, what it holds in view must be the object.
                                score = min(score, self._inside_member(centre + sc * (self.poly - centre) + move, colour_map))
                                if score > best_score:
                                    best, best_score, best_step, best_new, best_scale = move, score, step, new, sc
        if best is None:
            return False
        if self.held is None:
            self.held, self.held_age = self.poly.copy(), 0  # where it was believed to be, should what was found not be it
        self.poly = centre + best_scale * (self.poly - centre) + best
        self._trim_thin(colour_map)
        self.flow = best_step  # measured: last frame's region of its colour carried onto this one
        self.weak = 0
        if best_new:
            # New in view: moving into it, or a still thing just uncovered. Not claimed until it moves.
            self.proven, self.reference, self.state, self.note = False, None, "candidate", f"new in view, waiting to see it move {best_score:.2f}"
        else:
            self.proven, self.held, self.reference, self.state, self.note = True, None, None, "seen", f"found again by motion {best_score:.2f}"
        return True

    def update(self, rgb: np.ndarray, H: np.ndarray) -> np.ndarray:
        """Predict by camera and last motion, then let this frame's evidence settle the outline."""
        h, w = self.shape
        self.poly = cv2.perspectiveTransform(self.poly[None], H)[0]
        if self.held is not None:
            self.held = cv2.perspectiveTransform(self.held[None], H)[0]
            self.held_age += 1
        if self.reference is not None:
            self.reference[1] = H @ self.reference[1]
            self.reference[2] += 1
        grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        lab = chroma(rgb)
        self.rgb_now = rgb
        try:
            return self._update(rgb, H, grey, lab)
        finally:
            self.previous, self.previous_rgb = grey, rgb

    def _update(self, rgb: np.ndarray, H: np.ndarray, grey: np.ndarray, lab: np.ndarray) -> np.ndarray:
        h, w = self.shape
        edges = cv2.Canny(cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (3, 3), 0), 20, 60)
        distance = cv2.distanceTransform((edges == 0).astype(np.uint8), cv2.DIST_L2, 3)
        sampled = self.poly[:: 2]
        normal = outward_normals(sampled)
        centre = sampled.mean(axis=0)
        best, best_score = None, -1.0
        for s in (0.94, 0.97, 1.0, 1.03, 1.06):
            shaped = centre + s * (sampled - centre)
            for dy in range(-self.reach, self.reach + 1, 4):
                for dx in range(-self.reach, self.reach + 1, 4):
                    move = self.flow + (dx, dy)
                    score, sectors = self._judge(shaped + move, normal, centre + move, lab, distance)
                    score *= 1.0 - 0.15 * min(1.0, np.hypot(dx, dy) / self.reach)
                    if score > best_score and sectors >= 3:
                        best, best_score = (move, s), score
        if best is None:
            if self._look_again(grey, H, lab, distance):
                return self.mask
            self._lose("out of view", "too little in view: held where it left")
            return self.mask
        move, s = best
        for ds in (0.985, 1.0, 1.015):
            shaped = centre + s * ds * (sampled - centre)
            for dy in (-2, -1, 0, 1, 2):
                for dx in (-2, -1, 0, 1, 2):
                    trial = move + (dx, dy)
                    score, sectors = self._judge(shaped + trial, normal, centre + trial, lab, distance)
                    if score > best_score and sectors >= 3:
                        best, best_score = (trial, s * ds), score
        move, s = best
        self.score = best_score
        trial = self.poly.mean(axis=0)
        trial_poly = trial + s * (self.poly - trial) + move
        member = self._inside_member(trial_poly, lab)
        if member < 0.5:
            best_score = min(best_score, member)  # edges against the floor, nothing of the object inside
        if best_score < 0.5 and self._look_again(grey, H, lab, distance):
            return self.mask
        if best_score < 0.5:
            # Not supported this frame: whatever is fitted next is not known to be it, unless it is
            # where it was last seen, or is seen to move.
            self.weak += 1
            self._lose("weak" if self.weak < 8 else "gone", f"nothing here supports it ({best_score:.2f})")
            return self.mask
        if not self.proven:
            # Every way back to "seen" after losing it: where it was last seen, or moving by itself.
            fitted = centre + s * (sampled - centre) + move
            step, moved = np.zeros(2), False
            if self.held is not None:
                # The same place, as far as the camera map's error since then can tell: the same thing.
                apart = fitted.mean(axis=0) - self.held[::2].mean(axis=0)
                if not ME.moved(apart, np.zeros((2, 2)), self.warp_var * max(1, self.held_age)):
                    moved = True
            if not moved:
                if self.reference is None:
                    self.reference = [self.previous_rgb, H, 1]
                moved, step, _ = self._motion(fitted, rgb, self.previous_rgb, H, 1)
                if not moved and self.reference[2] > 1:
                    # Too slow to show in one frame: against the frame it was first found in. Asked
                    # once a frame over the wait, so each asking gets its share of the error rate.
                    moved, step, _ = self._motion(fitted, rgb, self.reference[0], self.reference[1], self.reference[2], tests=self.wait)
            if not moved:
                waited = 0 if self.reference is None else self.reference[2]
                if waited < self.wait and self.reference is not None:
                    # Undecided: wait up to 1 s for it to move; meanwhile a moving thing elsewhere wins.
                    if self._look_again(grey, H, lab, distance, elsewhere_than=fitted):
                        return self.mask
                    self.poly = centre_all_fit(self.poly, s, move)
                    self.state, self.note = "candidate", f"waiting to see it move ({waited} frames)"
                    return self.mask
                self._lose("out of view", "what is here does not move")
                return self.mask
            self.flow = step  # measured from its own region, not blended with the guess before it
            self.proven, self.held, self.reference = True, None, None
        else:
            self.flow = 0.7 * self.flow + 0.3 * move
        self.weak, self.state = 0, "seen"
        self.poly = centre_all_fit(self.poly, s, move)
        self._onto_edges(lab, distance, edges, self._changed(grey, H))
        self.note = f"fitted {best_score:.2f} scale {s:.2f}"
        if best_score >= 0.7:
            inner = self.predicted_mask
            if inner.sum() > 40:
                self.colour = 0.95 * self.colour + 0.05 * np.median(lab[inner], axis=0)
        return self.mask

    def _lose(self, state: str, note: str) -> None:
        """Not seen this frame. Seen until now: remember where (held). Unproven: what was found was
        not shown to be it, so back to where it was last believed to be."""
        if self.proven:
            self.held, self.held_age = self.poly.copy(), 0
        elif self.held is not None:
            self.poly = self.held.copy()
        self.proven, self.reference = False, None
        self.state, self.note, self.flow = state, note, np.zeros(2)

    def _changed(self, grey: np.ndarray, H: np.ndarray) -> np.ndarray | None:
        """Pixels unlike the last frame once the camera is taken out, above the picture's own noise."""
        if self.previous is None:
            return None
        h, w = self.shape
        before = cv2.warpPerspective(self.previous, H, (w, h))
        difference = cv2.absdiff(cv2.GaussianBlur(grey, (5, 5), 0), cv2.GaussianBlur(before, (5, 5), 0))
        floor = float(np.median(difference)) + 1.0
        return cv2.dilate((difference > 6 * floor).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0

    def _onto_edges(self, lab, distance, edges, changed=None) -> None:
        """Each point goes to the real edge nearby, if inside is the object and outside is not."""
        h, w = self.shape
        # Beyond the frame: if the frame border next to the point is not the object, the object
        # does not run past the border there; the guess beyond it is wrong. Bring it to the border.
        border = np.clip(self.poly, 2, [w - 3, h - 3])
        off = (np.abs(border - self.poly) > 2).any(axis=1)
        if off.any():
            nb = self._belongs(lab[border[off, 1].astype(int), border[off, 0].astype(int)])
            fix = np.nonzero(off)[0][nb < 0.4]
            self.poly[fix] = border[fix]
        normal = outward_normals(self.poly)
        offsets = np.zeros(len(self.poly))
        far_in = np.arange(-60, 1)
        near_steps, far_steps = np.arange(-7, 8), np.arange(-7, 61)
        for i, (p, n) in enumerate(zip(self.poly, normal)):
            # If the object's colour carries on outside this point, the outline is not its edge yet:
            # look further out, as far as the colour goes.
            ahead = p + 4 * n
            visible = 0 <= ahead[0] < w and 0 <= ahead[1] < h
            # Its colour carries on outside AND something there just changed: more of it coming
            # into view, not floor of a similar colour, which does not change.
            continues = (
                visible
                and changed is not None
                and bool(changed[int(ahead[1]), int(ahead[0])])
                and self._belongs(lab[int(ahead[1]), int(ahead[0])][None])[0] > 0.6
            )
            steps = far_steps if continues else near_steps
            if not (1 <= p[0] < w - 1 and 1 <= p[1] < h - 1):
                continue  # a point beyond the frame keeps the prediction
            behind = p - 3 * n
            if 0 <= behind[0] < w and 0 <= behind[1] < h and self._belongs(lab[int(behind[1]), int(behind[0])][None])[0] < 0.4:
                # Inside is not the object: this point encloses floor. Its edge is further in.
                line = p + far_in[:, None] * n
                ok = (line[:, 0] >= 0) & (line[:, 0] < w) & (line[:, 1] >= 0) & (line[:, 1] < h)
                line, st = line[ok], far_in[ok]
                hit = edges[line[:, 1].astype(int), line[:, 0].astype(int)] > 0
                if hit.any():
                    ins, outs = self._sides(lab, line[hit], np.repeat(n[None], hit.sum(), axis=0))
                    good = ins * outs >= 0.25
                    if good.any():
                        offsets[i] = st[hit][good].max()  # the first such edge inward
                        continue
            if visible and self._belongs(lab[int(ahead[1]), int(ahead[0])][None])[0] > 0.6:
                # Object colour on both sides and no edge up to the frame border: the view ends there,
                # whether it is growing into view or was there already.
                out = p + np.arange(1, 61)[:, None] * n
                inside_frame = (out[:, 0] >= 0) & (out[:, 0] < w) & (out[:, 1] >= 0) & (out[:, 1] < h)
                if not inside_frame.all():
                    out = out[inside_frame]
                    if len(out) and not (edges[out[:, 1].astype(int), out[:, 0].astype(int)] > 0).any() \
                            and (self._belongs(lab[out[:, 1].astype(int), out[:, 0].astype(int)]) > 0.6).all():
                        offsets[i] = len(out) + 1
                        continue
            line = p + steps[:, None] * n
            # Beyond the frame there is nothing to look at; clamping there reads the border row
            # again and again and pins the outline to it.
            inside_frame = (line[:, 0] >= 0) & (line[:, 0] < w) & (line[:, 1] >= 0) & (line[:, 1] < h)
            line, st = line[inside_frame], steps[inside_frame]
            if not len(st):
                continue
            on_edge = edges[line[:, 1].astype(int), line[:, 0].astype(int)] > 0
            if not on_edge.any():
                continue
            hits = line[on_edge]
            inside, outside = self._sides(lab, hits, np.repeat(n[None], len(hits), axis=0))
            value = inside * outside * (1 - np.abs(st[on_edge]) / (2 * steps.max() + 1))
            if value.max() < 0.25:
                continue
            if continues:
                # Growing: stop at the first real edge outward. Crossing one would take in whatever
                # lies beyond it, a reflection under the object most of all.
                ahead_ok = (st[on_edge] > 0) & (value >= 0.25)
                if ahead_ok.any():
                    offsets[i] = st[on_edge][ahead_ok].min()
                    continue
            offsets[i] = st[on_edge][int(value.argmax())]
        # Neighbours agree: a lone point jumping to a stray line is not the outline moving.
        window = np.stack([np.roll(offsets, k) for k in range(-2, 3)])
        offsets = np.median(window, axis=0)
        self.poly = simple(resample(self.poly + offsets[:, None] * normal))
        self._trim_thin(lab)

    def _trim_thin(self, lab: np.ndarray) -> None:
        """Cut off parts of the outline thinner than the colour blur (5 px) that hold no object colour.

        Colour cannot confirm anything that thin, and an edge alone proves nothing: such a part is
        left over (most often where the object came in through the border and moved on).
        """
        h, w = self.shape
        low = np.floor(self.poly.min(axis=0)).astype(int) - 3
        size = np.ceil(self.poly.max(axis=0)).astype(int) - low + 4
        canvas = np.zeros((size[1], size[0]), np.uint8)
        cv2.fillPoly(canvas, [(self.poly - low).round().astype(np.int32)], 1)
        thin = canvas.astype(bool) & ~cv2.morphologyEx(canvas, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)).astype(bool)
        ys, xs = np.nonzero(thin)
        gy, gx = ys + low[1], xs + low[0]
        inside = (gx >= 0) & (gx < w) & (gy >= 0) & (gy < h)  # beyond the frame there is nothing to judge
        wrong = np.zeros_like(thin)
        wrong[ys[inside], xs[inside]] = self._belongs(lab[gy[inside], gx[inside]]) < 0.5
        # A part, not the jagged pixels opening takes off any curved rim: connected, 12 px or more.
        count, parts, stats, _ = cv2.connectedComponentsWithStats(wrong.astype(np.uint8), connectivity=8)
        big = np.nonzero(stats[1:, cv2.CC_STAT_AREA] >= 12)[0] + 1
        if not len(big):
            return
        kept = canvas.astype(bool) & ~np.isin(parts, big)
        contours, _ = cv2.findContours(kept.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if contours:
            biggest = max(contours, key=cv2.contourArea)
            if cv2.contourArea(biggest) > 0.5 * canvas.sum():
                self.poly = resample(biggest.reshape(-1, 2).astype(np.float64) + low)
