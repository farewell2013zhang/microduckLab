"""The target's outline, kept as a polygon and rebuilt from every new frame.

Carrying only predicts. The polygon may leave the picture and come back. Each frame it is tried at
nearby positions and sizes, judged around the outline by sector, then every point moves to a real
edge of this frame if inside and outside support it. Points with no such edge keep the prediction.
"""

from __future__ import annotations

import cv2
import numpy as np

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


def outward_normals(poly: np.ndarray) -> np.ndarray:
    tangent = np.roll(poly, -2, axis=0) - np.roll(poly, 2, axis=0)
    normal = np.stack([tangent[:, 1], -tangent[:, 0]], axis=1)
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-3)
    x, y = poly.T
    signed_area = 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)
    return normal if signed_area > 0 else -normal


class CarriedMask:
    def __init__(self, mask: np.ndarray, rgb: np.ndarray, reach: int = 24):
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        self.poly = resample(max(contours, key=len).reshape(-1, 2).astype(np.float64))
        self.shape = mask.shape
        self.reach = reach
        self.flow = np.zeros(2)
        own = chroma(rgb)[mask > 0]
        self.colour = np.median(own, axis=0)
        self.spread = max(0.012, float(np.percentile(np.linalg.norm(own - self.colour, axis=1), 90)))
        self.state, self.note, self.score, self.weak = "seen", "started", 1.0, 0
        self.previous: np.ndarray | None = None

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

    def _moving_places(self, grey: np.ndarray, H: np.ndarray, colour_map: np.ndarray) -> list[np.ndarray]:
        """Where something really moved since the last frame, in the object's colour: places to look again."""
        if self.previous is None:
            return []
        h, w = self.shape
        before = cv2.warpPerspective(self.previous, H, (w, h))
        seen = cv2.warpPerspective(np.full((h, w), 255, np.uint8), H, (w, h)) > 0
        difference = cv2.absdiff(grey, before)
        # Most of the picture did not move: its difference is the noise floor. Well above it is change.
        floor = float(np.median(difference[seen])) + 1.0
        changed = (difference > 6 * floor) & cv2.erode(seen.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
        changed = cv2.morphologyEx(changed.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        count, labels, stats, centres = cv2.connectedComponentsWithStats(changed)
        places = []
        low = np.floor(self.poly.min(axis=0)).astype(int)
        size = np.ceil(self.poly.max(axis=0)).astype(int) - low + 2
        canvas = np.zeros((size[1], size[0]), np.uint8)
        cv2.fillPoly(canvas, [(self.poly - low).round().astype(np.int32)], 1)
        area = max(1.0, float(canvas.sum()))  # what the outline holds, in view or not
        here = self.poly.mean(axis=0)
        for i in range(1, count):
            # A moving thing of about its size, near where it was heading: nothing farther counts.
            if not 0.2 * area <= stats[i, cv2.CC_STAT_AREA] <= 3.0 * area:
                continue
            if np.hypot(*(centres[i] - here)) > 4 * np.sqrt(area) + 40:
                continue
            own = self._belongs(colour_map[labels == i])
            if float(own.mean()) >= 0.4:
                ys, xs = np.nonzero(labels == i)
                now, was = own > 0.5, own <= 0.5
                if now.sum() < 12:
                    continue
                new = np.array([xs[now].mean(), ys[now].mean()])
                step = new - np.array([xs[was].mean(), ys[was].mean()]) if was.sum() >= 12 else np.zeros(2)
                places.append((new, step))
        return places

    def _look_again(self, grey, H, colour_map, distance) -> bool:
        """Lost: try the outline where moving things of its colour are, before believing it gone."""
        sampled = self.poly[::2]
        normal = outward_normals(sampled)
        centre = sampled.mean(axis=0)
        best, best_score = None, 0.6
        for place, step in self._moving_places(grey, H, colour_map):
            for dy in range(-8, 9, 4):
                for dx in range(-8, 9, 4):
                    move = place - centre + (dx, dy)
                    score, sectors = self._judge(sampled + move, normal, centre + move, colour_map, distance)
                    if score > best_score and sectors >= 3:
                        best, best_score, best_step = move, score, step
        if best is None:
            return False
        self.poly = self.poly + best
        self.flow = best_step  # measured: where its colour left -> where it is now
        self.state, self.weak, self.note = "seen", 0, f"found again by motion {best_score:.2f}"
        return True

    def update(self, rgb: np.ndarray, H: np.ndarray) -> np.ndarray:
        """Predict by camera and last motion, then let this frame's evidence settle the outline."""
        h, w = self.shape
        self.poly = cv2.perspectiveTransform(self.poly[None], H)[0]
        grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        try:
            return self._update(rgb, H, grey)
        finally:
            self.previous = grey

    def _update(self, rgb: np.ndarray, H: np.ndarray, grey: np.ndarray) -> np.ndarray:
        h, w = self.shape
        lab = chroma(rgb)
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
            self.state, self.note = "out of view", "too little in view: held where it left"
            self.flow[:] = 0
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
        canvas = np.zeros(self.shape, np.uint8)
        cv2.fillPoly(canvas, [trial_poly.round().astype(np.int32)], 1)
        member = float(self._belongs(lab[canvas > 0]).mean()) if canvas.any() else 0.0
        if member < 0.5:
            best_score = min(best_score, member)  # edges against the floor, nothing of the object inside
        if best_score < 0.5 and self._look_again(grey, H, lab, distance):
            return self.mask
        if best_score < 0.5:
            self.weak += 1
            self.state = "weak" if self.weak < 8 else "gone"
            self.note = f"nothing here supports it ({best_score:.2f})"
            self.poly = self.poly + self.flow
            self.flow *= 0.8
            return self.mask
        self.weak, self.state = 0, "seen"
        self.flow = 0.7 * self.flow + 0.3 * move
        centre_all = self.poly.mean(axis=0)
        self.poly = centre_all + s * (self.poly - centre_all) + move
        self._onto_edges(lab, distance, edges, self._changed(grey, H))
        self.note = f"fitted {best_score:.2f} scale {s:.2f}"
        if best_score >= 0.7:
            inner = self.predicted_mask
            if inner.sum() > 40:
                self.colour = 0.95 * self.colour + 0.05 * np.median(lab[inner], axis=0)
        return self.mask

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
            if not continues and visible and self._belongs(lab[int(ahead[1]), int(ahead[0])][None])[0] > 0.6:
                # Object colour on both sides and no edge up to the frame border: the view ends there.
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
