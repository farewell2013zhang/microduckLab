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
        self.previous_lab: np.ndarray | None = None
        self.grew = False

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
            step, moved, new = self._region_step(region, H, own_now)
            if moved or new:
                places.append((region, step, new))
        return places

    def _region_step(self, region: np.ndarray, H: np.ndarray, own_now: np.ndarray) -> tuple[np.ndarray, bool, bool]:
        """Did this region of its colour move by itself since the last frame (camera taken out)?

        Returns the shift that carries last frame's region onto it, whether it moved, and whether it
        is new: not there before and not yet shown to have moved in. Two ways to show motion:
        - it left behind part of where it was (a still thing never does);
        - it grew over a surface that stayed where it was. Growth also happens when the surface in
          front of a still thing moves away (uncovering it), but then that surface's region moves.
        """
        if self.previous_lab is None:
            return np.zeros(2), False, True
        h, w = self.shape
        earlier_lab = cv2.warpPerspective(self.previous_lab, H, (w, h), borderValue=-1.0)
        seen_before = cv2.erode((earlier_lab[..., 0] >= 0).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        earlier = (self._belongs(earlier_lab) > 0.5) & seen_before
        ys, xs = np.nonzero(region)
        pad = 2 * self.reach
        y0, y1, x0, x1 = max(0, ys.min() - pad), min(h, ys.max() + pad), max(0, xs.min() - pad), min(w, xs.max() + pad)
        win = np.s_[y0:y1, x0:x1]
        now, was = region[win], earlier[win]
        # Eroding / dilating by 2 px forgives the warp's error.
        vacated = cv2.erode(was.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & ~own_now[win]
        grown = now & ~cv2.dilate(was.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & seen_before[win]
        self.grew = bool((now & ~was).sum() >= 12)  # growing at all, also where the last frame did not look
        left_behind = int(vacated.sum()) >= 12
        came_in = int(grown.sum()) >= 12 and not self._surface_moved(earlier_lab[win], grown, win)
        moved = left_behind or came_in
        if was.sum() < 12:
            return np.zeros(2), moved, not moved
        (dx, dy), _ = cv2.phaseCorrelate(was.astype(np.float32), now.astype(np.float32))
        carried = cv2.warpAffine(was.astype(np.float32), np.float32([[1, 0, dx], [0, 1, dy]]), (now.shape[1], now.shape[0])) > 0.5
        overlap = lambda a: (a & now).sum() / max(1, (a | now).sum())
        better = overlap(carried) > overlap(was)
        return (np.array([dx, dy]) if moved and better else np.zeros(2)), moved, False

    def _surface_moved(self, earlier_lab: np.ndarray, grown: np.ndarray, win) -> bool:
        """What was where the object grew: did that surface move as a whole (it uncovered a still
        thing), or stay and only lose what the object now covers (the object moved in over it)?"""
        before = earlier_lab[grown]
        colour = np.median(before, axis=0)
        spread = max(0.012, float(np.percentile(np.linalg.norm(before - colour, axis=1), 90)))
        like = lambda m: np.linalg.norm(m - colour, axis=-1) < 1.5 * spread
        was = like(earlier_lab) & (earlier_lab[..., 0] >= 0)
        now = like(self.lab_now[win])
        if was.sum() < 12 or now.sum() < 12:
            return False
        (dx, dy), _ = cv2.phaseCorrelate(was.astype(np.float32), now.astype(np.float32))
        carried = cv2.warpAffine(was.astype(np.float32), np.float32([[1, 0, dx], [0, 1, dy]]), (was.shape[1], was.shape[0])) > 0.5
        overlap = lambda a: (a & now).sum() / max(1, (a | now).sum())
        # Its region shifted by a whole pixel or more, and the shift explains this frame better.
        return bool(np.hypot(dx, dy) >= 1.0 and overlap(carried) > overlap(was))

    def _look_again(self, grey, H, colour_map, distance) -> bool:
        """Lost: try the outline where moving things of its colour are, before believing it gone."""
        sampled = self.poly[::2]
        normal = outward_normals(sampled)
        centre = sampled.mean(axis=0)
        lo, hi = sampled.min(axis=0), sampled.max(axis=0)
        best, best_score = None, 0.6
        for region, step, new in self._moving_places(grey, H, colour_map):
            ys, xs = np.nonzero(region)
            r_lo, r_hi = np.array([xs.min(), ys.min()]), np.array([xs.max(), ys.max()])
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
                        score, sectors = self._judge(sampled + move, normal, centre + move, colour_map, distance)
                        if score > best_score and sectors >= 3:
                            # As in the fit: edges around it are not enough, what it holds in view must be the object.
                            score = min(score, self._inside_member(self.poly + move, colour_map))
                            if score > best_score:
                                best, best_score, best_step, best_new = move, score, step, new
        if best is None:
            return False
        self.held = self.poly.copy()  # where it was believed to be, should what was found not be it
        self.poly = self.poly + best
        self.flow = best_step  # measured: last frame's region of its colour carried onto this one
        if best_new:
            # New in view: moving into it, or a still thing just uncovered. Not claimed until it moves.
            self.state, self.weak, self.note = "candidate", 0, f"new in view, waiting to see it move {best_score:.2f}"
        else:
            self.state, self.weak, self.note = "seen", 0, f"found again by motion {best_score:.2f}"
        return True

    def update(self, rgb: np.ndarray, H: np.ndarray) -> np.ndarray:
        """Predict by camera and last motion, then let this frame's evidence settle the outline."""
        h, w = self.shape
        self.poly = cv2.perspectiveTransform(self.poly[None], H)[0]
        grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        lab = chroma(rgb)
        self.lab_now = lab
        try:
            return self._update(rgb, H, grey, lab)
        finally:
            self.previous, self.previous_lab = grey, lab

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
        member = self._inside_member(trial_poly, lab)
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
        if self.state == "candidate":
            fitted = centre + s * (sampled - centre) + move
            region = self._inside_region(fitted, lab)
            step, moved, _ = self._region_step(region, H, self._belongs(lab) > 0.5) if region.sum() >= 12 else (np.zeros(2), False, True)
            if not moved and self.grew:
                # Only growing: coming into view, by moving or by being uncovered. Still undecided.
                self.poly = centre_all_fit(self.poly, s, move)
                self.note = "new in view, growing; waiting to see it leave somewhere behind"
                return self.mask
            if not moved:
                # Neither left anything behind nor grew: something still. Not it.
                self.state, self.note, self.flow = "out of view", "what was found does not move", np.zeros(2)
                self.poly = cv2.perspectiveTransform(self.held[None], H)[0]
                return self.mask
            self.flow = step  # measured from its own region, not blended with the guess before it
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
