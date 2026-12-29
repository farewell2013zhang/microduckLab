"""What the picture would be with nothing moving in it, and where something interrupts that.

The last frames are turned into the current view and a median taken at each pixel: anything that
passes through is outvoted. A solid object breaks the background's lines where it stands; a
reflection only lies over them, so they carry on through it. Works at half size, so that a dozen
warps stay affordable. All coordinates in and out are full-size pixels.
"""

from __future__ import annotations

import cv2
import numpy as np

SCALE = 0.5


def half_size_map(H: np.ndarray) -> np.ndarray:
    down = np.diag([SCALE, SCALE, 1.0])
    return down @ H @ np.linalg.inv(down)


def median_ignoring_gaps(stack: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    ordered = np.sort(stack, axis=0)  # NaNs go last
    counts = np.sum(~np.isnan(stack), axis=0)
    picked = np.take_along_axis(ordered, ((counts - 1).clip(0) // 2)[None], axis=0)[0]
    return np.where(counts == 0, fallback, picked).astype(np.float32)


def fine(image: np.ndarray) -> np.ndarray:
    """Lines and edges, without the shading."""
    image = image.astype(np.float32)
    return cv2.GaussianBlur(image, (3, 3), 0) - cv2.GaussianBlur(image, (11, 11), 0)


class BackgroundLayer:
    """Two ways to turn an old frame into this view: as far away, and as lying on the floor.

    A head on a neck also translates, by centimetres over a second, which moves distant things by
    little but the floor at the robot's feet by a lot. Each pixel takes whichever map explains it.
    """

    def __init__(self, K: np.ndarray, frames: int = 8, every: int = 2, moved_level: float = 12.0, still_level: float = 6.0, margin: float = 6.0, min_views: int = 3, min_clear_pixels: int = 30):
        self.K = K
        self.moved_level = moved_level
        self.still_level = still_level
        self.margin = margin
        self.min_views = min_views
        self.min_clear_pixels = min_clear_pixels
        self.frames = frames
        self.every = every
        self.count = 0
        self.kept: list[tuple[np.ndarray, np.ndarray, np.ndarray, int]] = []  # small frame, far map, floor map, frame number
        self.aligned: list[tuple[np.ndarray, int]] = []  # old frames in this view, with how old they are
        self.model: np.ndarray | None = None
        self.current: np.ndarray | None = None

    def update(self, gray: np.ndarray, R: np.ndarray, t: np.ndarray, normal: np.ndarray, height: float) -> None:
        """`R`, `t`: last frame to this one. `normal`, `height`: the floor, from the last frame."""
        small = cv2.resize(gray, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)
        K_inv = np.linalg.inv(self.K)
        far = half_size_map(self.K @ R @ K_inv)
        floor = half_size_map(self.K @ (R + np.outer(t, normal) / height) @ K_inv)
        self.kept = [(frame, far @ a, floor @ b, n) for frame, a, b, n in self.kept]
        self.current = small
        if len(self.kept) >= 4:
            h, w = small.shape
            now = small.astype(np.float32)
            stack = []
            self.aligned = []
            for frame, a, b, n in self.kept:
                as_far = cv2.warpPerspective(frame, a, (w, h)).astype(np.float32)
                as_floor = cv2.warpPerspective(frame, b, (w, h)).astype(np.float32)
                both = np.where(np.abs(as_floor - now) < np.abs(as_far - now), as_floor, as_far)
                both[both == 0] = np.nan
                stack.append(both)
                self.aligned.append((both, self.count - n))
            self.model = median_ignoring_gaps(np.stack(stack), now)
        self.count += 1
        if self.count % self.every == 0:
            self.kept = (self.kept + [(small, np.eye(3), np.eye(3), self.count - 1)])[-self.frames :]

    @property
    def ready(self) -> bool:
        return self.model is not None

    def difference(self) -> np.ndarray:
        """How far each small pixel is from what the background predicts."""
        return np.abs(self.current.astype(np.float32) - self.model)

    def blobs(self, threshold: float = 14.0, min_area: int = 8) -> list[tuple[float, float]]:
        """What the background cannot explain, full-size centroids."""
        mask = (self.difference() > threshold).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        mask = cv2.dilate(mask, np.ones((3, 3), np.uint8))
        count, _, stats, centroids = cv2.connectedComponentsWithStats(mask)
        return [(float(centroids[i][0] / SCALE), float(centroids[i][1] / SCALE)) for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= min_area]

    def marks(self, x0: int, y0: int, x1: int, y1: int, vel: np.ndarray) -> tuple[np.ndarray, int] | None:
        """GrabCut's starting labels for a crop, from every kept frame, and the moving area found.

        Two explanations for each pixel: it stayed where it is, or it came along with the object
        at `vel` (full-size pixels per frame). Whichever fits the frames better wins.
        """
        if not self.aligned:
            return None
        now = self.current.astype(np.float32)
        h, w = now.shape
        stayed, followed = [], []
        step = np.asarray(vel, dtype=np.float32) * SCALE
        for old, age in self.aligned:
            stayed.append(np.abs(old - now))  # NaN where this old frame never saw the place
            shift = np.float32([[1, 0, step[0] * age], [0, 1, step[1] * age]])
            carried = cv2.warpAffine(np.nan_to_num(old, nan=-1.0), shift, (w, h), flags=cv2.INTER_NEAREST, borderValue=-1.0)
            followed.append(np.where(carried < 0, np.nan, np.abs(carried - now)))
        stayed, followed = np.stack(stayed), np.stack(followed)
        seen = np.sum(~np.isnan(stayed), axis=0) >= self.min_views  # too few views: no opinion at all
        stay = median_ignoring_gaps(stayed, np.zeros((h, w), np.float32))
        follow = median_ignoring_gaps(followed, np.full((h, w), 255.0, np.float32))
        # Alignment leaves thin lines along static edges; an object is a body, not a line.
        moved = cv2.morphologyEx(((stay > self.moved_level) & seen).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) > 0
        with_object = moved & (follow + self.margin < stay)
        solid_still = cv2.erode(((stay < self.still_level) & seen).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        size = (x1 - x0, y1 - y0)
        as_crop = lambda a: cv2.resize(a.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)[..., None][..., 0]
        crop = lambda a: as_crop(a[int(y0 * SCALE) : max(int(y0 * SCALE) + 1, int(y1 * SCALE)), int(x0 * SCALE) : max(int(x0 * SCALE) + 1, int(x1 * SCALE))]) > 0
        marks = np.full((y1 - y0, x1 - x0), cv2.GC_PR_BGD, np.uint8)
        # Changed, but not by coming along with the object: what it has just uncovered. That is
        # background seen again, the commonest way a neighbour got taken for part of the object.
        marks[crop(moved & (follow < stay))] = cv2.GC_PR_FGD
        marks[crop(with_object)] = cv2.GC_FGD
        marks[crop(moved & (follow >= stay))] = cv2.GC_PR_BGD  # a leaning only: flat objects look the same either way
        marks[crop(solid_still)] = cv2.GC_BGD
        fore = (marks == cv2.GC_FGD) | (marks == cv2.GC_PR_FGD)
        return marks, int(fore.sum())

    def continuity(self, outline: np.ndarray) -> float | None:
        """Do the background's lines carry on through the object? `outline` is full size.

        The old frames used are those from before the object came to each pixel, so it is never
        compared with itself. Where no such frame exists there is no opinion.
        """
        if not self.aligned:
            return None
        h, w = self.current.shape
        inside = cv2.resize(outline.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
        now = self.current.astype(np.float32)
        seen_clear = []
        for old, _ in self.aligned:
            usable = ~np.isnan(old) & inside
            differs = np.abs(np.nan_to_num(old) - now) > self.moved_level  # it was something else then
            seen_clear.append(np.where(usable & differs, old, np.nan))
        stack = np.stack(seen_clear)
        counts = np.sum(~np.isnan(stack), axis=0)
        before = counts >= 2
        if before.sum() < self.min_clear_pixels:
            return None
        earlier = median_ignoring_gaps(stack, now)
        expected, seen = fine(earlier)[before], fine(now)[before]
        if expected.std() < 1.5:
            return None
        return float(np.corrcoef(expected, seen)[0, 1])
