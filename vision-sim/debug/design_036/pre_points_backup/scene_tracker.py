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
            surface, _ = self.net(torch.from_numpy(small).permute(2, 0, 1)[None].float() / 255)
            chance = torch.softmax(surface, 1)[0, OBJECT].numpy()
        return cv2.resize(chance, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)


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
