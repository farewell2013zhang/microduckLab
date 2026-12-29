"""Find one moving object in a moving camera and follow it. No MuJoCo in here.

Inputs are what a robot has: an RGB frame, the camera rotation since the last frame (gyro), and
sometimes a range (ToF). Axes are cv2's: +x right, +y down, +z forward.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import sys
import numpy as np

from scene_belief import SceneBelief

import os

# Experiments behind switches (off unless named in TRACKER_FLAGS, comma-separated), each compared on the
# 10 tuning worlds against the baseline before it is kept (logs/results_table.md).
#   loom: growing or shrinking counts as motion (an object coming nearer or going away barely shifts)
#   chroma: the colour memory by chromaticity, not RGB: the light getting brighter or dimmer keeps it
#   follow: the appearance follower (NanoTrack) holds the lock when regions and colour lose it
#   stophold: a target that has moved since the lock and then stops is not dropped as "never moved", and
#             its stillness ("nothing moves here", "the camera explains it") is not held against it as an
#             object; the still rule (still_frames, 3 s) decides
#   switch2: the user's switching rule (2026-11-07): leave the target only for something at least twice as
#             fast, and only for a thing (on an object in the network's word, or proven over time; not light)
#   followcheck: the follower's hold must look like the target (_score) and takes its outline afresh from colour
#             (036f2: worse, 97.6 -> 88.7 %: the memory it checks against held a fragment's size; not adopted)
#   pxdiscover: a new target is confirmed by how far it has moved (DISCOVER_PX), not by how many frames it
#             was seen: something moving 10 px a frame is found at its second sighting (the user's rule)
#   seethrough: a rival or a new candidate whose spot still shows the ground that was there a few frames
#             ago (shadow: darker; reflection: something added) is light, not a thing: never switched or locked to
FLAGS = set(filter(None, os.environ.get("TRACKER_FLAGS", "").split(",")))

DISCOVER_PX = 10.0  # the user's figure (2026-11-07): about 10 px of motion is enough to call it moving

CHROMA_BINS = 32
# Too dark for a chromaticity: blurred noise ~1.2 grey levels per channel puts r = R/(R+G+B) off by about
# 1.2 * sqrt(2) / (R+G+B); half a bin (1 / 64) needs R+G+B >= ~110. Darker pixels share one bin.
CHROMA_DARK = 110


def colour_index(soft: np.ndarray) -> np.ndarray:
    """Colour bin of each pixel of a blurred RGB picture (4096 bins either way)."""
    if "chroma" not in FLAGS:
        b = (soft >> 4).astype(np.int32)
        return b[..., 0] * 256 + b[..., 1] * 16 + b[..., 2]
    f = soft.astype(np.float32)
    total = f.sum(axis=-1)
    r = np.clip((f[..., 0] / np.maximum(total, 1.0) * CHROMA_BINS).astype(np.int32), 0, CHROMA_BINS - 1)
    g = np.clip((f[..., 1] / np.maximum(total, 1.0) * CHROMA_BINS).astype(np.int32), 0, CHROMA_BINS - 1)
    return np.where(total < CHROMA_DARK, 0, 1 + r * CHROMA_BINS + g)


@dataclass
class Observation:
    state: str  # "acquire" or "track"
    u: float | None = None
    v: float | None = None
    score: float = 0.0
    half_size: int = 0


def homography(K: np.ndarray, R_prev_to_curr: np.ndarray) -> np.ndarray:
    """Pixel map of a pure rotation; camera translation is small enough to ignore at this scale."""
    return K @ R_prev_to_curr @ np.linalg.inv(K)


def apply_h(H: np.ndarray, u: float, v: float) -> tuple[float, float]:
    p = H @ np.array([u, v, 1.0])
    return float(p[0] / p[2]), float(p[1] / p[2])


@dataclass
class Look:
    """What an object looks like right now. Every part is a clue, none is a rule."""

    chroma: np.ndarray  # Lab a, b: survives a change of light
    lightness: float
    area: float
    aspect: float
    round: float  # 1 for a disc, less for corners and arms
    outline: np.ndarray  # 24x24, aspect kept

    def blended(self, other: "Look", weight: float) -> "Look":
        mix = lambda a, b: (1 - weight) * a + weight * b
        return Look(
            mix(self.chroma, other.chroma),
            mix(self.lightness, other.lightness),
            mix(self.area, other.area),
            mix(self.aspect, other.aspect),
            mix(self.round, other.round),
            mix(self.outline, other.outline),
        )


def look_of(rgb_crop: np.ndarray, mask: np.ndarray) -> Look:
    """`mask` over `rgb_crop`, non-empty."""
    lab = cv2.cvtColor(rgb_crop, cv2.COLOR_RGB2LAB).astype(np.float32)
    inside = mask > 0
    ys, xs = np.nonzero(inside)
    height, width = np.ptp(ys) + 1, np.ptp(xs) + 1
    box = mask[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1].astype(np.uint8)
    side = max(height, width)
    square = np.zeros((side, side), np.uint8)
    top, left = (side - height) // 2, (side - width) // 2
    square[top : top + height, left : left + width] = box
    contours, _ = cv2.findContours(box, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    perimeter = max(cv2.arcLength(max(contours, key=len), True), 1.0) if contours else 1.0
    area = float(inside.sum())
    return Look(
        lab[inside][:, 1:].mean(axis=0),
        float(lab[inside][:, 0].mean()),
        area,
        float(width / height),
        float(min(1.0, 4 * np.pi * area / perimeter**2)),
        cv2.resize(square, (24, 24), interpolation=cv2.INTER_NEAREST).astype(np.float32),
    )


def hue_likeness(a: np.ndarray, b: np.ndarray) -> float:
    """Which way the colour points: shade shrinks a colour towards grey but does not turn it."""
    a, b = a - 128.0, b - 128.0
    strength_a, strength_b = np.linalg.norm(a), np.linalg.norm(b)
    if min(strength_a, strength_b) < 6.0:  # one of them is nearly grey and has no hue to speak of
        return float(np.exp(-((np.linalg.norm(a - b) / 12.0) ** 2)))
    angle = np.arccos(np.clip(a @ b / (strength_a * strength_b), -1.0, 1.0))
    return float(np.exp(-((angle / 0.5) ** 2)))


def likeness(seen: Look, known: Look, clipped: bool = False) -> tuple[float, float, float]:
    """Colour, shape and size clues in 0..1, each forgiving by design."""
    colour = 0.85 * hue_likeness(seen.chroma, known.chroma)
    colour += 0.15 * np.exp(-(((seen.lightness - known.lightness) / 70.0) ** 2))
    if clipped:  # part of it is outside the frame: its outline and size say nothing
        return float(colour), 0.5, 0.5
    overlap = (seen.outline * known.outline).sum() / max(1.0, np.maximum(seen.outline, known.outline).sum())
    shape = 0.4 * overlap
    shape += 0.35 * np.exp(-(((seen.round - known.round) / 0.16) ** 2))
    shape += 0.25 * np.exp(-((np.log(seen.aspect / known.aspect) / 0.45) ** 2))
    size = np.exp(-((np.log(seen.area / known.area) / 0.6) ** 2))
    return float(colour), float(shape), float(size)


def combined(colour: float, shape: float, size: float, near: float) -> float:
    """A weighted product: one weak clue costs a little, one that is badly wrong costs a lot."""
    return float(colour**0.35 * shape**0.2 * size**0.3 * near**0.15)


class Candidate:
    """Something that differs from the last two frames, in current image coordinates."""

    def __init__(self, u: float, v: float):
        self.u, self.v = u, v
        self.start_u, self.start_v = u, v
        self.vel = np.zeros(2)
        self.hits = 1
        self.misses = 0
        self.path = 0.0

    @property
    def net(self) -> float:
        return float(np.hypot(self.u - self.start_u, self.v - self.start_v))

    @property
    def speed(self) -> float:
        """Pixels per frame against the background."""
        return float(np.hypot(*self.vel))

    def step(self, H: np.ndarray) -> None:
        self.u, self.v = apply_h(H, self.u, self.v)
        self.start_u, self.start_v = apply_h(H, self.start_u, self.start_v)

    def observe(self, u: float, v: float) -> None:
        moved = np.array([u - self.u, v - self.v])
        self.vel = moved if self.hits == 1 else 0.6 * self.vel + 0.4 * moved
        self.path += float(np.hypot(*moved))
        self.u, self.v = u, v
        self.hits += 1
        self.misses = 0


class MotionTracker:
    """Acquire by rotation-compensated frame differences, then follow the whole object."""

    def __init__(
        self,
        K: np.ndarray,
        diff_threshold: int = 18,
        min_area: int = 20,
        confirm_frames: int = 4,
        min_travel: float = 12.0,
        tolerance_px: int = 2,
        pair_px: float = 55.0,
        switch_ratio: float = 1.5,
        switch_frames: int = 8,
        switch_travel: float = 35.0,
        switch_cooldown: int = 20,
        history_frames: int = 4,
        votes_needed: int = 3,
        motion_timeout: int = 12,
        motion_window: int = 6,
        motion_px: float = 4.0,
        ignore_px: float = 50.0,
        ignore_frames: int = 20,
        accept_score: float = 0.55,
        steady_frames: int = 3,
        steady_travel: float = 8.0,
        use_edge_regions: bool = False,
        memory_frames: int = 6,
        relearn_growth: float = 1.4,
        outline_evidence: float = 0.35,
        object_map_includes_still: bool = False,
        outline_slack: float = 1.0,  # off: memory learned from partial outlines marks whole ones down
        trust_fusion: bool = False,  # tried: better on easy worlds, worse on hard ones
        looks_score: float = 2.0,  # off: grey patches match floor and boxes too readily
        map_cut: float = 0.5,
        motion_outline: bool = False,  # tried: lost more than it gained on held-out worlds
        follower_trust: float = 0.6,
        belief_frames: int = 6,
        give_up_below: float = 0.15,
        remember_above: float = 0.4,
        remember_frames: int = 60,
        learn_score: float = 0.7,
        colour_cut: float = 0.35,
        smallest_part: float = 0.15,
        crop_radius: int = 70,
        min_distinct: float = 0.6,
        reach_sizes: float = 1.5,
        reach_px: float = 22.0,
        min_half: int = 4,
        max_half: int = 80,
        max_misses: int = 12,
        see_through_ncc: float = 0.5,
        see_through_votes: int = 3,
        fresh_pixels: int = 40,
        min_motion_area: int = 30,
        together_px: float = 3.0,
        max_area_vs_motion: float = 2.5,
        still_frames: int = 45,  # three seconds at 15 Hz: a target this still is no longer moving
       
        still_pixels: float = 8.0,
    ):
        self.K = K
        self.diff_threshold = diff_threshold
        self.min_area = min_area
        self.confirm_frames = confirm_frames
        self.min_travel = min_travel
        self.tolerance_px = tolerance_px
        self.pair_px = pair_px
        self.switch_ratio = switch_ratio
        self.switch_frames = switch_frames
        self.switch_travel = switch_travel
        self.switch_cooldown = switch_cooldown
        self.history_frames = history_frames
        self.votes_needed = votes_needed
        self.motion_timeout = motion_timeout
        self.motion_window = motion_window
        self.motion_px = motion_px
        self.ignore_px = ignore_px
        self.ignore_frames = ignore_frames
        self.drops: dict[str, int] = {}
        self.ignored: list[tuple[float, float, int]] = []
        self.blobs: list[tuple[float, float]] = []
        self.frames_without_motion = 0
        self.locked_frames = 0
        self.candidates: list[Candidate] = []
        self.accept_score = accept_score
        self.object_mask_before: np.ndarray | None = None
        self.steady_frames = steady_frames
        self.steady_travel = steady_travel
        self.region_paths: list = []
        self.layer_memory: dict = {}  # (flag carry) the layered model's evidence carried from frame to frame
        self.floor_map: np.ndarray | None = None  # the network's floor probability this frame (set by the caller)
        self.use_edge_regions = use_edge_regions
        self.edge_regions: list[dict] = []
        self.last_patches = None
        self.last_rgb: np.ndarray | None = None
        self.memory_frames = memory_frames
        self.pending_looks: list[Look] | None = None
        self.trusted_look: Look | None = None
        self.range_now: float | None = None
        self.range_at_lock: float | None = None
        self.relearn_growth = relearn_growth
        from scene_tracker import PointEvidence  # late: that module builds on this one

        self.point_motion = PointEvidence()
        self.explained_points: bool | None = None  # True still, False moving, None cannot tell
        self.lock_path: str | None = None
        self.last_drop: str | None = None
        self.lock_vel = np.zeros(2)  # the own motion that justified the current lock
        self.lock_loom = 0.0  # and its growth (outline outwards, px/frame), 036h
        self.loom = 0.0  # its growth now (outline outwards, px/frame, the camera's share taken out): "loom" flag
        self.looms: list[float] = []
        self.surface_confirmed = False
        self.motion_llr = 0.0
        self.camera_t: np.ndarray | None = None  # the camera's translation this frame (flow parsing)
        self.camera_step: tuple | None = None  # 037s: (R, t, 6x6 cov, floor (normal, height)) behind H (flow parsing)
        self.H_rot: np.ndarray | None = None  # the rotation-only map (flow parsing), for the still test
        self.map_cov_fn = None  # (u, v) -> 2x2 covariance of the camera map there
        self.vel_before = np.zeros(2)
        self.object_map_now: np.ndarray | None = None
        self.prev_gray: np.ndarray | None = None
        self.gray_now: np.ndarray | None = None
        self.H_last: np.ndarray | None = None
        self.own_shift: list | None = None
        self.surface_step = None
        self.outline_evidence = outline_evidence
        self.object_map_includes_still = object_map_includes_still
        self.outline_slack = outline_slack
        self.trust_fusion = trust_fusion
        self.fovea: np.ndarray | None = None
        self.looks_score = looks_score
        self.pixels: np.ndarray | None = None
        self.pixel_mask: np.ndarray | None = None
        self.pixel_offset = (0.0, 0.0)
        self.remember_pixels = False
        self.follower_spot: tuple[float, float] | None = None
        self.map_cut = map_cut
        self.object_map: np.ndarray | None = None
        self.net_trust = 0.6
        self.motion_outline = motion_outline
        self.follower_trust = follower_trust
        self.make_follower = None  # optional: () -> a cv2 tracker
        self.follower = None
        self.follow_now: tuple[float, float, float] | None = None  # "follow": this frame's answer
        self.belief = SceneBelief()
        self.belief_frames = belief_frames
        self.give_up_below = give_up_below
        self.remember_above = remember_above
        self.remember_frames = remember_frames
        self.lost_left = 0
        self.learn_score = learn_score
        self.colour_cut = colour_cut
        self.smallest_part = smallest_part
        self.first_look: Look | None = None
        self.recent_look: Look | None = None
        self.crop_radius = crop_radius
        self.min_distinct = min_distinct
        self.reach_sizes = reach_sizes
        self.reach_px = reach_px
        self.colours: np.ndarray | None = None
        self.area = 0.0
        self.min_half = min_half
        self.max_half = max_half
        self.max_misses = max_misses
        self.see_through_ncc = see_through_ncc
        self.see_through_votes = see_through_votes
        self.see_through: list[bool] = []
        self.fresh_pixels = fresh_pixels
        self.min_motion_area = min_motion_area
        self.together_px = together_px
        self.up: np.ndarray | None = None
        self.max_area_vs_motion = max_area_vs_motion
        self.motion_marks = None  # optional: (x0, y0, x1, y1, vel) -> (GrabCut labels, moving area)
        self.object_mask: np.ndarray | None = None
        self.masks: list[tuple[np.ndarray | None, np.ndarray]] = []
        self.still_frames = still_frames
        self.still_pixels = still_pixels
        self.history: list[tuple[np.ndarray, np.ndarray]] = []  # (blurred frame, H to the current)
        self.template: np.ndarray | None = None
        self.u = self.v = 0.0
        self.vel = np.zeros(2)
        self.motion: list[tuple[float, float]] = []
        self.half = 0
        self.misses = 0

    @property
    def tracking(self) -> bool:
        return self.template is not None

    def update(
        self,
        rgb: np.ndarray,
        R_prev_to_curr: np.ndarray,
        detect: bool = True,
        H: np.ndarray | None = None,
        blobs: list[tuple[float, float]] | None = None,
        up: np.ndarray | None = None,
        object_map: np.ndarray | None = None,
        fovea: np.ndarray | None = None,
        light_map: np.ndarray | None = None,
    ) -> Observation:
        """`detect=False` keeps following what is locked but takes on nothing new."""
        H = homography(self.K, R_prev_to_curr) if H is None else H
        self.up = up
        self.object_map = object_map
        self.fovea = fovea  # the same frame at twice the size: the centre of the eye
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        self.prev_gray, self.gray_now, self.H_last = self.gray_now, gray, (self.H_rot if self.H_rot is not None else H)
        self.vel_before = self.vel.copy()
        # what this region's edges may not be its own: other objects, shadows, reflections (036d)
        self.light_map = light_map  # the network's shade / reflection over each pixel (may be None)
        others = None if object_map is None else (object_map > 0.5) | (light_map > 0.5 if light_map is not None else False)
        self.object_map_before, self.object_map_now = getattr(self, "object_map_now", None), others
        self._still_moving_by_points(gray, self.H_rot if self.H_rot is not None else H)
        self.history = [(frame, H @ to_curr) for frame, to_curr in self.history]
        self.masks = [(mask, H @ to_curr) for mask, to_curr in self.masks]
        if self.object_mask is not None:
            self.object_mask_before = self.object_mask
        self.object_mask = None
        self.ignored = [(*apply_h(H, u, v), left - 1) for u, v, left in self.ignored if left > 1]
        if self.lost_left > 0 and not self.tracking:
            # Keep believing in it: it moves on as it was moving, and the camera moves past it.
            self.u, self.v = apply_h(H, self.u, self.v)
            self.u, self.v = self.u + self.vel[0], self.v + self.vel[1]
            self.vel *= 0.95
        self.belief.new_frame()
        self._detect_regions(rgb, H)
        self.region_paths = [(*apply_h(H, u, v), f, n, p) for u, v, f, n, p in self.region_paths]
        if "regionpaths" in FLAGS and not getattr(self, "regions_carried", False):
            self._follow_region_paths()  # (regionevery) carried regions add no evidence to the paths
        labelled = self._moving_blobs(blurred) if blobs is None else [(*b[:2], 0) for b in blobs]
        self.blobs = [(u, v) for u, v, _ in labelled]
        self._follow_candidates(labelled, H)
        if self.tracking:
            obs = self._track(rgb, H)
            if "loom" in FLAGS:
                self._measure_loom(H)
            self._ask_follower(rgb, obs)
            if self.tracking:
                obs = self._check_still_moving(obs)
            if self.tracking and self.explained_points is True and not self.surface_confirmed and not ("stophold" in FLAGS and self._has_moved()):
                # locked for a motion its surface never showed, and now decisively still: the lock
                # was wrong (an outline that changed as something passed in front, say)
                self.reject("never_moved")
                obs = Observation("acquire", score=obs.score)
            if self.tracking and self._jumped_off():
                self.reject("jumped_off")
                obs = Observation("acquire", score=obs.score)
            if self.tracking and obs.u is not None:
                self.belief.step()
                self._weigh_clues(rgb, blurred)
                if self.belief.frames >= self.belief_frames and self.belief.object_probability < self.give_up_below:
                    self.reject(self.belief.likeliest)
                    obs = Observation("acquire", score=obs.score)
            if self.tracking and detect:
                obs = self._maybe_switch(rgb, obs)
        else:
            obs = self._find_lost(rgb)
            if os.environ.get("TRK_DEBUG"):
                print("UPDDBG detect", detect, "tracking", self.tracking, "regions", len(self.edge_regions), [(round(r["new"].u), round(r["new"].v)) for r in self.edge_regions[:3]], "lost_left", self.lost_left, file=sys.stderr)
            if not self.tracking:
                obs = self._acquire(rgb) if detect else Observation("acquire")
        self.history = (self.history + [(blurred, np.eye(3))])[-self.history_frames :]
        self.masks = (self.masks + [(self.object_mask, np.eye(3))])[-self.history_frames :]
        return obs

    def _difference(self, blurred: np.ndarray, frame: np.ndarray, H: np.ndarray, age: int) -> np.ndarray:
        """Pixels that match nothing nearby, so a gyro error of a pixel or two is not motion."""
        h, w = blurred.shape
        warped = cv2.warpPerspective(frame, H, (w, h), flags=cv2.INTER_LINEAR)
        valid = cv2.warpPerspective(np.full((h, w), 255, np.uint8), H, (w, h), flags=cv2.INTER_NEAREST)
        valid = cv2.erode(valid, np.ones((9, 9), np.uint8))
        size = 2 * (self.tolerance_px + age) + 1  # gyro error adds up over an older frame
        kernel = np.ones((size, size), np.uint8)
        above = cv2.subtract(blurred, cv2.dilate(warped, kernel))
        below = cv2.subtract(cv2.erode(warped, kernel), blurred)
        moved = (cv2.max(above, below) > self.diff_threshold).astype(np.uint8) * 255
        return cv2.bitwise_and(moved, valid)

    def _moving_blobs(self, blurred: np.ndarray) -> list[tuple[float, float]]:
        if len(self.history) < self.history_frames:
            return []
        # Each difference also marks where the object WAS, a different place in each; only where it
        # is now do most of them agree. A one-frame flicker cannot win this vote either.
        votes = np.sum([self._difference(blurred, f, H, len(self.history) - 1 - i) > 0 for i, (f, H) in enumerate(self.history)], axis=0)
        mask = (votes >= self.votes_needed).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        mask = cv2.dilate(mask, np.ones((5, 5), np.uint8))
        count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask)
        self.blob_labels = labels
        return [(*map(float, centroids[i]), i) for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= self.min_area]

    def _follow_candidates(self, blobs: list[tuple[float, float]], H: np.ndarray) -> None:
        """Carry each candidate through the camera's rotation, then pair it with a blob."""
        free = [b if len(b) == 3 else (*b, 0) for b in blobs]
        kept = []
        for c in self.candidates:
            c.step(H)
            c.label = 0
            if free:
                d = [np.hypot(b[0] - c.u - c.vel[0], b[1] - c.v - c.vel[1]) for b in free]
                i = int(np.argmin(d))
                if d[i] < self.pair_px:
                    u, v, label = free.pop(i)
                    c.observe(u, v)
                    c.label = label
                    kept.append(c)
                    continue
            c.misses += 1
            if c.misses <= 2:
                kept.append(c)
        fresh = []
        for u, v, label in free:
            c = Candidate(u, v)
            c.label = label
            fresh.append(c)
        self.candidates = kept + fresh

    def _ask_follower(self, rgb: np.ndarray, obs: Observation) -> None:
        """A second opinion by appearance alone: a clue, and a guide when the matcher has lost it."""
        if self.follower is None or not self.tracking:
            return
        if "follow" in FLAGS:  # asked once already this frame, before the search
            if self.follow_now is None or self.follow_now[2] < self.follower_trust:
                self.follower_spot = None
                return
            u, v = self.follow_now[0], self.follow_now[1]
        else:
            found, box = self.follower.update(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            confidence = self.follower.getTrackingScore()
            if not found or confidence < self.follower_trust:
                self.follower_spot = None
                return
            u, v = box[0] + box[2] / 2, box[1] + box[3] / 2
        self.follower_spot = (u, v)
        if obs.u is None:
            self.u, self.v = float(u), float(v)
        else:
            self.belief.observe("appearance_tracker_agrees", bool(np.hypot(u - obs.u, v - obs.v) < self.half + 12), 0.4)

    def _detect_regions(self, rgb: np.ndarray, H: np.ndarray) -> None:
        """Moving objects found afresh from these two frames, all clues weighed together."""
        before = self.edge_regions
        self.regions_carried = False
        if "regionevery" in FLAGS and self.use_edge_regions and self.tracking and before and getattr(self, "last_rgb", None) is not None:
            # (user, 2026-11-16, speed) once locked, the regions are measured every REGION_EVERY-th frame; between, last
            # measured ones are carried by the camera and their own motion (the outline kept up), with no new evidence
            self.re_count = getattr(self, "re_count", 0) + 1
            if self.re_count % int(os.environ.get("REGION_EVERY", "3")) != 0:
                from dataclasses import replace

                carried = []
                for r in before:
                    p = r["new"]
                    cu, cv_ = apply_h(H, p.u, p.v)
                    dx, dy = cu - p.u + float(r["flow"][0]), cv_ - p.v + float(r["flow"][1])
                    bx, by, bw, bh = p.box
                    nx, ny = int(round(bx + dx)), int(round(by + dy))
                    if nx < 0 or ny < 0 or nx + bw > rgb.shape[1] or ny + bh > rgb.shape[0]:
                        continue  # carried out of the picture
                    q = replace(p, u=p.u + dx, v=p.v + dy, box=(nx, ny, bw, bh))
                    carried.append(dict(r, new=q, old=q))
                self.edge_regions = carried
                self.regions_carried = True
                self.last_patches, self.last_rgb = None, rgb  # the next measured frame pairs with this one
                self.drops["regions_carried"] = self.drops.get("regions_carried", 0) + 1
                return
        else:
            self.re_count = 0
        self.edge_regions = []
        if not self.use_edge_regions:
            return
        if "r8motion" in FLAGS:
            # (2026-11-16) the slim still / moving judgement (debug/design_039/r8motion.py) gives the moving regions
            if getattr(self, "r8", None) is None:
                sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "debug", "design_039"))
                from r8motion import R8Motion
                self.r8 = R8Motion()
            self.edge_regions = self.r8.step(rgb, H, self.K, self.camera_step, self.floor_map, self.object_map)
            return
        from edge_regions import closed_regions, moving_regions  # late: it builds on this module

        if "roi" in FLAGS and self._roi_regions(rgb, H):
            return
        if self.last_patches is None and getattr(self, "last_rgb", None) is not None:
            self.last_patches = closed_regions(self.last_rgb)  # after window-only frames: the frame before, whole
        patches = closed_regions(rgb)
        if self.last_patches is not None:
            self.edge_regions = moving_regions(self.last_patches, patches, H, rgb, self.object_map, self.last_rgb, camera=(self.K, self.camera_step), memory=self.layer_memory, floor=self.floor_map)
        self.last_patches, self.last_rgb = patches, rgb
        if "r8trim" in FLAGS:
            # (user, 2026-11-16) the still/moving judgement of debug/design_039/r8motion.py, every frame (it keeps the
            # frame before's pieces): pieces judged still are cut out of the regions (a still thing behind pulled in)
            if getattr(self, "r8", None) is None:
                sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "debug", "design_039"))
                from r8motion import R8Motion
                self.r8 = R8Motion()
            import r8motion
            from edge_regions import MIN_TEST
            self.r8.step(rgb, H, self.K, self.camera_step, self.floor_map, self.object_map)
            cut = r8motion.trim_still(self.edge_regions, self.r8.last, rgb, MIN_TEST)
            if any(cut):
                self.drops["r8_trimmed"] = self.drops.get("r8_trimmed", 0) + 1

    def _roi_regions(self, rgb: np.ndarray, H: np.ndarray) -> bool:
        """(flag roi, user 2026-11-16: a fovea once locked) While tracking, the moving regions are looked for only in
        the window _track searches (around where the target is predicted, its reach and size), every frame; the whole
        picture only every ROI_FULL_EVERY-th tracked frame (other movers' paths kept up for a quick relock; a faster
        rival is still found by the whole-picture blobs every frame). The window's tests on the whole picture's terms:
        its noise unit (sampled over the picture now), its still majority (the last whole-picture scan), and "big" (a
        quarter of the picture, not of the window). -> True when this frame was done in the window."""
        if os.environ.get("ROI_MODE") == "pieces":
            return self._roi_regions_pieces(rgb, H)
        from dataclasses import replace

        import edge_regions as ER
        from edge_regions import closed_regions, moving_regions

        self.roi_count = getattr(self, "roi_count", 0) + 1 if self.tracking else 0
        every = int(os.environ.get("ROI_FULL_EVERY", "5"))
        if not self.tracking or self.last_rgb is None or self.roi_count % every == 0:
            return False
        carried_u, carried_v = apply_h(H, self.u, self.v)
        pred_u, pred_v = carried_u + self.vel[0], carried_v + self.vel[1]
        slack = 1.0 + 0.5 * self.misses
        reach = (self.half * self.reach_sizes + self.reach_px + 2 * np.hypot(*self.vel)) * slack
        margin = int(reach + self.half + 4)  # as _track's own search window
        h, w = rgb.shape[:2]
        x0, x1 = max(0, int(pred_u) - margin), min(w, int(pred_u) + margin)
        y0, y1 = max(0, int(pred_v) - margin), min(h, int(pred_v) + margin)
        if x1 - x0 < 16 or y1 - y0 < 16:
            return False
        T = np.array([[1.0, 0, -x0], [0, 1.0, -y0], [0, 0, 1.0]])
        Hc = T @ H @ np.linalg.inv(T)
        now, then = np.ascontiguousarray(rgb[y0:y1, x0:x1]), np.ascontiguousarray(self.last_rgb[y0:y1, x0:x1])
        Kc = self.K.copy()
        Kc[0, 2] -= x0
        Kc[1, 2] -= y0
        crop = lambda a: None if a is None else np.ascontiguousarray(a[y0:y1, x0:x1])
        full = {}
        ER._frames(H, rgb, self.last_rgb, full)
        ER.UNIT_OVERRIDE, ER.STILL_OVERRIDE, ER.FULL_AREA = full["unit"], ER.LAST_STILL, h * w
        try:
            regions = moving_regions(closed_regions(then), closed_regions(now), Hc, now, crop(self.object_map), then,
                                     camera=(Kc, self.camera_step), memory=None, floor=crop(self.floor_map))
        finally:
            ER.UNIT_OVERRIDE, ER.STILL_OVERRIDE, ER.FULL_AREA = None, None, None
        for r in regions:
            for k in ("new", "old"):
                p = r.get(k)
                if p is not None:
                    bx, by, bw, bh = p.box
                    r[k] = replace(p, u=p.u + x0, v=p.v + y0, box=(bx + x0, by + y0, bw, bh))
        self.edge_regions = regions
        self.last_patches, self.last_rgb = None, rgb
        self.drops["roi_frames"] = self.drops.get("roi_frames", 0) + 1
        return True

    def _roi_regions_pieces(self, rgb: np.ndarray, H: np.ndarray) -> bool:
        """(flag roi, ROI_MODE=pieces; user 2026-11-16: a fovea once locked; v3) While tracking, the whole picture is divided into pieces
        as always, but only the pieces meeting the window _track searches (around where the target is predicted, its
        reach and size) are measured, against the still majority of the last whole-picture scan; every
        ROI_FULL_EVERY-th tracked frame the whole picture (other movers' paths kept up for a quick relock; a faster
        rival is still found by the whole-picture blobs every frame). -> True when this frame was done so."""
        import edge_regions as ER
        from edge_regions import closed_regions, moving_regions

        self.roi_count = getattr(self, "roi_count", 0) + 1 if self.tracking else 0
        every = int(os.environ.get("ROI_FULL_EVERY", "5"))
        if not self.tracking or self.last_rgb is None or self.roi_count % every == 0 or ER.LAST_STILL is None:
            return False
        carried_u, carried_v = apply_h(H, self.u, self.v)
        pred_u, pred_v = carried_u + self.vel[0], carried_v + self.vel[1]
        slack = 1.0 + 0.5 * self.misses
        reach = (self.half * self.reach_sizes + self.reach_px + 2 * np.hypot(*self.vel)) * slack
        margin = int(reach + self.half + 4)  # as _track's own search window
        h, w = rgb.shape[:2]
        win = (max(0, int(pred_u) - margin), min(w, int(pred_u) + margin), max(0, int(pred_v) - margin), min(h, int(pred_v) + margin))
        if self.last_patches is None:
            self.last_patches = closed_regions(self.last_rgb)
        patches = closed_regions(rgb)
        ER.ROI_WINDOW, ER.STILL_OVERRIDE = win, ER.LAST_STILL
        try:
            self.edge_regions = moving_regions(self.last_patches, patches, H, rgb, self.object_map, self.last_rgb, camera=(self.K, self.camera_step), memory=None, floor=self.floor_map)
        finally:
            ER.ROI_WINDOW, ER.STILL_OVERRIDE = None, None
        self.last_patches, self.last_rgb = patches, rgb
        self.drops["roi_frames"] = self.drops.get("roi_frames", 0) + 1
        return True

    def _adopt_region(self, rgb: np.ndarray, region: dict) -> Look:
        """Take a detected region as the object's true outline this frame."""
        patch = region["new"]
        x, y, w, h = patch.box
        self.object_mask = np.zeros(rgb.shape[:2], np.uint8)
        self.object_mask[y : y + h, x : x + w] = patch.mask
        self.half = int(max(w, h) / 2) + 1
        return look_of(rgb[y : y + h, x : x + w], patch.mask.astype(np.uint8))

    def _still_moving_by_points(self, gray: np.ndarray, H: np.ndarray) -> None:
        """Does the camera explain where the target's own points went? Then it is not moving."""
        if self.point_motion is None:
            return
        region = self.object_mask if self.tracking and self.object_mask is not None else np.zeros(gray.shape, np.uint8)
        others = self.object_map_before
        mc = None
        if self.map_cov_fn is not None and region.any():
            ys, xs = np.nonzero(region)
            mc = self.map_cov_fn(float(xs.mean()), float(ys.mean()))
        before = self.point_motion.previous
        self.point_motion.previous = gray
        found = None if before is None or not region.any() else self.point_motion.measure(before, gray, region, H, others, mc)
        self.own_shift = None
        self.surface_step = None  # (mask before, H, own shift, its covariance) for the jump test
        self.explained_points = None
        if not self.tracking or found is None or found["cov"] is None:
            return
        # 036d: still (own shift 0) against moving as we believe it does (self.vel), from the whole
        # object's shift and its error; a verdict only when the evidence is decisive at the declared
        # false-alarm rate, otherwise no clue at all (a fast-turning head can leave it undecided).
        own, cov = found["own"], found["cov"]  # shift (2) and growth (outline outwards, px) (036h)
        self.surface_step = (region.astype(np.uint8), H, own, cov, found["centre"])
        # The alternative is the motion that justified the lock (or the motion now, if faster): a
        # thing taken for moving at 2.7 px/frame that measures 0 +- 0.1 is decisively still, even
        # after our own speed estimate has decayed to 0 along with it.
        at_lock = np.r_[self.lock_vel, self.lock_loom]
        now = np.r_[self.vel, self.loom if "loom" in FLAGS else 0.0]
        claim = at_lock if np.linalg.norm(at_lock) > np.linalg.norm(now) else now
        self.own_shift = [round(float(x), 2) for x in own] + [round(float(np.sqrt(np.trace(cov) / 3)), 2)] + [round(float(x), 2) for x in claim]
        # 036f: evidence adds up over the frames since the lock (sequential probability ratio test,
        # both error rates at the declared false-alarm rate); one frame alone never decides.
        par = None
        if self.camera_t is not None:
            from scene_tracker import region_parallax

            par = region_parallax(self.K, H, self.camera_t, found["centre"])
        self.motion_llr += self.point_motion.log_lr(own, cov, claim, par)
        bound = np.log((1 - self.point_motion.false_alarm) / self.point_motion.false_alarm)
        if self.motion_llr > bound:
            self.surface_confirmed = True  # its own surface has been seen to move since the lock
            self.explained_points = False
        elif self.motion_llr < -bound:
            self.explained_points = True

    def _weigh_clues(self, rgb: np.ndarray, blurred: np.ndarray) -> None:
        """Everything the picture itself can say about what this region is."""
        if self._background_shows_through(blurred):
            self.belief.observe("lines_run_through", True, 0.6)
        if self.explained_points is not None and not (self.explained_points and "stophold" in FLAGS and self._has_moved()):
            # (a thing that went somewhere and has stopped is explained by the camera too: the still rule decides)
            self.belief.observe("camera_explains_it", self.explained_points, 0.6)
        if self.object_mask is not None and self.object_mask.any():
            self.belief.observe("darker_copy_of_surroundings", self._darker_copy(rgb), 0.5)
        own = np.hypot(*self.vel)
        for c in self._confirmed():
            gap = np.hypot(c.u - self.u, c.v - self.v)
            if self.up is None or gap < self.half + 10 or gap > 12 * max(self.half, 8):
                continue
            if np.hypot(*(c.vel - self.vel)) > self.together_px + 0.4 * max(own, c.speed):
                continue
            height = (c.u - self.u) * self.up[0] + (c.v - self.v) * self.up[1]
            self.belief.observe("something_above_moves_with_it" if height > 0 else "something_below_moves_with_it", True, 0.5)

    def _darker_copy(self, rgb: np.ndarray) -> bool:
        """A shadow is the floor, dimmer: same hue as around it, less light."""
        ys, xs = np.nonzero(self.object_mask)
        y0, y1, x0, x1 = max(0, ys.min() - 10), ys.max() + 11, max(0, xs.min() - 10), xs.max() + 11
        inside = self.object_mask[y0:y1, x0:x1]
        ring = cv2.dilate(inside, np.ones((9, 9), np.uint8)) & (1 - cv2.dilate(inside, np.ones((3, 3), np.uint8)))
        if ring.sum() < 10:
            return False
        lab = cv2.cvtColor(rgb[y0:y1, x0:x1], cv2.COLOR_RGB2LAB).astype(np.float32)
        here, around = lab[inside > 0].mean(axis=0), lab[ring > 0].mean(axis=0)
        return bool(here[0] < around[0] - 8 and hue_likeness(here[1:], around[1:]) > 0.55)

    def _background_shows_through(self, blurred: np.ndarray) -> bool:
        """Look only at the strip the object has just moved onto: floor there should have vanished.

        The object is never compared with itself, so something that stays where it is gives no
        strip and no opinion. One-way evidence: a reflection lets the floor through, and no
        texture or no correlation proves nothing.
        """
        if len(self.history) < self.history_frames or self.object_mask is None or self.masks[0][0] is None:
            return False
        frame, H = self.history[0]
        old_mask, to_now = self.masks[0]
        h, w = blurred.shape
        was_here = cv2.warpPerspective(old_mask, to_now, (w, h), flags=cv2.INTER_NEAREST)
        fresh = (self.object_mask > 0) & (cv2.dilate(was_here, np.ones((5, 5), np.uint8)) == 0)
        if fresh.sum() < self.fresh_pixels:
            return False
        fine = lambda image: cv2.subtract(image.astype(np.float32), cv2.GaussianBlur(image, (15, 15), 0).astype(np.float32))
        now = fine(blurred)[fresh]
        then = fine(cv2.warpPerspective(frame, H, (w, h)))[fresh]
        if then.std() < 2.0 or now.std() < 1.0:
            return False
        ncc = float(np.corrcoef(now, then)[0, 1])
        self.see_through = (self.see_through + [ncc > self.see_through_ncc])[-8:]
        return sum(self.see_through) >= self.see_through_votes

    def _ground_shows_through(self, c: Candidate, blurred: np.ndarray) -> bool:
        """Is the ground that was at this candidate's spot a few frames ago still there ("seethrough")?
        Its fine texture now against then (camera taken out): now = a * then + rest. A shadow keeps
        the ground's texture darker, a reflection adds to it: a > 0. A thing has covered it: a ~ 0.
        One-way evidence at the one stated rate (motion_evidence.ALPHA): only a clearly kept texture
        says "light"; no texture, or none kept, says nothing here. Neighbouring pixels share their
        noise and texture over the 5x5 blur, so independent samples are counted as in motion_evidence."""
        import motion_evidence as ME

        if len(self.history) < self.history_frames or getattr(self, "blob_labels", None) is None or not getattr(c, "label", 0):
            return False
        region = self.blob_labels == c.label
        if region.sum() < 9:
            return False
        frame, H = self.history[0]
        h, w = blurred.shape
        fine = lambda image: cv2.subtract(image.astype(np.float32), cv2.GaussianBlur(image, (15, 15), 0).astype(np.float32))
        now = fine(blurred)[region]
        then = fine(cv2.warpPerspective(frame, H, (w, h)))[region]
        ss = float((then * then).sum())
        if ss <= 0:
            return False
        a = float((now * then).sum() / ss)
        rest = now - a * then
        n_eff = max(1.0, region.sum() / ME.CORR_LEN**2)
        sd_a = float(np.sqrt(rest.var() / ss * region.sum() / n_eff))
        return a > ME.Z(ME.ALPHA) * sd_a

    def _is_ignored(self, c: Candidate) -> bool:
        return any(np.hypot(c.u - u, c.v - v) < self.ignore_px for u, v, _ in self.ignored)

    def reject(self, reason: str = "floor") -> None:
        """The caller knows this target is not an object; stay away from this spot for a while."""
        self.ignored.append((self.u, self.v, self.ignore_frames))
        self.drops[reason] = self.drops.get(reason, 0) + 1
        self.last_drop = reason
        self.template = None
        self.lost_left = 0  # it was never a real object: nothing to find again
        self.candidates = [c for c in self.candidates if not self._is_ignored(c)]

    def _measure_loom(self, H: np.ndarray) -> None:
        """How far its outline moved outwards since the last frame (px; negative: going away), the
        camera's own share (H's local area change) taken out, as edge_regions measures a region's."""
        if self.object_mask is None or self.object_mask_before is None or not self.object_mask.any() or not self.object_mask_before.any():
            return
        now, before = float(self.object_mask.sum()), float(self.object_mask_before.sum())
        ys, xs = np.nonzero(self.object_mask_before)
        cx, cy = float(xs.mean()), float(ys.mean())
        q = cv2.perspectiveTransform(np.float32([[[cx, cy]], [[cx + 1, cy]], [[cx, cy + 1]]]), H)[:, 0]
        grow = abs(float(np.linalg.det(np.stack([q[1] - q[0], q[2] - q[0]], 1))))
        step = float((np.sqrt(now / max(before * grow, 1.0)) - 1.0) * np.sqrt(now / np.pi))
        self.loom = 0.6 * self.loom + 0.4 * step  # smoothed like its shift (self.vel)
        self.looms = (self.looms + [step])[-self.still_frames :]

    def _check_still_moving(self, obs: Observation) -> Observation:
        """A template stuck to the background matches well forever; only motion can expose it."""
        near = any(np.hypot(u - self.u, v - self.v) < self.half + 18 for u, v in self.blobs)
        # A centred target leaves little in a difference image, but still moves against the background.
        recent = np.cumsum(self.motion[-self.motion_window :], axis=0) if self.motion else np.zeros((1, 2))
        near = near or np.hypot(*recent.T).max() >= self.motion_px
        if "loom" in FLAGS and self.looms:  # coming nearer or going away moves its outline as much
            near = near or abs(sum(self.looms[-self.motion_window :])) >= self.motion_px
        self.frames_without_motion = 0 if near else self.frames_without_motion + 1
        if self.frames_without_motion >= self.motion_timeout and not ("stophold" in FLAGS and self._has_moved()):
            self.belief.observe("nothing_moves_here", True, 0.3)  # a pause, or stuck to the background
        return obs

    def _confirmed(self) -> list[Candidate]:
        """Real motion goes somewhere: it travels, and mostly in one direction."""
        return sorted(
            (
                c
                for c in self.candidates
                if (c.hits >= 2 and c.net >= DISCOVER_PX if "pxdiscover" in FLAGS else c.hits >= self.confirm_frames and c.net >= self.min_travel)
                and c.net >= 0.5 * c.path
                and c.misses == 0
                and not self._is_ignored(c)
            ),
            key=lambda c: c.speed,
            reverse=True,
        )

    def _body_first(self, ranked: list[Candidate]) -> list[Candidate]:
        """An object, its shadow and its reflection move as one, stacked along gravity.

        Among candidates moving together, the real thing is the one on top of the stack.
        """
        if self.up is None or not ranked:
            return ranked
        fastest = ranked[0]
        together = [c for c in ranked if np.hypot(*(c.vel - fastest.vel)) <= self.together_px + 0.4 * fastest.speed]
        together.sort(key=lambda c: -(c.u * self.up[0] + c.v * self.up[1]))
        return together + [c for c in ranked if c not in together]

    def _network_calls_it_light(self, c: Candidate) -> bool:
        """Both of the network's answers at once: shade or a reflection lies over it, and it is not an object."""
        light = getattr(self, "light_map", None)
        if light is None or self.object_map is None or getattr(self, "blob_labels", None) is None or not getattr(c, "label", 0):
            return False
        region = self.blob_labels == c.label
        if not region.any() or light.shape != region.shape:
            return False
        if "lightodds" in FLAGS:
            # which of the two the network finds likelier, not each against one half (tile_fast f93: a ball's
            # shadow, object 0.00 and light 0.37, passed both halves and was switched to)
            return bool(light[region].mean() > self.object_map[region].mean())
        return bool(light[region].mean() > 0.5 and self.object_map[region].mean() < 0.5)

    def _on_an_object(self, c: Candidate) -> bool:
        """The network's prior: shadows and reflections lie on the floor, not on an object."""
        if self.object_map is None or not self.object_map_includes_still:
            return True
        h, w = self.object_map.shape
        x, y = int(np.clip(c.u, 2, w - 3)), int(np.clip(c.v, 2, h - 3))
        return bool(self.object_map[y - 2 : y + 3, x - 2 : x + 3].mean() > 0.3)

    def _proven_region(self) -> dict | None:
        """Jitter goes nowhere; a moving thing keeps going. And of things moving together, the top."""
        if "regionpaths" not in FLAGS:
            self._follow_region_paths()
        if "pxdiscover" in FLAGS:
            proven = [r for r in self.edge_regions if r["travel"] >= DISCOVER_PX]
        else:
            proven = [r for r in self.edge_regions if r["steady"] >= self.steady_frames and r["travel"] >= self.steady_travel]
        if not proven:
            return None
        if "fastest" in FLAGS and self.edge_regions:
            # The target is the fastest moving object. Of the regions likelier than not a moving object (rank:
            # motion's log-likelihood ratio plus the network's log-odds, > 0), the fastest; of those moving
            # with it (an object, its shadow, its reflection), the top. Wait until that one is proven
            # (rival_on_wood f3: a ball 5x slower but larger had more evidence and was taken first).
            def speed(r):
                return float(np.hypot(np.hypot(*r["flow"]), r.get("loom", 0.0)))

            likely = [r for r in self.edge_regions if r.get("rank", 1.0) > 0] or self.edge_regions
            fast = max(likely, key=speed)
            alike = [r for r in likely if np.hypot(*(np.array(r["flow"]) - np.array(fast["flow"]))) <= 3 + 0.4 * speed(fast)]
            # of those moving together the top of the stack, as below (tile_fast f3: the ball's reflection had
            # more evidence than the ball; the likeliest by rank was taken)
            if self.up is not None:
                best = max(alike, key=lambda r: r["new"].u * self.up[0] + r["new"].v * self.up[1])
            else:
                best = max(alike, key=lambda r: r.get("rank", 0.0))
            if not any(r is best for r in proven):
                return None
            proven = [best] + [r for r in proven if r is not best]
        elif "waitbest" in FLAGS and self.edge_regions and proven[0] is not self.edge_regions[0]:
            # the likeliest object (motion and network together, layer_regions' order) is not proven yet: wait for
            # it rather than take one ranked below it (plain_crossing f18: the ball's reflection, proven a frame
            # sooner, was taken while the ball was still on its third frame)
            return None
        top = proven[0]
        if self.up is not None:
            alike = [r for r in proven if np.hypot(*(np.array(r["flow"]) - np.array(top["flow"]))) <= 3 + 0.4 * np.hypot(*top["flow"])]
            top = max(alike, key=lambda r: r["new"].u * self.up[0] + r["new"].v * self.up[1])
        return top

    def _follow_region_paths(self) -> None:
        """Each region's path so far: how many frames it has kept going and how far. (flag regionpaths: every
        frame, as the blob candidates are, not only while new targets may be taken; a ball that came in while
        the head was turning had to start its count again once it was still: plain_crossing f15-21.)"""
        kept = []
        for region in self.edge_regions:
            patch = region["new"]
            flow = np.array(region["flow"], dtype=float)
            # 036h: its motion is its shift and its growth (outline outwards, px): coming nearer
            # keeps going as surely as going sideways does
            motion = np.array([flow[0], flow[1], region.get("loom", 0.0)])
            best = None
            for u, v, f, n, path in self.region_paths:
                # Where it was last frame, by its own motion: nearest within what it could cover.
                if np.hypot(patch.u - flow[0] - u, patch.v - flow[1] - v) < 25 and f @ motion > 0:
                    if best is None or n > best[0]:
                        best = (n, path)
            n, path = best if best else (0, 0.0)
            kept.append((patch.u, patch.v, motion, n + 1, path + float(np.linalg.norm(motion))))
            region["steady"], region["travel"] = n + 1, path + float(np.linalg.norm(motion))
        self.region_paths = kept

    def _jumped_off(self) -> bool:
        """036d: an object cannot teleport. Last frame's mask, carried by the camera and by its own
        surface's measured shift (grown by 3 standard deviations of that shift), must meet the mask
        the follower gives now; if they do not touch at all, the follower has left the object for
        something else (seen: a box passing in front of a still pole, the mask staying on the pole)."""
        if self.surface_step is None or self.object_mask is None or not self.object_mask.any():
            return False
        before, H, own, cov, (cu, cv, rad) = self.surface_step
        h, w = before.shape
        grow = 2 * int(np.ceil(3 * np.sqrt(np.linalg.eigvalsh(cov).max()))) + 3
        # where it should be by its surface's measured shift and growth, and by the follower's last
        # velocity (one of the two may be a gross error; both must fail)
        for shift in (own, np.r_[self.vel_before, 0.0]):
            f = 1.0 + shift[2] / max(rad, 1.0)
            c = H @ np.array([cu, cv, 1.0])
            c = c[:2] / c[2]
            about = np.array([[f, 0, (1 - f) * c[0]], [0, f, (1 - f) * c[1]], [0, 0, 1]])
            moved = np.array([[1, 0, shift[0]], [0, 1, shift[1]], [0, 0, 1]]) @ about @ H
            expected = cv2.warpPerspective(before, moved, (w, h), flags=cv2.INTER_NEAREST)
            if not expected.any():
                return False  # it would have left the picture: nothing to compare
            expected = cv2.dilate(expected, np.ones((grow, grow), np.uint8))
            if (expected.astype(bool) & self.object_mask.astype(bool)).any():
                return False
        return True

    def _possible_region(self, shape) -> np.ndarray | None:
        """(flag contiguous, user 2026-11-16) Where the target can be this frame: last frame's mask carried by the camera
        and by its surface's measured shift and growth, and by the follower's last velocity, each grown by 3 standard
        deviations of that shift (as _jumped_off). None when there is nothing to carry (no constraint)."""
        if "contiguous" not in FLAGS or self.surface_step is None:
            return None
        before, H, own, cov, (cu, cv, rad) = self.surface_step
        h, w = shape[:2]
        grow = 2 * int(np.ceil(3 * np.sqrt(np.linalg.eigvalsh(cov).max()))) + 3
        out = np.zeros((h, w), bool)
        for shift in (own, np.r_[self.vel_before, 0.0]):
            f = 1.0 + shift[2] / max(rad, 1.0)
            c = H @ np.array([cu, cv, 1.0])
            c = c[:2] / c[2]
            about = np.array([[f, 0, (1 - f) * c[0]], [0, f, (1 - f) * c[1]], [0, 0, 1]])
            moved = np.array([[1, 0, shift[0]], [0, 1, shift[1]], [0, 0, 1]]) @ about @ H
            expected = cv2.warpPerspective(before, moved, (w, h), flags=cv2.INTER_NEAREST)
            out |= cv2.dilate(expected, np.ones((grow, grow), np.uint8)) > 0
        return out if out.any() else None

    def _region_really_moves(self, region: dict) -> bool:
        """036d: a region is proven by its outline travelling; an outline also travels when something
        passes in front of a still object. Ask its own surface, between the last two frames: decisively
        still against the claimed flow -> not a mover. Undecided -> let the outline's word stand."""
        if self.prev_gray is None or self.H_last is None:
            return True
        patch = region["new"]
        x, y, w, h = patch.box
        mask = np.zeros(self.prev_gray.shape, np.uint8)
        mask[y : y + h, x : x + w] = patch.mask
        # the region is drawn in the current frame: measure backwards, current -> previous
        others = self.object_map_now
        found = self.point_motion.measure(self.gray_now, self.prev_gray, mask, np.linalg.inv(self.H_last), others)
        if found is None or found["cov"] is None:
            return True
        claim = -np.r_[np.array(region["flow"], dtype=float), region.get("loom", 0.0)]  # backwards in time
        llr = self.point_motion.log_lr(found["own"], found["cov"], claim)
        # refuse when this one step is already decisive against the claimed motion (a precise
        # measurement at still, far from the claim, can be); otherwise the outline's word stands
        bound = np.log((1 - self.point_motion.false_alarm) / self.point_motion.false_alarm)
        return llr > -bound

    def _lock_on_region(self, rgb: np.ndarray) -> Observation | None:
        """The detector has seen a moving object: lock on its outline, no guessing from colour."""
        region = self._proven_region()
        if os.environ.get("TRK_DEBUG"):
            print("LOCKDBG", [(round(r["new"].u), round(r["new"].v), np.round(r["flow"], 1).tolist(), r.get("steady"), round(r.get("travel", 0), 1)) for r in self.edge_regions[:3]], "proven", region is not None, file=sys.stderr)
        if region is None:
            return None
        patch = region["new"]
        if not self._region_really_moves(region):
            if os.environ.get("TRK_DEBUG"):
                print("LOCKDBG refused by surface", file=sys.stderr)
            return None  # its outline changed (a mover passing in front), its surface did not move
        if self.lost_left > 0 and np.hypot(patch.u - self.u, patch.v - self.v) > self.half * 3 + 60:
            return None
        seen = self._adopt_region(rgb, region)
        x, y, w, h = patch.box
        self.colours = self._colour_model(rgb, patch.mask.astype(np.uint8), x, y)
        self.template = seen.outline
        self.area = seen.area
        self.recent_look = seen
        self._new_memory(seen)
        self.u, self.v = patch.u, patch.v
        self.vel = np.array(region["flow"], dtype=float)
        self.lock_vel = self.vel.copy()
        self.lock_loom = float(region.get("loom", 0.0))
        self.loom, self.looms = self.lock_loom, []
        self.surface_confirmed = False
        self.motion_llr = 0.0
        self.misses = 0
        self.motion, self.locked_frames, self.frames_without_motion, self.see_through = [], 0, 0, []
        self.lost_left = 0
        self.belief.reset()
        self.range_at_lock = self.range_now
        if self.make_follower is not None:
            self.follower = self.make_follower()
            self.follower.init(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), (x, y, w, h))
        return Observation("track", self.u, self.v, region["total"], self.half)

    def _acquire(self, rgb: np.ndarray) -> Observation:
        locked = self._lock_on_region(rgb)
        if locked is not None:
            self.lock_path = "region"  # 036d diagnostics: how each lock began
            return locked
        for c in self._body_first(self._confirmed()):
            if not self._on_an_object(c) and c.hits < 2 * self.switch_frames:
                continue  # it may still be one the network cannot see, given long enough
            if self.lost_left > 0 and np.hypot(c.u - self.u, c.v - self.v) > self.half * 3 + 40 and c.hits < 2 * self.switch_frames:
                continue  # the one we lost is still around: a stranger far off must prove itself longer
            if "lightodds" in FLAGS and self._network_calls_it_light(c):
                self.drops["light_candidate"] = self.drops.get("light_candidate", 0) + 1
                continue  # lasting long proves it moves, not that it is a thing: a shadow lasts as long
            if "seethrough" in FLAGS and self._ground_shows_through(c, cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (5, 5), 0)):
                self.drops["light_candidate"] = self.drops.get("light_candidate", 0) + 1
                continue
            obs = self._start(rgb, c.u, c.v, c.vel)
            if obs.state == "track":
                self.lock_path = f"blob@{c.u:.0f},{c.v:.0f}"
                self.candidates.remove(c)
                return obs
        return Observation("acquire")

    def _maybe_switch(self, rgb: np.ndarray, obs: Observation) -> Observation:
        """Leave the target for something clearly faster; the target's own blob is not a rival."""
        self.locked_frames += 1
        if self.locked_frames < self.switch_cooldown:
            return obs
        own = np.hypot(*self.vel)
        for c in self._confirmed():
            if np.hypot(c.u - self.u, c.v - self.v) < self.half + 30:
                continue
            if c.hits < self.switch_frames or c.net < self.switch_travel:
                continue  # a turning head leaves brief ghosts; a rival has to outlast them
            together = np.hypot(*(c.vel - self.vel)) <= self.together_px + 0.4 * max(own, c.speed)
            height = 0.0 if self.up is None else (c.u - self.u) * self.up[0] + (c.v - self.v) * self.up[1]
            if together and height < 0:
                continue  # our own shadow or reflection
            ratio = 2.0 if "switch2" in FLAGS else self.switch_ratio
            if not (together and height > 0) and c.speed <= own * ratio + 2.0:
                continue  # above us and moving with us means WE are the shadow: go up
            if "switch2" in FLAGS:
                if not self._on_an_object(c) and c.hits < 2 * self.switch_frames:
                    continue  # as for a first lock: a thing, or proven by lasting long enough
                if self._network_calls_it_light(c):  # (lightodds: likelier light than object, however long it lasts)
                    self.drops["light_rival"] = self.drops.get("light_rival", 0) + 1
                    continue
            if "seethrough" in FLAGS and self._ground_shows_through(c, cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (5, 5), 0)):
                self.drops["light_rival"] = self.drops.get("light_rival", 0) + 1
                continue  # the ground is still there under it: a shadow or a reflection, not a rival
            if os.environ.get("TRK_DEBUG"):
                light = getattr(self, "light_map", None)
                reg = self.blob_labels == c.label if getattr(self, "blob_labels", None) is not None and getattr(c, "label", 0) else None
                print("SWDBG", round(c.u), round(c.v), "vel", np.round(c.vel, 1), "own", np.round(self.vel, 1), "hits", c.hits, "on_obj", self._on_an_object(c), "reg px", None if reg is None else int(reg.sum()),
                      "net obj", None if reg is None or not reg.any() else round(float(self.object_map[reg].mean()), 2), "net light", None if reg is None or light is None or not reg.any() else round(float(light[reg].mean()), 2), file=sys.stderr)
            switched = self._start(rgb, c.u, c.v, c.vel)  # leaves the old target alone if it fails
            if switched.state == "track":
                self.lock_path = f"switch@{c.u:.0f},{c.v:.0f}"
                self.candidates.remove(c)
                return switched
        return obs

    def _segment(self, rgb: np.ndarray, u: float, v: float, vel: np.ndarray) -> tuple[np.ndarray, tuple[int, int]] | None:
        """The whole object under a moving point, shading included, as a mask over a crop."""
        h, w = rgb.shape[:2]
        x, y = int(np.clip(u, 0, w - 1)), int(np.clip(v, 0, h - 1))
        r = self.crop_radius
        x0, x1, y0, y1 = max(0, x - r), min(w, x + r + 1), max(0, y - r), min(h, y + r + 1)
        crop = rgb[y0:y1, x0:x1]
        marks = np.full(crop.shape[:2], cv2.GC_PR_BGD, np.uint8)
        cv2.circle(marks, (x - x0, y - y0), 22, int(cv2.GC_PR_FGD), -1)
        cv2.circle(marks, (x - x0, y - y0), 2, int(cv2.GC_FGD), -1)
        moving_area = None
        if self.motion_marks is not None:
            hinted = self.motion_marks(x0, y0, x1, y1, vel)
            if hinted is None or hinted[1] < self.min_motion_area:
                return None  # no motion evidence yet: better a later lock than a blind one
            marks, moving_area = hinted
        marks[[0, -1], :] = marks[:, [0, -1]] = cv2.GC_BGD
        if moving_area is not None and not (marks == cv2.GC_FGD).any():
            marks[(marks == cv2.GC_PR_FGD)] = cv2.GC_FGD  # GrabCut needs somewhere certain to start
        sharp = None if self.fovea is None else self.fovea[2 * y0 : 2 * y1, 2 * x0 : 2 * x1]
        if sharp is not None:  # cut at full resolution, where the object's edge really is
            crop = sharp
            marks = cv2.resize(marks, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
        try:
            cv2.grabCut(cv2.cvtColor(crop, cv2.COLOR_RGB2BGR), marks, None, np.zeros((1, 65)), np.zeros((1, 65)), 3, cv2.GC_INIT_WITH_MASK)
        except cv2.error:
            return None
        if sharp is not None:
            fine_mask = ((marks == cv2.GC_FGD) | (marks == cv2.GC_PR_FGD)).astype(np.float32)
            marks = np.where(cv2.resize(fine_mask, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA) > 0.5, cv2.GC_FGD, cv2.GC_BGD).astype(np.uint8)
        found = ((marks == cv2.GC_FGD) | (marks == cv2.GC_PR_FGD)).astype(np.uint8)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(found)
        label = labels[y - y0, x - x0]
        # 036d: the seed is what moved; a cut that leaves it out did not find the moving thing
        # (the old fallback, "the largest piece", took still objects next to a mover). Wait instead.
        if count < 2 or label == 0:
            return None
        if moving_area is not None and stats[label, cv2.CC_STAT_AREA] > self.max_area_vs_motion * moving_area:
            return None  # it has grown far past everything that moved: it took in the background
        return (labels == label).astype(np.uint8), (x0, y0)

    @staticmethod
    def _main_body(mask: np.ndarray) -> np.ndarray:
        """Cut off what merely touches: keep the thickest part and only what is as thick as it."""
        depth = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
        peak = float(depth.max())
        if peak < 2.0:
            return mask
        count, labels = cv2.connectedComponents((depth >= 0.6 * peak).astype(np.uint8))
        y, x = np.unravel_index(int(np.argmax(depth)), depth.shape)
        size = 2 * int(np.ceil(0.6 * peak)) + 3
        grown = cv2.dilate((labels == labels[y, x]).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
        return grown & mask

    def _colour_model(self, rgb: np.ndarray, object_mask: np.ndarray, x0: int, y0: int) -> np.ndarray:
        """How likely each colour is to be the object rather than what surrounds it."""
        crop = cv2.GaussianBlur(rgb, (5, 5), 0)[y0 : y0 + object_mask.shape[0], x0 : x0 + object_mask.shape[1]]
        index = colour_index(crop)
        around = cv2.dilate(object_mask, np.ones((31, 31), np.uint8)) & (1 - cv2.dilate(object_mask, np.ones((5, 5), np.uint8)))
        inside = np.bincount(index[object_mask > 0], minlength=4096).astype(np.float64)
        outside = np.bincount(index[around > 0], minlength=4096).astype(np.float64)
        inside /= max(1.0, inside.sum())
        outside /= max(1.0, outside.sum())
        return inside / (inside + outside + 1e-4)

    @property
    def still_looking(self) -> tuple[float, float] | None:
        """Where the lost target should be by now, while it is remembered."""
        return (self.u, self.v) if self.lost_left > 0 and not self.tracking else None

    def _start(
        self, rgb: np.ndarray, u: float, v: float, vel: np.ndarray | None = None, resemble: bool = False
    ) -> Observation:
        """Learn the whole object: its extent, its colours against the background, its outline."""
        cut = self._segment(rgb, u, v, np.zeros(2) if vel is None else vel)
        if cut is None:
            return Observation("acquire")
        mask, (x0, y0) = cut
        mask = self._main_body(mask)
        ys, xs = np.nonzero(mask)
        half = int(np.ceil(max(np.ptp(xs), np.ptp(ys)) / 2)) + 1
        edge = xs.min() == 0 or ys.min() == 0 or xs.max() == mask.shape[1] - 1 or ys.max() == mask.shape[0] - 1
        if edge or half < self.min_half or half >= self.max_half:  # a speck, or it leaked into the floor
            return Observation("acquire")
        colours = self._colour_model(rgb, mask, x0, y0)
        likely = colours[colour_index(cv2.GaussianBlur(rgb, (5, 5), 0)[y0 : y0 + mask.shape[0], x0 : x0 + mask.shape[1]])] > 0.5
        if likely[mask > 0].mean() < self.min_distinct:  # the object's colours are also the background's
            return Observation("acquire")
        seen = look_of(rgb[y0 : y0 + mask.shape[0], x0 : x0 + mask.shape[1]], mask)
        if resemble and self._score(seen, 0.0, 1.0, False) < self.accept_score:
            return Observation("acquire")
        if resemble and seen.area > self.relearn_growth * self.recent_look.area:
            return Observation("acquire")  # a real object does not swell in the time it was missed
        if not resemble:
            self._new_memory(seen)
        self.lost_left = 0
        self.recent_look = seen
        self.colours, self.template = colours, seen.outline
        self.area = seen.area
        self.object_mask = np.zeros(rgb.shape[:2], np.uint8)
        self.object_mask[y0 : y0 + mask.shape[0], x0 : x0 + mask.shape[1]] = mask
        self.u, self.v, self.half = x0 + float(xs.mean()), y0 + float(ys.mean()), half
        self.vel[:] = 0.0
        self.misses = 0
        self.motion = []
        self.locked_frames = 0
        self.frames_without_motion = 0
        self.see_through = []
        self.belief.reset()
        self.lock_vel = np.zeros(2) if vel is None else np.array(vel, dtype=float)
        self.lock_loom = 0.0
        self.surface_confirmed = False
        self.motion_llr = 0.0
        self.net_trust = 0.6
        self.range_at_lock = self.range_now
        self.remember_pixels = False
        self.pixels = None
        self.follower_spot = None
        self._remember_pixels(rgb)
        if self.make_follower is not None:
            self.follower = self.make_follower()
            side = 2 * half + 1
            box = (max(0, int(self.u) - half), max(0, int(self.v) - half), side, side)
            self.follower.init(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), box)
        return Observation("track", self.u, self.v, 1.0, half)

    def _new_memory(self, seen: Look) -> None:
        """A first look is a claim, not a fact. Keep what is proven until the new one is."""
        self.pending_looks = [seen]
        self.first_look = seen if self.trusted_look is None else self.first_look
        if self.trusted_look is not None and hue_likeness(seen.chroma, self.trusted_look.chroma) > 0.5:
            self.first_look = self.trusted_look  # the same object coming back: it has not changed size

    def _confirm_memory(self, seen: Look, scale: float) -> None:
        """Written down only after frames that agree, or whose differences have a reason."""
        if self.pending_looks is None:
            return
        ref = self.pending_looks[0]
        hue_holds = hue_likeness(seen.chroma, ref.chroma) > 0.6  # shade changes light, not hue
        size_holds = abs(np.log(seen.area / (ref.area * scale))) < 0.3  # nearer means bigger, by the range
        shape_holds = abs(np.log(seen.aspect / ref.aspect)) < 0.4  # turning changes it gradually
        if not (hue_holds and size_holds and shape_holds):
            self.pending_looks = [seen]  # this is the one to doubt: start proving again
            return
        self.pending_looks.append(seen)
        if len(self.pending_looks) >= self.memory_frames:
            self.trusted_look = self.pending_looks[len(self.pending_looks) // 2]
            self.first_look = self.trusted_look
            self.pending_looks = None

    def _remember(self) -> None:
        """Keep what the target looked like: if it comes back, it should be found by that."""
        if self.belief.object_probability >= self.remember_above:
            self.lost_left = self.remember_frames

    def _find_lost(self, rgb: np.ndarray) -> Observation:
        """Look over the whole picture for the object that got away, by its looks alone."""
        if self.lost_left <= 0 or self.colours is None:
            return Observation("acquire")
        self.lost_left -= 1
        likely = (self.colours[colour_index(cv2.GaussianBlur(rgb, (5, 5), 0))] > self.colour_cut).astype(np.uint8)
        likely = cv2.morphologyEx(likely, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        count, labels, stats, centroids = cv2.connectedComponentsWithStats(likely)
        best, best_score, best_look = None, 0.0, None
        h, w = rgb.shape[:2]
        for i in range(1, count):
            if stats[i, cv2.CC_STAT_AREA] < self.smallest_part * self.recent_look.area:
                continue
            left, top = stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP]
            right, bottom = left + stats[i, cv2.CC_STAT_WIDTH], top + stats[i, cv2.CC_STAT_HEIGHT]
            clipped = (left <= 0 or top <= 0 or right >= w or bottom >= h) and stats[i, cv2.CC_STAT_AREA] <= 1.5 * self.recent_look.area
            seen = look_of(rgb[top:bottom, left:right], (labels[top:bottom, left:right] == i).astype(np.uint8))
            likes = [likeness(seen, known, clipped) for known in (self.first_look, self.recent_look)]
            colour, shape, size = (max(values) for values in zip(*likes))
            # Nearer where it should be is likelier, and the guess grows less sure with time.
            spread = self.half * 3 + 40 + 6 * (self.remember_frames - self.lost_left)
            away = np.hypot(centroids[i][0] - self.u, centroids[i][1] - self.v)
            score = combined(colour, shape, size, max(0.25, float(np.exp(-((away / spread) ** 2)))))
            if score > best_score:
                best, best_score, best_look = i, score, seen
        if best is None or best_score < self.accept_score:
            return Observation("acquire", score=best_score)
        self.template = self.recent_look.outline
        self.u, self.v = map(float, centroids[best])
        self.half = int(np.ceil(max(stats[best, cv2.CC_STAT_WIDTH], stats[best, cv2.CC_STAT_HEIGHT]) / 2)) + 1
        self.object_mask = (labels == best).astype(np.uint8)
        self.vel[:] = 0.0
        self.misses = 0
        self.motion = []
        self.locked_frames = 0
        self.frames_without_motion = 0
        self.see_through = []
        self.lost_left = 0
        self.drops["found_again"] = self.drops.get("found_again", 0) + 1
        return Observation("track", self.u, self.v, best_score, self.half)

    def _score(self, seen: Look, away: float, reach: float, clipped: bool) -> float:
        """All the clues together. It may look different from when it was first seen, or from a
        moment ago, but not from both; no single clue can rule anything out on its own."""
        likes = [likeness(seen, known, clipped) for known in (self.first_look, self.recent_look)]
        colour, shape, size = (max(values) for values in zip(*likes))
        near = float(np.exp(-((away / max(reach * 0.6, 1.0)) ** 2)))
        return combined(colour, shape, size, near)

    def _whole_object(
        self, rgb: np.ndarray, coloured: np.ndarray, x0: int, y0: int, x1: int, y1: int
    ) -> tuple[np.ndarray, tuple[int, int]] | None:
        """Colour found part of it; let motion add what moves along and take out what stays put."""
        ys, xs = np.nonzero(coloured)
        if self.object_map is not None and self.object_map_includes_still:
            return self._outline_from_edges(rgb, coloured, x0, y0)
        if self.object_map is not None:
            return self._outline_from_map(rgb, coloured, x0, y0, x1, y1)
        if self.motion_marks is None or not self.motion_outline:
            return None
        pad = max(10, self.half)
        h, w = rgb.shape[:2]
        ax, ay = max(0, x0 + xs.min() - pad), max(0, y0 + ys.min() - pad)
        bx, by = min(w, x0 + xs.max() + pad + 1), min(h, y0 + ys.max() + pad + 1)
        hinted = self.motion_marks(ax, ay, bx, by, self.vel)
        if hinted is None or hinted[1] < self.min_motion_area:
            return None  # too little motion to say anything: keep what colour found
        marks = hinted[0]
        base = np.zeros((by - ay, bx - ax), bool)
        base[y0 + ys - ay, x0 + xs - ax] = True
        moving = (marks == cv2.GC_FGD) | (marks == cv2.GC_PR_FGD)
        joined = (base | moving) & (marks != cv2.GC_BGD)
        joined = cv2.morphologyEx(joined.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        count, labels = cv2.connectedComponents(joined)
        if count < 2:
            return None
        votes = np.bincount(labels[base & (joined > 0)], minlength=count)
        votes[0] = 0
        if votes.sum() == 0:
            return None
        mask = self._main_body((labels == int(np.argmax(votes))).astype(np.uint8))
        if not 0.5 * self.recent_look.area <= mask.sum() <= 2.5 * self.recent_look.area:
            return None  # it has changed too much in one step to trust
        return mask, (ax, ay)

    def _outline_from_edges(
        self, rgb: np.ndarray, coloured: np.ndarray, x0: int, y0: int
    ) -> tuple[np.ndarray, tuple[int, int]] | None:
        """Seeds grow until they meet on an edge; then ask if that outline encloses an object."""
        ys, xs = np.nonzero(coloured)
        pad = max(14, self.half)
        h, w = rgb.shape[:2]
        ax, ay = max(0, x0 + xs.min() - pad), max(0, y0 + ys.min() - pad)
        bx, by = min(w, x0 + xs.max() + pad + 1), min(h, y0 + ys.max() + pad + 1)
        crop = rgb[ay:by, ax:bx]
        known = np.zeros(crop.shape[:2], np.uint8)
        known[y0 + ys - ay, x0 + xs - ax] = 1
        reach = max(5, self.half // 2)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 1, 2 * reach + 1))
        inside = cv2.erode(known, np.ones((3, 3), np.uint8)) > 0
        if inside.sum() < 8:
            inside = known > 0
        real = self.object_map[ay:by, ax:bx]
        outside = (cv2.dilate(known, kernel) == 0) | (real < 0.1)
        if self.motion_marks is not None:
            hinted = self.motion_marks(ax, ay, bx, by, self.vel)
            if hinted is not None:
                outside |= (hinted[0] == cv2.GC_BGD) & ~inside  # the camera explains it: not ours
        outside[[0, -1], :] = outside[:, [0, -1]] = True
        markers = np.zeros(crop.shape[:2], np.int32)
        markers[outside] = 1
        markers[inside] = 2
        cv2.watershed(cv2.cvtColor(crop, cv2.COLOR_RGB2BGR), markers)
        outline = cv2.morphologyEx((markers == 2).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        if outline.sum() < 12:
            return None
        count, labels = cv2.connectedComponents(outline)
        votes = np.bincount(labels[known > 0], minlength=count)
        votes[0] = 0
        outline = self._main_body((labels == int(np.argmax(votes))).astype(np.uint8))
        area = float(outline.sum())
        if not 0.4 * self.recent_look.area <= area <= 2.0 * self.recent_look.area:
            return None
        if self._encloses_something(crop, outline) < self.outline_evidence:
            self.drops["outline_not_closed"] = self.drops.get("outline_not_closed", 0) + 1
            return None
        return outline, (ax, ay)

    def _encloses_something(self, crop: np.ndarray, outline: np.ndarray) -> float:
        """Closed on real edges, and different inside from outside, in more than just light."""
        gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY).astype(np.float32)
        strength = cv2.magnitude(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1))
        local = cv2.GaussianBlur(strength, (15, 15), 0) + 4.0
        edges = strength / local > 1.2  # strong for its neighbourhood, however faint overall
        rim = (outline - cv2.erode(outline, np.ones((3, 3), np.uint8))) > 0
        closed = float(cv2.dilate(edges.astype(np.uint8), np.ones((3, 3), np.uint8))[rim].mean()) if rim.any() else 0.0
        ring = (cv2.dilate(outline, np.ones((9, 9), np.uint8)) - cv2.dilate(outline, np.ones((3, 3), np.uint8))) > 0
        if not ring.any():
            return closed
        lab = cv2.cvtColor(crop, cv2.COLOR_RGB2LAB).astype(np.float32)
        here, around = lab[outline > 0].mean(axis=0), lab[ring].mean(axis=0)
        colour_gap = 1.0 - hue_likeness(here[1:], around[1:])
        light_gap = min(1.0, abs(here[0] - around[0]) / 40.0)
        return 0.5 * closed + 0.35 * colour_gap + 0.15 * light_gap

    def _outline_by_union(
        self, coloured: np.ndarray, x0: int, y0: int, x1: int, y1: int
    ) -> tuple[np.ndarray, tuple[int, int]] | None:
        """Join what colour found with what the network calls real, if the two meet at all."""
        pad = max(10, self.half)
        h, w = self.object_map.shape
        ys, xs = np.nonzero(coloured)
        ax, ay = max(0, x0 + xs.min() - pad), max(0, y0 + ys.min() - pad)
        bx, by = min(w, x0 + xs.max() + pad + 1), min(h, y0 + ys.max() + pad + 1)
        base = np.zeros((by - ay, bx - ax), bool)
        base[y0 + ys - ay, x0 + xs - ax] = True
        real = self.object_map[ay:by, ax:bx] > self.map_cut
        self.belief.observe("network_sees_something_real", bool(real[base].mean() > 0.3), 0.4)
        count, labels = cv2.connectedComponents((real | base).astype(np.uint8))
        votes = np.bincount(labels[base], minlength=count)
        votes[0] = 0
        joined = (labels == int(np.argmax(votes))).astype(np.uint8)
        if self.object_map_includes_still and joined.sum() > 2.5 * self.recent_look.area:
            return None  # it touched a still object: keep what colour found
        if joined.sum() > 2.5 * self.recent_look.area:
            joined = (real & (labels == int(np.argmax(votes)))).astype(np.uint8)  # colour ran away
        if joined.sum() < 0.5 * self.recent_look.area:
            return None
        return self._main_body(joined), (ax, ay)

    def _outline_from_map(
        self, rgb: np.ndarray, coloured: np.ndarray, x0: int, y0: int, x1: int, y1: int
    ) -> tuple[np.ndarray, tuple[int, int]] | None:
        """Each pixel weighs colour against the network, each trusted as far as it has earned."""
        if not self.trust_fusion:
            return self._outline_by_union(coloured, x0, y0, x1, y1)
        pad = max(10, self.half)
        h, w = self.object_map.shape
        ys, xs = np.nonzero(coloured)
        ax, ay = max(0, x0 + xs.min() - pad), max(0, y0 + ys.min() - pad)
        bx, by = min(w, x0 + xs.max() + pad + 1), min(h, y0 + ys.max() + pad + 1)
        base = np.zeros((by - ay, bx - ax), bool)
        base[y0 + ys - ay, x0 + xs - ax] = True
        real = np.clip(self.object_map[ay:by, ax:bx], 1e-3, 1 - 1e-3)
        colour = np.clip(self.colours[colour_index(cv2.GaussianBlur(rgb[ay:by, ax:bx], (5, 5), 0))], 1e-3, 1 - 1e-3)
        logit = lambda p: np.log(p / (1 - p))
        # A colour that also fills the surroundings is no help; one found only here is.
        around = cv2.dilate(base.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
        ring = around & ~cv2.dilate(base.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        colour_trust = float(np.clip(colour[base].mean() - (colour[ring].mean() if ring.any() else 0.0), 0.1, 1.0))
        self.belief.observe("network_sees_something_real", bool((real[base] > self.map_cut).mean() > 0.3), 0.4)
        score = colour_trust * np.clip(logit(colour), -1.5, 2.0) + self.net_trust * np.clip(logit(real), -2.0, 2.5)
        joined = cv2.morphologyEx((cv2.GaussianBlur(score.astype(np.float32), (3, 3), 0) > 0).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        count, labels = cv2.connectedComponents(joined)
        votes = np.bincount(labels[base], minlength=count)
        votes[0] = 0
        if count < 2 or votes.max() == 0:
            return None
        outline = self._main_body((labels == int(np.argmax(votes))).astype(np.uint8))
        if not 0.4 * self.recent_look.area <= outline.sum() <= 2.5 * self.recent_look.area:
            return None
        said = real > self.map_cut
        agreed = (said & (outline > 0)).sum() / max(1, (said | (outline > 0)).sum())
        self.net_trust = float(np.clip(0.9 * self.net_trust + 0.1 * agreed * 1.5, 0.2, 1.0))
        return outline, (ax, ay)

    def _sees_more_of_it(self, region: dict, u: float, v: float) -> bool:
        """Does this region contain the whole of what we knew, and is it an object?"""
        patch = region["new"]
        if region["object"] < 0.8 or patch.area <= 1.4 * self.recent_look.area or self.object_mask_before is None:
            return False
        own = float(np.hypot(*self.vel))
        moved_rim = region["rim"] >= 0.5 or region.get("joined", False)  # pieces2: joined by the motion test itself
        if np.hypot(*(np.array(region["flow"], dtype=float) - self.vel)) > max(3.0, 0.4 * own) or not moved_rim:
            return False  # a still box behind it may hold it too: what grows must move with it
        x, y, w, h = patch.box
        here = np.zeros(self.object_mask_before.shape, np.uint8)
        here[y : y + h, x : x + w] = patch.mask
        ys, xs = np.nonzero(self.object_mask_before)
        if len(ys) == 0:
            return False
        if "pieces2" in FLAGS:  # where it is now: carried by the camera and moved by its own measured motion
            u, v = u + float(region["flow"][0]), v + float(region["flow"][1])
        dx, dy = int(round(u - xs.mean())), int(round(v - ys.mean()))
        ys, xs = np.clip(ys + dy, 0, here.shape[0] - 1), np.clip(xs + dx, 0, here.shape[1] - 1)
        return float(here[ys, xs].mean()) >= 0.8

    def _follow_region(self, rgb, pred_u, pred_v, carried_u, carried_v, reach) -> Observation | None:
        """A detected region that is plainly the target: the best outline and the only one to learn from."""
        best, best_score, best_look, grew = None, self.accept_score, None, False
        for region in self.edge_regions:
            patch = region["new"]
            away = float(np.hypot(patch.u - pred_u, patch.v - pred_v))
            if away > reach:
                continue
            x, y, w, h = patch.box
            seen = look_of(rgb[y : y + h, x : x + w], patch.mask.astype(np.uint8))
            # The network's first division counts here too: shadows and reflections lie on the
            # floor and may match the target's motion exactly.
            score = self._score(seen, away, reach, False) * (0.75 + 0.25 * region["object"])
            if self._sees_more_of_it(region, carried_u, carried_v):
                # Bigger than remembered, for a good reason: it holds all that was seen before and
                # is plainly an object. We saw only part of it then; memory was wrong, not this.
                colour, shape, _ = likeness(seen, self.recent_look)
                score = max(score, combined(colour, shape, 1.0, float(np.exp(-((away / max(reach * 0.6, 1.0)) ** 2)))))
                widened = True
            else:
                widened = False
            if score > best_score:
                best, best_score, best_look, grew = region, score, seen, widened
        if best is None:
            return None
        patch = best["new"]
        if grew:  # correct the memory instead of holding the truth against it
            self.recent_look, self.pending_looks = best_look, None
            self.first_look = self.trusted_look = best_look  # proven by moving with what we held
            self.drops["saw_more"] = self.drops.get("saw_more", 0) + 1
        self.misses = 0
        step = np.array([patch.u - carried_u, patch.v - carried_v])
        if "pieces2" in FLAGS and best.get("shift") is not None:
            # 037: what its pixels were measured to do. The centroid also moves when the outline grows or
            # shrinks (a part joined, a part hidden): walker f123, a joined arm moved it 21 px back while
            # the body went 9 px on, and the velocity fell to 0.7 px.
            step = np.asarray(best["shift"], float)
        self.vel = 0.6 * self.vel + 0.4 * step
        self.u, self.v = patch.u, patch.v
        self.motion = (self.motion + [tuple(step)])[-self.still_frames :]
        self._adopt_region(rgb, best)
        scale = (self.range_at_lock / self.range_now) ** 2 if self.range_now and self.range_at_lock else 1.0
        self._confirm_memory(best_look, scale)
        self.recent_look = self.recent_look.blended(best_look, 0.3)
        x, y, w, h = patch.box
        self.colours = 0.9 * self.colours + 0.1 * self._colour_model(rgb, patch.mask.astype(np.uint8), x, y)
        self._remember_pixels(rgb)
        self.drops["by_region"] = self.drops.get("by_region", 0) + 1
        return Observation("track", self.u, self.v, best_score, self.half)

    def _has_moved(self) -> bool:
        """Has it gone somewhere against the background since the lock (the still rule's own measure)?"""
        if not self.motion:
            return False
        return bool(np.hypot(*np.cumsum(self.motion, axis=0).T).max() >= self.still_pixels)

    def _follower_now(self, rgb: np.ndarray) -> None:
        """The follower's answer for this frame, asked once ("follow")."""
        self.follow_now = None
        if self.follower is None:
            return
        found, box = self.follower.update(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        if found:
            self.follow_now = (box[0] + box[2] / 2, box[1] + box[3] / 2, float(self.follower.getTrackingScore()))

    def _hold_by_follower(self, rgb: np.ndarray, H: np.ndarray, pred_u: float, pred_v: float, reach: float, carried_u: float, carried_v: float) -> Observation | None:
        """Regions and colour search lost it; the follower, by its whole appearance, says where it is ("follow").
        One clue, not a verdict: its answer stands only if what is there looks like the target by the same
        clues and the same bar as any sighting (colour, shape, size: _score >= accept_score). The outline is
        taken afresh there from the colour memory (the last outline, carried, only if colour finds none):
        a carried outline would keep whatever was wrong with it for as long as the follower holds."""
        if self.follow_now is None or self.follow_now[2] < self.follower_trust or self.object_mask_before is None:
            return None
        u, v, confidence = self.follow_now
        away = float(np.hypot(u - pred_u, v - pred_v))
        if away > reach:
            return None
        h, w = self.object_mask_before.shape
        carried = cv2.warpPerspective(self.object_mask_before, H, (w, h), flags=cv2.INTER_NEAREST)
        shift = np.float32([[1, 0, u - carried_u], [0, 1, v - carried_v]])
        carried = cv2.warpAffine(carried, shift, (w, h), flags=cv2.INTER_NEAREST)
        if not carried.any():
            return None
        if "followcheck" not in FLAGS:  # 036sw2b: the last outline carried along, the follower's word taken
            self.object_mask = carried
            self.vel = 0.6 * self.vel + 0.4 * np.array([u - carried_u, v - carried_v])
            self.u, self.v = float(u), float(v)
            self.motion = (self.motion + [(u - carried_u, v - carried_v)])[-self.still_frames :]
            self.misses = 0
            self.drops["held_by_follower"] = self.drops.get("held_by_follower", 0) + 1
            return Observation("track", self.u, self.v, confidence, self.half)
        mask = carried
        if self.colours is not None:
            ys, xs = np.nonzero(carried)
            pad = self.half
            x0, x1, y0, y1 = max(0, xs.min() - pad), min(w, xs.max() + pad + 1), max(0, ys.min() - pad), min(h, ys.max() + pad + 1)
            likely = (self.colours[colour_index(cv2.GaussianBlur(rgb[y0:y1, x0:x1], (5, 5), 0))] > self.colour_cut).astype(np.uint8)
            count, labels = cv2.connectedComponents(cv2.morphologyEx(likely, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)))
            if count > 1:
                votes = np.bincount(labels[carried[y0:y1, x0:x1] > 0], minlength=count)
                votes[0] = 0
                if votes.max() > 0:
                    mask = np.zeros((h, w), np.uint8)
                    mask[y0:y1, x0:x1] = labels == int(np.argmax(votes))
        ys, xs = np.nonzero(mask)
        seen = look_of(rgb[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1], mask[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1])
        clipped = bool(xs.min() == 0 or ys.min() == 0 or xs.max() == w - 1 or ys.max() == h - 1)
        if self._score(seen, away, reach, clipped) < self.accept_score:
            self.drops["follower_unlike"] = self.drops.get("follower_unlike", 0) + 1
            return None  # the follower has it somewhere that does not look like the target
        self.object_mask = mask
        u, v = float(xs.mean()), float(ys.mean())
        self.vel = 0.6 * self.vel + 0.4 * np.array([u - carried_u, v - carried_v])
        self.u, self.v = u, v
        self.motion = (self.motion + [(u - carried_u, v - carried_v)])[-self.still_frames :]
        self.misses = 0
        self.drops["held_by_follower"] = self.drops.get("held_by_follower", 0) + 1
        return Observation("track", self.u, self.v, confidence, self.half)

    def _track(self, rgb: np.ndarray, H: np.ndarray) -> Observation:
        if "follow" in FLAGS:
            self._follower_now(rgb)
        carried_u, carried_v = apply_h(H, self.u, self.v)
        pred_u, pred_v = carried_u + self.vel[0], carried_v + self.vel[1]
        # Each miss widens the search, because the object has had another frame to go somewhere.
        # What it takes to be accepted does not change.
        slack = 1.0 + 0.5 * self.misses
        reach = (self.half * self.reach_sizes + self.reach_px + 2 * np.hypot(*self.vel)) * slack
        confirmed = self._follow_region(rgb, pred_u, pred_v, carried_u, carried_v, reach)
        if confirmed is not None:
            return confirmed
        margin = int(reach + self.half + 4)
        h, w = rgb.shape[:2]
        x0, x1 = max(0, int(pred_u) - margin), min(w, int(pred_u) + margin)
        y0, y1 = max(0, int(pred_v) - margin), min(h, int(pred_v) + margin)
        best, best_score, best_look = None, 0.0, None
        passing = 0  # (uniquelook) colour parts good enough to be taken
        if x1 > x0 and y1 > y0:
            likely = (self.colours[colour_index(cv2.GaussianBlur(rgb[y0:y1, x0:x1], (5, 5), 0))] > self.colour_cut).astype(np.uint8)
            likely = cv2.morphologyEx(likely, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
            possible = self._possible_region(rgb.shape)
            if possible is not None:
                likely &= possible[y0:y1, x0:x1].astype(np.uint8)  # (contiguous) only where it can have got to
            count, labels, stats, centroids = cv2.connectedComponentsWithStats(likely)
            for i in range(1, count):
                area = float(stats[i, cv2.CC_STAT_AREA])
                if area < self.smallest_part * self.recent_look.area:
                    continue  # specks; everything else gets a hearing
                left, top = stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP]
                right, bottom = left + stats[i, cv2.CC_STAT_WIDTH], top + stats[i, cv2.CC_STAT_HEIGHT]
                # Going out of the frame makes a thing smaller, never bigger.
                clipped = (left + x0 <= 0 or top + y0 <= 0 or right + x0 >= w or bottom + y0 >= h) and area <= 1.5 * self.recent_look.area
                away = float(np.hypot(centroids[i][0] + x0 - pred_u, centroids[i][1] + y0 - pred_v))
                if away > reach:
                    continue
                part = labels[top:bottom, left:right] == i
                seen = look_of(rgb[y0 + top : y0 + bottom, x0 + left : x0 + right], part.astype(np.uint8))
                score = self._score(seen, away, reach, clipped)
                passing += score >= self.accept_score
                if score > best_score:
                    best, best_score, best_look = i, score, seen
        ambiguous = "uniquelook" in FLAGS and passing >= 2
        if ambiguous:
            # (user, 2026-11-16) more than one part of the target's colour would do: looks alone cannot tell which is it
            # (a still box beside the moving one, the same cardboard): no observation this frame, nor from the looks
            # search or the follower (looks too); the target is carried on as predicted until motion shows it again
            best = None
            self.drops["ambiguous_looks"] = self.drops.get("ambiguous_looks", 0) + 1
        if best is None or best_score < self.accept_score:
            possible = self._possible_region(rgb.shape)
            keep = (self.u, self.v, self.object_mask)

            def where_it_can_be(obs):
                # (contiguous) a looks-only answer outside where the target can have got to is not it: undone
                if obs is None or possible is None or obs.u is None:
                    return obs
                iu, iv = int(round(obs.u)), int(round(obs.v))
                if 0 <= iv < possible.shape[0] and 0 <= iu < possible.shape[1] and possible[iv, iu]:
                    return obs
                self.u, self.v, self.object_mask = keep
                self.drops["out_of_reach_looks"] = self.drops.get("out_of_reach_looks", 0) + 1
                return None

            found = None if ambiguous else where_it_can_be(self._find_by_looks(rgb, pred_u, pred_v, reach, carried_u, carried_v))
            if found is not None:
                return found
            if "follow" in FLAGS and not ambiguous:
                held = where_it_can_be(self._hold_by_follower(rgb, H, pred_u, pred_v, reach, carried_u, carried_v))
                if held is not None:
                    return held
            self.misses += 1
            self.u, self.v = pred_u, pred_v
            self.vel *= 0.9
            # Only what has really gone somewhere may be learned again: a still box or the floor
            # can look right and sit close by, but nothing there is moving.
            near = [(c.u, c.v) for c in self._confirmed() if np.hypot(c.u - pred_u, c.v - pred_v) < reach]
            if self.misses >= 2 and near:
                # Something moves where it should be; learn it again, if it still resembles it.
                if self.up is None:
                    blob = min(near, key=lambda b: np.hypot(b[0] - pred_u, b[1] - pred_v))
                else:  # shadow and reflection are moving near it too, and lie below it
                    blob = max(near, key=lambda b: b[0] * self.up[0] + b[1] * self.up[1])
                keep = self.drops.get("relearned", 0) + 1
                obs = self._start(rgb, *blob, self.vel, resemble=True)
                self.lock_path = f"relock@{blob[0]:.0f},{blob[1]:.0f}"
                if obs.state == "track":
                    self.drops["relearned"] = keep
                    return obs
            if self.misses >= self.max_misses:
                self.template = None
                self.drops["lost"] = self.drops.get("lost", 0) + 1
                self._remember()
                return Observation("acquire", score=best_score)
            return Observation("track", None, None, best_score, self.half)
        self.misses = 0
        u, v = centroids[best][0] + x0, centroids[best][1] + y0
        self.vel = 0.6 * self.vel + 0.4 * np.array([u - carried_u, v - carried_v])
        self.u, self.v = float(u), float(v)
        self.motion = (self.motion + [(u - carried_u, v - carried_v)])[-self.still_frames :]
        path = np.cumsum(self.motion, axis=0)  # against the background, so a turning point is not rest
        if len(self.motion) == self.still_frames and np.hypot(*path.T).max() < self.still_pixels:
            # Nothing that stays put against the background is a moving object: a false lock, or
            # an object that has stopped. Either way, look again.
            self.template = None
            self.drops["still"] = self.drops.get("still", 0) + 1
            return Observation("acquire", score=best_score)
        whole = self._whole_object(rgb, labels == best, x0, y0, x1, y1)
        if whole is not None:
            mask, (ax, ay) = whole
            # What goes out is what gets judged: the outline in its final form, by the same clues.
            final_look = look_of(rgb[ay : ay + mask.shape[0], ax : ax + mask.shape[1]], mask)
            ys, xs = np.nonzero(mask)
            away = float(np.hypot(ax + xs.mean() - pred_u, ay + ys.mean() - pred_v))
            final_score = self._score(final_look, away, reach, False)
            if final_score >= best_score - self.outline_slack:
                best_look, best_score = final_look, final_score
            else:
                whole = None
                self.drops["outline_refused"] = self.drops.get("outline_refused", 0) + 1
        if self.range_now and self.range_at_lock:
            scale = (self.range_at_lock / self.range_now) ** 2
        else:
            scale = 1.0
        if not self.use_edge_regions:
            self._confirm_memory(best_look, scale)
        if best_score >= self.learn_score and self.pending_looks is None and not self.use_edge_regions:
            # Only a good sighting, of something already proven, may change the memory.
            self.recent_look = self.recent_look.blended(best_look, 0.2)
            self.remember_pixels = True
            if whole is not None:  # shade and highlight belong to it too
                self.colours = 0.9 * self.colours + 0.1 * self._colour_model(rgb, mask, ax, ay)
        self.template = self.recent_look.outline
        self.area = self.recent_look.area
        self.object_mask = np.zeros(rgb.shape[:2], np.uint8)
        if whole is not None:
            self.object_mask[ay : ay + mask.shape[0], ax : ax + mask.shape[1]] = mask
            ys, xs = np.nonzero(mask)
            self.half = int(np.ceil(max(np.ptp(xs), np.ptp(ys)) / 2)) + 1
        else:
            self.object_mask[y0:y1, x0:x1] = labels == best
            self.half = int(np.ceil(max(stats[best, cv2.CC_STAT_WIDTH], stats[best, cv2.CC_STAT_HEIGHT]) / 2)) + 1
        if self.remember_pixels:
            self._remember_pixels(rgb)
            self.remember_pixels = False
        return Observation("track", self.u, self.v, best_score, self.half)

    def _remember_pixels(self, rgb: np.ndarray) -> None:
        """The object itself, edges and all, to look for when colour cannot tell it apart."""
        ys, xs = np.nonzero(self.object_mask)
        if len(ys) < 25:
            return
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        self.pixels = cv2.cvtColor(rgb[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY)
        self.pixel_mask = self.object_mask[y0:y1, x0:x1].astype(np.float32)
        self.pixel_offset = (self.u - x0, self.v - y0)

    def _find_by_looks(
        self, rgb: np.ndarray, pred_u: float, pred_v: float, reach: float, carried_u: float, carried_v: float
    ) -> Observation | None:
        """Colour has run it together with something: find its own edges and shading instead."""
        if self.pixels is None:
            return None
        th, tw = self.pixels.shape
        h, w = rgb.shape[:2]
        x0, x1 = max(0, int(pred_u - reach - tw)), min(w, int(pred_u + reach + tw))
        y0, y1 = max(0, int(pred_v - reach - th)), min(h, int(pred_v + reach + th))
        if x1 - x0 <= tw or y1 - y0 <= th:
            return None
        gray = cv2.cvtColor(rgb[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY)
        result = np.nan_to_num(cv2.matchTemplate(gray, self.pixels, cv2.TM_CCOEFF_NORMED, mask=self.pixel_mask), posinf=0.0, neginf=0.0)
        _, match, _, spot = cv2.minMaxLoc(result)
        u, v = x0 + spot[0] + self.pixel_offset[0], y0 + spot[1] + self.pixel_offset[1]
        away = float(np.hypot(u - pred_u, v - pred_v))
        score = match * float(np.exp(-((away / max(reach, 1.0)) ** 2)))
        if self.follower_spot is not None and np.hypot(u - self.follower_spot[0], v - self.follower_spot[1]) < self.half + 12:
            score = min(1.0, score + 0.15)  # two ways of looking agree
        if score < self.looks_score:
            return None
        self.vel = 0.6 * self.vel + 0.4 * np.array([u - carried_u, v - carried_v])
        self.u, self.v = float(u), float(v)
        self.motion = (self.motion + [(u - carried_u, v - carried_v)])[-self.still_frames :]
        self.misses = 0
        self.object_mask = np.zeros((h, w), np.uint8)
        self.object_mask[y0 + spot[1] : y0 + spot[1] + th, x0 + spot[0] : x0 + spot[0] + tw] = self.pixel_mask > 0
        self.drops["by_looks"] = self.drops.get("by_looks", 0) + 1
        return Observation("track", self.u, self.v, score, self.half)


class WorldKalman:
    """Constant-velocity filter on one point, each axis alone. Speed comes from here."""

    def __init__(self, accel_noise: float = 1.5, meas_noise: float = 0.03):
        self.q = accel_noise**2
        self.r = meas_noise**2
        self.x: np.ndarray | None = None  # 3x2: position, velocity
        self.P = np.zeros((3, 2, 2))

    def reset(self) -> None:
        self.x = None

    def update(self, measured: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
        if self.x is None:
            self.x = np.stack([measured, np.zeros(3)], axis=1)
            self.P[:] = np.diag([self.r, 1.0])
            return self.x[:, 0].copy(), self.x[:, 1].copy()
        F = np.array([[1.0, dt], [0.0, 1.0]])
        Q = self.q * np.array([[dt**3 / 3, dt**2 / 2], [dt**2 / 2, dt]])
        for axis in range(3):
            x, P = F @ self.x[axis], F @ self.P[axis] @ F.T + Q
            gain = P[:, 0] / (P[0, 0] + self.r)
            self.x[axis] = x + gain * (measured[axis] - x[0])
            self.P[axis] = P - np.outer(gain, P[0, :])
        return self.x[:, 0].copy(), self.x[:, 1].copy()
