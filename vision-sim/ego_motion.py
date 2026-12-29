"""What the camera did, and which image points that does not explain. No MuJoCo in here.

Gyro gives rotation, joints give translation, feature points correct both and expose what moves.
Axes are cv2's. `R, t` take a point from the older camera to the newer: X_new = R X_old + t.

A static point can only slide along its epipolar line, so leaving that line proves motion without
knowing any depth. Sliding along it is ambiguous, because a nearer static point looks the same;
that case needs a range from somewhere else: the ToF, or the floor under the object.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


def skew(v: np.ndarray) -> np.ndarray:
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def fundamental(K: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    K_inv = np.linalg.inv(K)
    return K_inv.T @ skew(t) @ R @ K_inv


def epipolar_distance(F: np.ndarray, old: np.ndarray, new: np.ndarray) -> np.ndarray:
    """Pixels between each new point and the line its old point allows."""
    a = np.c_[old, np.ones(len(old))]
    b = np.c_[new, np.ones(len(new))]
    lines = a @ F.T
    return np.abs(np.sum(lines * b, axis=1)) / np.maximum(np.hypot(lines[:, 0], lines[:, 1]), 1e-9)


def triangulate_depth(K: np.ndarray, R: np.ndarray, t: np.ndarray, old: np.ndarray, new: np.ndarray) -> np.ndarray:
    """Depth in the newer camera if the points are static; negative means no static point could."""
    K_inv = np.linalg.inv(K)
    x1 = (K_inv @ np.c_[old, np.ones(len(old))].T).T
    x2 = (K_inv @ np.c_[new, np.ones(len(new))].T).T
    depths = np.full(len(old), np.nan)
    for i, (a, b) in enumerate(zip(x1, x2)):
        cross_b = skew(b)
        turned = cross_b @ (R @ a)
        denominator = turned @ turned
        if denominator < 1e-12:
            continue
        z_old = -(cross_b @ t) @ turned / denominator
        depths[i] = (R @ (z_old * a) + t)[2]
    return depths


def floor_homography(K: np.ndarray, R: np.ndarray, t: np.ndarray, normal: np.ndarray, height: float) -> np.ndarray:
    """Pixel map of the floor. `normal` points from the old camera down to it, `height` is how far."""
    return K @ (R + np.outer(t, normal) / height) @ np.linalg.inv(K)


def floor_range(K: np.ndarray, u: float, v: float, normal: np.ndarray, height: float) -> float | None:
    """Depth at which this pixel's ray meets the floor; None when it points at or above the horizon."""
    ray = np.linalg.inv(K) @ np.array([u, v, 1.0])
    down = ray @ normal
    return None if down <= 1e-6 else height / down


@dataclass
class Verdict:
    moving: bool | None  # None: nothing here can tell
    reason: str


def classify(
    off_line_px: float,
    depth: float,
    baseline_m: float,
    measured_depth: float | None = None,
    line_px: float = 2.0,
    min_baseline_m: float = 0.004,
) -> Verdict:
    """One point. `measured_depth` is whatever knows the range: ToF, or the floor under the object."""
    if off_line_px > line_px and baseline_m >= min_baseline_m:
        return Verdict(True, "left_epipolar_line")
    if baseline_m < min_baseline_m:
        return Verdict(None, "no_baseline")
    if not np.isnan(depth) and depth <= 0:
        return Verdict(True, "impossible_depth")
    if measured_depth is None or np.isnan(depth):
        return Verdict(None, "on_line_no_range")
    if abs(depth - measured_depth) > max(0.06, 0.3 * measured_depth):
        return Verdict(True, "depth_disagrees")
    return Verdict(False, "explained_by_camera")


class EgoMotion:
    """Follow sparse corners over a few frames, so that a small head motion adds up to a baseline."""

    def __init__(self, K: np.ndarray, baseline_frames: int = 4, max_points: int = 160, ransac_px: float = 2.5, min_inliers: float = 0.6, max_correction_px: float = 8.0):
        self.K = K
        self.baseline_frames = baseline_frames
        self.max_points = max_points
        self.ransac_px = ransac_px
        self.min_inliers = min_inliers
        self.max_correction_px = max_correction_px
        self.H_step: np.ndarray | None = None
        self.prev: np.ndarray | None = None
        self.start: np.ndarray | None = None  # where each point was at the start of this baseline
        self.now: np.ndarray | None = None
        self.R = np.eye(3)
        self.t = np.zeros(3)
        self.age = 0
        self.H_dominant: np.ndarray | None = None
        self.off_line = np.zeros(0)
        self.depths = np.zeros(0)

    def _restart(self, gray: np.ndarray) -> None:
        corners = cv2.goodFeaturesToTrack(gray, self.max_points, 0.01, 12, blockSize=5)
        self.now = np.zeros((0, 1, 2), np.float32) if corners is None else corners
        self.start = self.now.copy()
        self.R, self.t, self.age = np.eye(3), np.zeros(3), 0
        self.off_line, self.depths = np.zeros(0), np.zeros(0)  # they described the points just replaced

    def update(
        self, gray: np.ndarray, R_step: np.ndarray, t_step: np.ndarray, exclude: tuple[float, float, float] | None = None
    ) -> None:
        """`R_step`, `t_step`: the last frame to this one, from gyro and joints.

        `exclude` is the object, as (u, v, half): it says nothing about how the camera moved.
        """
        if self.prev is None or self.now is None or len(self.now) < 8:
            self.prev = gray
            self._restart(gray)
            return
        moved, found, _ = cv2.calcOpticalFlowPyrLK(self.prev, gray, self.now, None, winSize=(21, 21), maxLevel=3)
        keep = found.ravel() == 1
        background = keep.copy()
        if exclude is not None:
            u, v, half = exclude
            points = self.now.reshape(-1, 2)
            background &= (np.abs(points[:, 0] - u) > half) | (np.abs(points[:, 1] - v) > half)
        self.H_step = self._refined_step(self.now[background], moved[background], R_step)
        self.start, self.now = self.start[keep], moved[keep]
        self.prev = gray
        self.R = R_step @ self.R
        self.t = R_step @ self.t + t_step
        self.age += 1
        old, new = self.start.reshape(-1, 2), self.now.reshape(-1, 2)
        self.H_dominant = None
        if len(old) >= 8:
            # Most of the picture does not move; that is the only assumption about the background.
            H, _ = cv2.findHomography(old, new, cv2.RANSAC, self.ransac_px)
            self.H_dominant = H
        self.off_line = epipolar_distance(fundamental(self.K, self.R, self.t), old, new) if len(old) else np.zeros(0)
        self.depths = triangulate_depth(self.K, self.R, self.t, old, new) if len(old) else np.zeros(0)

    def _refined_step(self, old: np.ndarray, new: np.ndarray, R_step: np.ndarray) -> np.ndarray:
        """The gyro's frame-to-frame map, corrected by the background if the background agrees."""
        gyro = self.K @ R_step @ np.linalg.inv(self.K)
        if len(old) < 12:
            return gyro
        H, inliers = cv2.findHomography(old, new, cv2.RANSAC, self.ransac_px)
        if H is None or inliers.mean() < self.min_inliers:
            return gyro
        w, h = 2 * self.K[0, 2], 2 * self.K[1, 2]  # the frame's corners (036: upright frames)
        corners = np.float32([[[0, 0]], [[w - 1, 0]], [[0, h - 1]], [[w - 1, h - 1]]])
        apart = np.linalg.norm(cv2.perspectiveTransform(corners, H) - cv2.perspectiveTransform(corners, gyro), axis=2)
        return H if apart.max() < self.max_correction_px else gyro

    @property
    def baseline(self) -> float:
        return float(np.linalg.norm(self.t))

    def verdict_at(self, u: float, v: float, half: float, measured_depth: float | None) -> Verdict:
        """Majority of the points on a target, if it has any."""
        if self.now is None or len(self.off_line) == 0:
            return Verdict(None, "no_points")
        new = self.now.reshape(-1, 2)
        on = (np.abs(new[:, 0] - u) <= half) & (np.abs(new[:, 1] - v) <= half)
        votes = [
            classify(off, depth, self.baseline, measured_depth)
            for off, depth in zip(self.off_line[on], self.depths[on])
        ]
        decided = [x for x in votes if x.moving is not None]
        if not decided:
            return votes[0] if votes else Verdict(None, "no_points_on_target")
        moving = [x for x in decided if x.moving]
        return moving[0] if 2 * len(moving) >= len(decided) else Verdict(False, "explained_by_camera")

    def roll_baseline(self, gray: np.ndarray) -> None:
        """Call at the end of a frame: starts over once the baseline has had its frames."""
        if self.age >= self.baseline_frames:
            self._restart(gray)
