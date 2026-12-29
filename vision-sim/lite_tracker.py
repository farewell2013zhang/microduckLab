"""Online lite tracker (design 041, 2026-11-16): the robot's online pipeline at 10-15 fps on its own RK3566.

Prototype in Python, timed on the M1's efficiency cores; the rules as baseline 039's, the parts cheap:
  1. grey, blur, a half-size copy;
  2. camera motion: the sensors' prediction (gyro, joints, floor plane), checked with sparse LK points
     (RANSAC homography over the background's points, kept only when most points agree);
  3. change: the half-size frame before carried by the camera's motion, differenced; a pixel changed when its
     squared difference is beyond chi2(alpha, 1) times the frame's noise unit (median, as edge_regions._frames);
  4. candidates: LK points whose motion the camera's does not explain (beyond the points' own robust spread at
     alpha, and beyond STILL_PX), grouped by the changed blob they fall in; proven by the tracker's own path rule
     (steady frames and travel); the fastest proven one is taken; a rival about twice as fast takes over (switch2);
  5. the target: its own LK points (forward-backward checked), its motion beyond the camera's, its outline the
     points' hull; points added on it every few frames; lost when too few points remain; a target still for the
     motion timeout is dropped (stop hold).
Networks (the surface net) run on the NPU on the robot: here every NET_EVERY-th frame, outside this timing.
"""

from __future__ import annotations

import os

import cv2
import numpy as np

import motion_evidence as ME
from tracker import FLAGS, MotionTracker, Observation
from functools import lru_cache

_chi2 = lru_cache(maxsize=None)(ME.chi2_level)  # the same quantiles every frame

STILL_PX = float(os.environ.get("STILL_PX", "1.0"))
N_BG = 150  # background points kept (a speed knob, not a decision)
N_TARGET = 40  # target points kept (a speed knob)
REFILL_EVERY = 5  # frames between adding points on the target (a speed knob)
COLOUR = os.environ.get("LITE_COLOUR", "1") == "1"  # appearance (colour) holds the lock
REGIONS = os.environ.get("LITE_REGIONS", "1") == "1"  # outline from colour regions whose own pixels move with it
EDGE_PTS = os.environ.get("LITE_EDGEPTS", "1") == "1"  # edge points in changed blobs (plain things have no corners)
EDGE_BLOBS = 20  # changed blobs given edge points, largest first (a speed knob)
EDGE_PER_BLOB = 8  # edge points per blob (a speed knob)


def _quant(rgb):
    """8 levels per channel -> one of 512 colour bins (a resolution knob)."""
    q = rgb >> 5
    return (q[..., 0].astype(np.int32) << 6) | (q[..., 1].astype(np.int32) << 3) | q[..., 2].astype(np.int32)


class LiteCandidate:
    def __init__(self, u, v, flow, pts):
        self.u, self.v = u, v
        self.flow = np.asarray(flow, float)
        self.pts = pts  # (n, 2) current positions of its moving points
        self.hits = 1
        self.travel = float(np.hypot(*flow))

    @property
    def speed(self):
        return float(np.hypot(*self.flow))


class LiteTracker(MotionTracker):
    def __init__(self, K, **kw):
        super().__init__(K, **kw)
        self.prev_gray = None
        self.prev_small = None
        self.bg_pts = np.zeros((0, 1, 2), np.float32)
        self.tg_pts = np.zeros((0, 1, 2), np.float32)
        self.lite_cands: list[LiteCandidate] = []
        self.candidates = []  # the sim's gaze reads .hits
        self.frame_no = 0
        self.still_frames = 0
        self.timing = {}
        self.col_pt = self.col_pb = self.col_odds = None
        self._lab = None
        self._rgb_small = None

    # ------------------------------------------------------------------ helpers
    def _lk(self, a, b, pts, guess=None):
        """Forward-backward checked LK: -> new points, kept mask. guess: where each point is expected in b (searched
        from there)."""
        if len(pts) == 0:
            return pts, np.zeros(0, bool)
        if guess is not None:
            nxt, st, _ = cv2.calcOpticalFlowPyrLK(a, b, pts, guess.copy(), winSize=(15, 15), maxLevel=2, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
        else:
            nxt, st, _ = cv2.calcOpticalFlowPyrLK(a, b, pts, None, winSize=(15, 15), maxLevel=2)
        if guess is not None:  # back from where it was (else a seeded step beyond LK's reach fails or slips back short)
            back, st2, _ = cv2.calcOpticalFlowPyrLK(b, a, nxt, pts.copy(), winSize=(15, 15), maxLevel=2, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
        else:
            back, st2, _ = cv2.calcOpticalFlowPyrLK(b, a, nxt, None, winSize=(15, 15), maxLevel=2)
        fb = np.linalg.norm((back - pts).reshape(-1, 2), axis=1)
        ok = (st.ravel() == 1) & (st2.ravel() == 1) & (fb < 1.0)
        return nxt, ok

    @staticmethod
    def _carry(H, p):
        q = np.c_[p.reshape(-1, 2), np.ones(len(p.reshape(-1, 2)))] @ H.T
        return q[:, :2] / q[:, 2:3]

    def _drop_target(self, reason):
        self.drops[reason] = self.drops.get(reason, 0) + 1
        self.template = None
        self.tg_pts = np.zeros((0, 1, 2), np.float32)
        self.object_mask = None
        self.lost_left = 0

    def reject(self, reason: str = "floor") -> None:
        super().reject(reason)
        self.tg_pts = np.zeros((0, 1, 2), np.float32)
        self.object_mask = None

    # ------------------------------------------------------------------ the frame
    def update(self, rgb, R_prev_to_curr, detect=True, H=None, blobs=None, up=None, object_map=None, fovea=None, light_map=None,
               cam_t=None, cam_t_cov=None):
        import time

        T = {}
        t0 = time.perf_counter()
        self.up = up
        self.object_map = object_map
        self.light_map = light_map
        self.belief.new_frame()
        self.frame_no += 1
        gray = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (5, 5), 0)
        small = cv2.resize(gray, (gray.shape[1] // 2, gray.shape[0] // 2), interpolation=cv2.INTER_AREA)
        if COLOUR:
            self._rgb_small = cv2.resize(rgb, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_AREA)
        h, w = gray.shape
        T["pre"] = time.perf_counter() - t0
        if self.prev_gray is None or H is None:
            self.prev_gray, self.prev_small = gray, small
            self.bg_pts = self._refill(gray, None, N_BG)
            return Observation("acquire")
        # 2. camera motion: the sensors' prediction, checked by the background points
        t1 = time.perf_counter()
        H_used = H
        bg_new, ok = self._lk(self.prev_gray, gray, self.bg_pts)
        if ok.sum() >= 12:
            p0, p1 = self.bg_pts[ok].reshape(-1, 2), bg_new[ok].reshape(-1, 2)
            if os.environ.get("LITE_CAM", "robrot") == "full":
                Hr, inl = cv2.findHomography(p0, p1, cv2.RANSAC, 2.0)
                if Hr is not None and inl is not None and inl.mean() > 0.5:
                    H_used = Hr
            elif os.environ.get("LITE_CAM", "robrot") == "rotation":
                H_used = self._rotation_fix(H, p0, p1)
            elif os.environ.get("LITE_CAM", "robrot") == "robrot":
                # the right model (a small rotation on the sensors' step, 3 numbers) fitted only on the points a robust
                # fit (RANSAC similarity) keeps: badly tracked points (fine carpet texture) no longer pull it off
                A, inl = cv2.estimateAffinePartial2D(self._carry(H, p0).astype(np.float32), p1.astype(np.float32),
                                                     method=cv2.RANSAC, ransacReprojThreshold=2.0)
                if A is not None and inl is not None and inl.sum() >= 6:
                    k = inl.ravel() > 0
                    H_used = self._rotation_fix(H, p0[k], p1[k])
            else:
                # the sensors' step, corrected by a small similarity (shift, roll, scale: 4 numbers) the points agree
                # on; a full 8-number homography from points mostly low in the frame bends the top of the frame
                A, inl = cv2.estimateAffinePartial2D(self._carry(H, p0).astype(np.float32), p1.astype(np.float32),
                                                     method=cv2.RANSAC, ransacReprojThreshold=2.0)
                if A is not None and inl is not None and inl.mean() > 0.5:
                    H_used = np.vstack([A, [0, 0, 1]]) @ H
        T["camera"] = time.perf_counter() - t1
        # 3. change on the half-size frames
        t2 = time.perf_counter()
        S = np.diag([0.5, 0.5, 1.0])
        Hs = S @ H_used @ np.linalg.inv(S)
        carried = cv2.warpPerspective(self.prev_small, Hs, (small.shape[1], small.shape[0]))
        valid = cv2.warpPerspective(np.ones_like(small), Hs, (small.shape[1], small.shape[0]), flags=cv2.INTER_NEAREST) > 0
        d = cv2.absdiff(small, carried).astype(np.float32)
        d2 = d * d
        unit = float(np.median(d2[valid])) / 0.455 if valid.any() else 1.0  # median of chi2(1)
        changed = (d2 > max(unit, 0.5) * _chi2(ME.ALPHA, 1)) & valid
        changed = cv2.morphologyEx(changed.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        n_lab, lab = cv2.connectedComponents(changed)
        self._lab = lab
        self._carried_small, self._unit = carried, max(unit, 0.5)
        T["change"] = time.perf_counter() - t2
        # 4. moving points: the camera's motion does not explain them
        t3 = time.perf_counter()
        cands = []
        if ok.sum() >= 6:
            p0, p1 = self.bg_pts[ok].reshape(-1, 2), bg_new[ok].reshape(-1, 2)
            if EDGE_PTS:
                ep = self._edge_points(small, lab, n_lab)
                if len(ep):
                    back, eok = self._lk(gray, self.prev_gray, ep)  # where each was the frame before
                    if eok.any():
                        p0 = np.concatenate([p0, back[eok].reshape(-1, 2)])
                        p1 = np.concatenate([p1, ep[eok].reshape(-1, 2)])
            res = p1 - self._carry(H_used, p0)
            mag = np.linalg.norm(res, axis=1)
            if self._translated(cam_t, cam_t_cov):
                # the camera moved along: a still point off the plane moves along its epipolar line (towards or from
                # the epipole K t) by its parallax, of unknown size; only the part across that line tells it moves
                t = np.asarray(cam_t, float)
                carried = p1 - res
                mag = self._across(t, p1, carried)
                # the sensors' translation error turns the line: its share of each point's distance, carried by the
                # numeric Jacobian (the bigger a point's parallax, the more it moves across a slightly wrong line)
                eps = max(float(np.sqrt(np.trace(cam_t_cov) / 3)), 1e-6)
                J = np.stack([(self._across(t + eps * np.eye(3)[i], p1, carried) - mag) / eps for i in range(3)], axis=1)
                var_t = np.einsum("ni,ij,nj->n", J, np.asarray(cam_t_cov, float), J)
                sd = max(1.4826 * float(np.median(mag)), 0.1)
                moving = (mag > ME.Z(ME.ALPHA) * np.sqrt(sd**2 + var_t)) & (mag > STILL_PX)
            else:
                sd = max(1.4826 * float(np.median(mag)), 0.1)
                moving = (mag > ME.Z(ME.ALPHA) * sd) & (mag > STILL_PX)
            self._dbg = dict(n_lab=int(n_lab), changed_px=int(changed.sum()), unit=round(unit, 2), n_pts=len(p1), n_moving=int(moving.sum()),
                             sd=round(sd, 3), moving_pts=np.round(p1[moving], 0).tolist()[:12], moving_mag=np.round(mag[moving], 2).tolist()[:12],
                             in_blob=int((lab[np.clip((p1[moving, 1] / 2).astype(int), 0, small.shape[0] - 1), np.clip((p1[moving, 0] / 2).astype(int), 0, small.shape[1] - 1)] > 0).sum()) if moving.any() else 0)
            if moving.any():
                xs = np.clip((p1[moving, 0] / 2).astype(int), 0, small.shape[1] - 1)
                ys = np.clip((p1[moving, 1] / 2).astype(int), 0, small.shape[0] - 1)
                ids = lab[ys, xs]
                for q in np.unique(ids):
                    if q == 0:
                        continue
                    sel = ids == q
                    if sel.sum() < 3:
                        continue  # one or two points: not a thing yet
                    pts = p1[moving][sel]
                    flow = np.median(res[moving][sel], axis=0)
                    cands.append(LiteCandidate(float(pts[:, 0].mean()), float(pts[:, 1].mean()), flow, pts))
        self._follow_cands(cands, H_used)
        if os.environ.get("LITE_DEBUG") and self.frame_no in {int(x) for x in os.environ["LITE_DEBUG"].split(",")}:
            print("DBG f", self.frame_no, "translated", self._translated(cam_t, cam_t_cov), "t", None if cam_t is None else np.round(cam_t, 4),
                  "Hr used", H_used is not H, "vel", np.round(self.vel, 2),
                  [(round(c.u), round(c.v), np.round(c.flow, 2).tolist(), c.hits, round(c.travel, 1), len(c.pts)) for c in cands], getattr(self, "_dbg", None))
        T["cands"] = time.perf_counter() - t3
        # 5. the target
        t4 = time.perf_counter()
        self.prev_small_now = small
        obs = Observation("acquire")
        if self.tracking:
            obs = self._follow_target(gray, H_used, small, lab)
            if self.tracking and detect and "switch2" in FLAGS:
                obs = self._maybe_switch_lite(gray, obs)
        if not self.tracking and detect:
            obs = self._acquire_lite(gray, small)
        T["target"] = time.perf_counter() - t4
        # keep the background points topped up (away from the target)
        t5 = time.perf_counter()
        keep = bg_new[ok] if len(bg_new) else bg_new
        if len(keep) < N_BG * 0.7 or self.frame_no % REFILL_EVERY == 0:
            extra = self._refill(gray, self.object_mask, N_BG - len(keep))
            keep = np.concatenate([keep.reshape(-1, 1, 2), extra]) if len(extra) else keep
        self.bg_pts = keep.reshape(-1, 1, 2).astype(np.float32)
        T["refill"] = time.perf_counter() - t5
        self.prev_gray, self.prev_small = gray, small
        self.H_last = H_used
        for k, v in T.items():
            self.timing.setdefault(k, []).append(v)
        if os.environ.get("LITE_TIMING") and self.frame_no % 60 == 0:
            print("TIMING f", self.frame_no, {k: round(1000 * float(np.median(v)), 2) for k, v in self.timing.items()},
                  "p90", {k: round(1000 * float(np.percentile(v, 90)), 2) for k, v in self.timing.items()}, flush=True)
        return obs

    def _edge_points(self, small, lab, n_lab):
        """In each changed blob (largest first), its strongest-gradient pixels: a plain thing has no corners, but its
        outline is an edge; full-size coordinates."""
        if n_lab <= 1:
            return np.zeros((0, 1, 2), np.float32)
        sub, sg = lab[::2, ::2], small[::2, ::2].astype(np.float32)
        g = cv2.Sobel(sg, cv2.CV_32F, 1, 0) ** 2 + cv2.Sobel(sg, cv2.CV_32F, 0, 1) ** 2
        areas = np.bincount(sub.ravel(), minlength=n_lab)
        areas[0] = 0
        out = []
        for q in np.argsort(areas)[::-1][:EDGE_BLOBS]:
            if areas[q] == 0:
                break
            ys, xs = np.nonzero(sub == q)
            top = np.argsort(g[ys, xs])[::-1][:EDGE_PER_BLOB]
            out.append(np.c_[xs[top] * 4.0, ys[top] * 4.0])
        return np.concatenate(out).reshape(-1, 1, 2).astype(np.float32) if out else np.zeros((0, 1, 2), np.float32)

    def _region_outline(self, seed_small, flow, pad):
        """The outline from colour regions (half-size): edges where the colour gradient is beyond the window's noise
        (chi2(alpha, 6) units of its median), regions the pixels between them. A region is its when its own pixels are
        told better by 'moves with it' (the frame before carried by the camera, shifted by its flow) than by 'still'
        (carried by the camera only): a paired test of the two errors on its own pixels at alpha. A plain face changes only at
        its edges, but those pixels are the face's own, so the whole face is told at once. Kept: those connected to the
        seed (its changed blobs). None when nothing is told."""
        if self._rgb_small is None or getattr(self, "_carried_small", None) is None or not seed_small.any():
            return None
        hs, ws = seed_small.shape
        ys, xs = np.nonzero(seed_small)
        x0, x1 = int(max(0, xs.min() - pad)), int(min(ws, xs.max() + pad + 1))
        y0, y1 = int(max(0, ys.min() - pad)), int(min(hs, ys.max() + pad + 1))
        rgb = self._rgb_small[y0:y1, x0:x1].astype(np.float32)
        g2 = sum(cv2.Sobel(rgb[..., c], cv2.CV_32F, 1, 0) ** 2 + cv2.Sobel(rgb[..., c], cv2.CV_32F, 0, 1) ** 2 for c in range(3))
        gu = max(float(np.median(g2)) / _chi2(0.5, 6), 1e-3)
        edge = g2 > gu * _chi2(ME.ALPHA, 6)
        n, reg = cv2.connectedComponents((~edge).astype(np.uint8), connectivity=4)
        S = self.prev_small_now[y0:y1, x0:x1].astype(np.float32)
        C = self._carried_small.astype(np.float32)
        Mv = cv2.warpAffine(C, np.float32([[1, 0, flow[0] / 2], [0, 1, flow[1] / 2]]), (ws, hs), borderMode=cv2.BORDER_REPLICATE)
        dS = (S - C[y0:y1, x0:x1]) ** 2
        dM = (S - Mv[y0:y1, x0:x1]) ** 2
        # paired test on its own pixels: each pixel's 'still' error minus its 'moves with it' error; their mean against
        # their own spread (t = mean sqrt(n) / sd > Z(alpha)); a small misalignment summed over a big region no longer
        # passes, as its differences fall on both sides
        diff = (dS - dM).ravel()
        cnt = np.bincount(reg.ravel(), minlength=n).astype(float)
        sm = np.bincount(reg.ravel(), diff, n)
        sq = np.bincount(reg.ravel(), diff * diff, n)
        mean = sm / np.maximum(cnt, 1)
        var = np.maximum(sq / np.maximum(cnt, 1) - mean**2, 1e-9)
        moves = (cnt >= 2) & (mean * np.sqrt(cnt) / np.sqrt(var) > ME.Z(ME.ALPHA))
        moves[0] = False
        m = moves[reg] | seed_small[y0:y1, x0:x1]
        nl = self._not_light_small()
        if nl is not None:
            m &= nl[y0:y1, x0:x1]
        m = cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8))  # the edges between its regions are its own
        nc, cl = cv2.connectedComponents(m)
        keep = np.unique(cl[seed_small[y0:y1, x0:x1] & (cl > 0)])
        if len(keep) == 0:
            return None
        out = np.zeros((hs, ws), np.uint8)
        out[y0:y1, x0:x1] = np.isin(cl, keep)
        cs, _ = cv2.findContours(out, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        out = cv2.drawContours(np.zeros_like(out), cs, -1, 1, -1)
        self.drops["region_outline"] = self.drops.get("region_outline", 0) + 1
        return out

    def _set_mask_small(self, ms, shape):
        m = cv2.resize(ms, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
        self.object_mask = m
        yy, xx = np.nonzero(m)
        self.half = int(max(np.ptp(xx), np.ptp(yy)) / 2) + 1

    def _seed_small(self, pts):
        """The changed blobs (half-size) holding these points."""
        lab = self._lab
        xs = np.clip((pts[:, 0] / 2).astype(int), 0, lab.shape[1] - 1)
        ys = np.clip((pts[:, 1] / 2).astype(int), 0, lab.shape[0] - 1)
        ids = [q for q in np.unique(lab[ys, xs]) if q > 0]
        return np.isin(lab, ids) if ids else np.zeros(lab.shape, bool)

    def _rotation_fix(self, H, p0, p1):
        """The sensors' step corrected by a small rotation (3 numbers, exact for a turning camera at any depth): Gauss-
        Newton on the points, numeric Jacobian; then again on the points within Z(alpha) robust spreads (the moving
        ones and parallax left out)."""
        Kinv = np.linalg.inv(self.K)

        def Hw(w):
            return self.K @ cv2.Rodrigues(np.asarray(w, float))[0] @ Kinv @ H

        keep = np.ones(len(p0), bool)
        w = np.zeros(3)
        for rnd in range(2):
            for _ in range(2):
                r0 = (p1[keep] - self._carry(Hw(w), p0[keep])).ravel()
                J = np.stack([((p1[keep] - self._carry(Hw(w + 1e-5 * np.eye(3)[i]), p0[keep])).ravel() - r0) / 1e-5 for i in range(3)], axis=1)
                w = w - np.linalg.lstsq(J, r0, rcond=None)[0]
            mag = np.linalg.norm(p1 - self._carry(Hw(w), p0), axis=1)
            keep = mag <= ME.Z(ME.ALPHA) * max(1.4826 * float(np.median(mag)), 0.1)
            if keep.sum() < 6:
                break
        return Hw(w)

    def _across(self, t, p1, carried):
        """Each point's distance (px) from its epipolar line (through the epipole K t and where it is now), measured
        at where the plane would have carried it: its motion across the line."""
        e = self.K @ t
        l = np.cross(e, np.c_[p1, np.ones(len(p1))])
        return np.abs(np.sum(l * np.c_[carried, np.ones(len(p1))], axis=1)) / np.maximum(np.hypot(l[:, 0], l[:, 1]), 1e-12)

    @staticmethod
    def _translated(t, cov):
        """The camera's step has a translation the sensors are sure of (beyond their own error, at alpha)."""
        if t is None or cov is None:
            return False
        t = np.asarray(t, float)
        try:
            return float(t @ np.linalg.solve(np.asarray(cov, float), t)) > _chi2(ME.ALPHA, 3)
        except np.linalg.LinAlgError:
            return False

    def _refill(self, gray, avoid, n):
        if n <= 0:
            return np.zeros((0, 1, 2), np.float32)
        small = cv2.resize(gray, (gray.shape[1] // 2, gray.shape[0] // 2), interpolation=cv2.INTER_AREA)
        mask = None
        if avoid is not None and avoid.any():
            mask = (cv2.resize(avoid.astype(np.uint8), (small.shape[1], small.shape[0]), interpolation=cv2.INTER_NEAREST) == 0).astype(np.uint8) * 255
        p = cv2.goodFeaturesToTrack(small, int(n), 0.01, 6, mask=mask)
        return np.zeros((0, 1, 2), np.float32) if p is None else (p * 2.0).astype(np.float32)

    def _follow_cands(self, cands, H):
        """Each candidate continues the nearest one of last frame that it could have come from (the path rule)."""
        reach = self.reach_px
        for c in cands:
            best = None
            for o in self.lite_cands:
                pu, pv = self._carry(H, np.array([[o.u, o.v]]))[0]
                pu, pv = pu + o.flow[0], pv + o.flow[1]
                dist = np.hypot(c.u - pu, c.v - pv)
                if dist < reach and float(np.dot(c.flow, o.flow)) > 0 and (best is None or dist < best[0]):
                    best = (dist, o)
            if best is not None:
                c.hits = best[1].hits + 1
                c.travel = best[1].travel + c.speed
        self.lite_cands = cands
        self.candidates = cands

    def _proven(self):
        return [c for c in self.lite_cands if c.hits >= self.steady_frames and c.travel >= self.steady_travel]

    def _lock(self, gray, c, path):
        self.template = np.zeros(1)  # tracking
        self.tg_pts = c.pts.reshape(-1, 1, 2).astype(np.float32)
        self.u, self.v = c.u, c.v
        self.vel = c.flow.copy()
        self.lock_vel, self.lock_loom = c.flow.copy(), 0.0
        self.motion = [tuple(c.flow)]
        self.still_frames = 0
        self.lock_path = path
        self.col_pt = self.col_pb = self.col_odds = None
        reg = None
        if REGIONS and self._lab is not None:
            reg = self._region_outline(self._seed_small(c.pts), c.flow, (self.half * self.reach_sizes + self.reach_px) / 2)
        if reg is not None:
            self._set_mask_small(reg, gray.shape)
        elif self._lab is not None:
            self._mask_from_change(gray.shape, self._lab, self.half * self.reach_sizes + self.reach_px)
        else:
            self._mask_from_points(gray.shape)
        if COLOUR:
            self._learn_colour()
        self._refill_target(gray)
        return Observation("track", self.u, self.v, 1.0, self.half)

    # ------------------------------------------------------------------ appearance
    def _not_light_small(self):
        if self.light_map is None or self.object_map is None or "lightodds" not in FLAGS:
            return None
        return ~(self.light_map > self.object_map)[::2, ::2]

    def _learn_colour(self, own=False):
        """Its colours (inside its outline, light excluded) against those just around it (a ring as wide as half its
        size): p(colour | it) / (p(colour | it) + p(colour | around)); a colour seen in neither stays at 1/2 (unknown,
        not evidence). Around it is updated as it is followed (the last frames weigh most); its own colours are not."""
        if self.object_mask is None or self._rgb_small is None:
            return
        hs, ws = self._rgb_small.shape[:2]
        ms = (self.object_mask[::2, ::2][:hs, :ws] > 0)
        nl = self._not_light_small()
        if nl is not None:
            ms &= nl[:hs, :ws]
        if ms.sum() < 10:
            return
        r = max(int(self.half / 2 / 2), 2)
        ring = cv2.dilate(ms.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0
        ring &= ~ms
        q = _quant(self._rgb_small)
        t = np.bincount(q[ms], minlength=512).astype(float)
        b = np.bincount(q[ring], minlength=512).astype(float)
        pt, pb = (t + 1) / (t.sum() + 512), (b + 1) / (b.sum() + 512)
        if self.col_pt is None:
            self.col_pt, self.col_pb = pt, pb
        elif own:
            # an outline told by motion (its regions moved with it), not by the colours themselves: its colours are
            # learnt anew from it (a plain thing first seen as one edge strip is then known whole)
            self.col_pt = pt
            self.col_pb = 0.9 * self.col_pb + 0.1 * pb
        else:
            # its own colours stay as learnt at the lock: learning them from its own blob lets a neighbour it once
            # overlapped grow into it (self-confirmation); what is around it changes and is learnt as it goes
            self.col_pb = 0.9 * self.col_pb + 0.1 * pb
        self.col_odds = self.col_pt / (self.col_pt + self.col_pb)

    def _follow_colour(self, pred, reach):
        """Where its colours are, within where it can be (the reach window, half-size): the blob holding most of its
        points, else the one nearest the prediction. A blob reaching the window's inner edge runs on beyond where it can
        be: the colours cannot tell it from around it here (unknown) -> None."""
        if self.col_odds is None or self._rgb_small is None:
            return None
        hs, ws = self._rgb_small.shape[:2]
        cx, cy, r = pred[0] / 2, pred[1] / 2, reach / 2
        x0, x1 = int(max(0, cx - r)), int(min(ws, cx + r + 1))
        y0, y1 = int(max(0, cy - r)), int(min(hs, cy + r + 1))
        if x1 - x0 < 4 or y1 - y0 < 4:
            return None
        fg = self.col_odds[_quant(self._rgb_small[y0:y1, x0:x1])] > 0.5
        nl = self._not_light_small()
        if nl is not None:
            fg &= nl[y0:y1, x0:x1]
        fg = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, lab, stats, cents = cv2.connectedComponentsWithStats(fg)
        if n <= 1:
            return None
        pts = self.tg_pts.reshape(-1, 2) / 2 - [x0, y0]
        inside = (pts[:, 0] >= 0) & (pts[:, 0] < x1 - x0) & (pts[:, 1] >= 0) & (pts[:, 1] < y1 - y0)
        votes = np.bincount(lab[pts[inside, 1].astype(int), pts[inside, 0].astype(int)], minlength=n) if inside.any() else np.zeros(n)
        votes[0] = 0
        if votes.max() > 0:
            k = int(np.argmax(votes))
        else:
            d = np.hypot(cents[1:, 0] - (cx - x0), cents[1:, 1] - (cy - y0))
            k = 1 + int(np.argmin(d))
        x, y, bw, bh, area = stats[k]
        inner = ((x == 0 and x0 > 0) or (y == 0 and y0 > 0) or (x + bw == x1 - x0 and x1 < ws) or (y + bh == y1 - y0 and y1 < hs))
        if inner:
            self.drops["colour_unknown"] = self.drops.get("colour_unknown", 0) + 1
            return None
        ms = np.zeros((hs, ws), np.uint8)
        ms[y0:y1, x0:x1] = (lab == k)
        cs, _ = cv2.findContours(ms, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        ms = cv2.drawContours(np.zeros_like(ms), cs, -1, 1, -1)  # holes (highlights) are its own
        return ms, (2 * (cents[k][0] + x0), 2 * (cents[k][1] + y0))

    def _net_at(self, c, m):
        if m is None:
            return None
        xs = np.clip(c.pts[:, 0].astype(int), 0, m.shape[1] - 1)
        ys = np.clip(c.pts[:, 1].astype(int), 0, m.shape[0] - 1)
        return float(m[ys, xs].mean())

    def _acquire_lite(self, gray, small):
        """As baseline 039's rules: of the candidates the network does not call light (lightodds) and likelier an
        object than not, the fastest; of those moving with it (within 3 + 0.4 x its speed px, as _proven_region), the
        top (shadow and reflection lie below); wait until that one is proven (waitbest)."""
        cs = list(self.lite_cands)
        if "lightodds" in FLAGS:
            cs = [c for c in cs if not (self._net_at(c, self.light_map) is not None and self._net_at(c, self.object_map) is not None
                                        and self._net_at(c, self.light_map) > self._net_at(c, self.object_map))]
        if not cs:
            return Observation("acquire")
        likely = [c for c in cs if (self._net_at(c, self.object_map) or 1.0) > 0.5] or cs
        fast = max(likely, key=lambda c: c.speed)
        alike = [c for c in likely if np.hypot(*(c.flow - fast.flow)) <= 3 + 0.4 * fast.speed]
        if self.up is not None:
            best = max(alike, key=lambda c: c.u * self.up[0] + c.v * self.up[1])
        else:
            best = fast
        if not (best.hits >= self.steady_frames and best.travel >= self.steady_travel):
            return Observation("acquire")
        return self._lock(gray, best, f"lite@{best.u:.0f},{best.v:.0f}")

    def _maybe_switch_lite(self, gray, obs):
        """A rival about twice as fast takes over (switch2) if, as at the lock, the network does not call it light and
        calls it likelier an object, and it does not move with the target (its own shadow or reflection would)."""
        mine = float(np.hypot(*self.vel))
        for c in self._proven():
            if np.hypot(*(c.flow - self.vel)) <= 3 + 0.4 * max(c.speed, mine):
                continue  # moving with the target
            lo, ob = self._net_at(c, self.light_map), self._net_at(c, self.object_map)
            if "lightodds" in FLAGS and lo is not None and ob is not None and lo > ob:
                continue
            if ob is not None and ob <= 0.5:
                continue
            if np.hypot(c.u - self.u, c.v - self.v) > self.half + self.reach_px and c.speed > 2.0 * max(mine, STILL_PX):
                self.drops["switched"] = self.drops.get("switched", 0) + 1
                return self._lock(gray, c, f"switch@{c.u:.0f},{c.v:.0f}")
        return obs

    def _refill_target(self, gray):
        pts = self.tg_pts.reshape(-1, 2)
        if self.col_odds is not None and self.object_mask is not None and self.object_mask.any():
            m = (self.object_mask > 0).astype(np.uint8) * 255  # its colour outline
            need = N_TARGET - len(pts)
            if need > 0:
                p = cv2.goodFeaturesToTrack(gray, need, 0.01, 4, mask=m)
                if p is not None:
                    self.tg_pts = np.concatenate([self.tg_pts.reshape(-1, 1, 2), p.astype(np.float32)])
            return
        if len(pts) >= 3:
            # new points only within the hull of the points that move with it (not the outline, which may hold some
            # background)
            m = np.zeros(gray.shape, np.uint8)
            cv2.fillConvexPoly(m, cv2.convexHull(pts.astype(np.float32)).astype(np.int32), 255)
            m = cv2.dilate(m, np.ones((5, 5), np.uint8))
            need = N_TARGET - len(pts)
            if need > 0:
                p = cv2.goodFeaturesToTrack(gray, need, 0.01, 4, mask=m)
                if p is not None:
                    self.tg_pts = np.concatenate([self.tg_pts.reshape(-1, 1, 2), p.astype(np.float32)])
            return
        if self.object_mask is None or not self.object_mask.any():
            x0 = int(max(0, self.u - 20)); y0 = int(max(0, self.v - 20))
            m = np.zeros(gray.shape, np.uint8); m[y0:y0 + 40, x0:x0 + 40] = 255
        else:
            m = (self.object_mask > 0).astype(np.uint8) * 255
        need = N_TARGET - len(self.tg_pts)
        if need <= 0:
            return
        p = cv2.goodFeaturesToTrack(gray, need, 0.01, 4, mask=m)
        if p is not None:
            self.tg_pts = np.concatenate([self.tg_pts.reshape(-1, 1, 2), p.astype(np.float32)])

    def _mask_from_change(self, shape, lab, reach):
        """The outline: the changed blobs (half-size) its points fall in, holes filled (a plain thing changes only at
        its edges), kept within reach of where it is; the points' hull when no changed blob holds them."""
        pts = self.tg_pts.reshape(-1, 2)
        xs = np.clip((pts[:, 0] / 2).astype(int), 0, lab.shape[1] - 1)
        ys = np.clip((pts[:, 1] / 2).astype(int), 0, lab.shape[0] - 1)
        ids = [q for q in np.unique(lab[ys, xs]) if q > 0]
        if not ids:
            self._mask_from_points(shape)
            return
        m = np.isin(lab, ids).astype(np.uint8)
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        m = cv2.drawContours(np.zeros_like(m), cs, -1, 1, -1)
        m = cv2.resize(m, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
        near = np.zeros(shape, np.uint8)
        cv2.circle(near, (int(self.u), int(self.v)), int(reach), 1, -1)
        m &= near
        if self.light_map is not None and self.object_map is not None and "lightodds" in FLAGS:
            m &= ~(self.light_map > self.object_map)  # shade and reflection change with it too: not its outline
        if m.sum() < 30:
            self._mask_from_points(shape)
            return
        self.object_mask = m
        yy, xx = np.nonzero(m)
        self.half = int(max(np.ptp(xx), np.ptp(yy)) / 2) + 1

    def _mask_from_points(self, shape):
        pts = self.tg_pts.reshape(-1, 2)
        m = np.zeros(shape, np.uint8)
        if len(pts) >= 3:
            hull = cv2.convexHull(pts.astype(np.float32)).astype(np.int32)
            cv2.fillConvexPoly(m, hull, 1)
        self.object_mask = m
        ys, xs = np.nonzero(m)
        self.half = int(max(np.ptp(xs), np.ptp(ys)) / 2) + 1 if len(xs) else self.half

    def _follow_target(self, gray, H, small, lab):
        """Its own points first; when too few survive (a plain ball has few corners), the moving candidate where it
        should be (within the tracker's reach, moving its way) takes over, as baseline 039 follows a region; with
        neither, it is carried on as predicted, up to max_misses frames."""
        cu, cv_ = self._carry(H, np.array([[self.u, self.v]]))[0]
        pred = np.array([cu + self.vel[0], cv_ + self.vel[1]])
        slack = 1.0 + 0.5 * self.misses
        reach = (self.half * self.reach_sizes + self.reach_px + 2 * np.hypot(*self.vel)) * slack
        new, ok = self._lk(self.prev_gray, gray, self.tg_pts)
        col = self._follow_colour(pred, reach) if COLOUR else None
        own = None
        if ok.sum() >= 3:
            p0, p1 = self.tg_pts[ok].reshape(-1, 2), new[ok].reshape(-1, 2)
            res = p1 - self._carry(H, p0)
            if col is not None:
                # its points are those on its colours (shade and floor points below it are not)
                ms = cv2.dilate(col[0], np.ones((3, 3), np.uint8))
                xs = np.clip((p1[:, 0] / 2).astype(int), 0, ms.shape[1] - 1)
                ys = np.clip((p1[:, 1] / 2).astype(int), 0, ms.shape[0] - 1)
                keep = ms[ys, xs] > 0
            else:
                # the reference is its predicted motion, not the points' median (once background points are the most,
                # the median is the background's); "moving with it" as baseline 039's rule: within 3 + 0.4 x its speed
                ref = self.vel if len(self.motion) else np.median(res, axis=0)
                keep = np.linalg.norm(res - ref, axis=1) <= 3 + 0.4 * float(np.hypot(*ref))
            self.tg_pts = p1[keep].reshape(-1, 1, 2).astype(np.float32)
            own = np.median(res[keep], axis=0) if keep.sum() >= 3 else None
        else:
            self.tg_pts = np.zeros((0, 1, 2), np.float32)
        if own is None and col is not None:
            own = np.array(col[1]) - np.array([cu, cv_])  # its colour blob's move beyond the camera's
        if own is None:
            near = [c for c in self.lite_cands if np.hypot(c.u - pred[0], c.v - pred[1]) <= reach
                    and (np.hypot(*self.vel) <= STILL_PX or float(np.dot(c.flow, self.vel)) > 0)]
            if near:
                c = min(near, key=lambda c: np.hypot(c.u - pred[0], c.v - pred[1]))
                self.tg_pts = c.pts.reshape(-1, 1, 2).astype(np.float32)
                own = c.flow
                self.drops["by_candidate"] = self.drops.get("by_candidate", 0) + 1
        if own is None:
            self.misses += 1
            self.u, self.v = float(pred[0]), float(pred[1])
            self.vel *= 0.9
            if self.misses >= self.max_misses:
                self._drop_target("lite_lost")
                self.lost_left = 15
                return Observation("acquire")
            return Observation("track", self.u, self.v, 0.5, self.half)
        self.misses = 0
        self.vel = 0.6 * self.vel + 0.4 * own
        self.motion = (self.motion + [tuple(own)])[-15:]
        pts = self.tg_pts.reshape(-1, 2)
        if col is not None:
            self.u, self.v = float(col[1][0]), float(col[1][1])
        elif len(pts):
            self.u, self.v = float(np.median(pts[:, 0])), float(np.median(pts[:, 1]))
        self.still_frames = self.still_frames + 1 if np.hypot(*own) <= STILL_PX else 0
        timeout = 45 if "stophold" in FLAGS else self.motion_timeout  # the user's 3 s at 15 fps (stophold)
        if self.still_frames >= timeout:
            self._drop_target("lite_still")
            return Observation("acquire")
        if col is not None:
            m = cv2.resize(col[0], (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_NEAREST)
            self.object_mask = m
            yy, xx = np.nonzero(m)
            self.half = int(max(np.ptp(xx), np.ptp(yy)) / 2) + 1
            self._learn_colour()
        else:
            reg = None
            if REGIONS and len(self.tg_pts):
                reg = self._region_outline(self._seed_small(self.tg_pts.reshape(-1, 2)), own, reach / 2)
            if reg is not None:
                self._set_mask_small(reg, gray.shape)
                if COLOUR:
                    self._learn_colour(own=True)
            else:
                self._mask_from_change(gray.shape, lab, reach)
        if self.frame_no % REFILL_EVERY == 0 or len(self.tg_pts) < N_TARGET // 2:
            self._refill_target(gray)
        self.belief.step()
        return Observation("track", self.u, self.v, 1.0, self.half)

    def still_frames_needed(self):
        return max(int(getattr(self, "still_frames_window", 15)), 2)
