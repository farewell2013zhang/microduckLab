"""The lite tracker with the on-board net (design 042/043): the net (on the NPU, every NET_EVERY-th frame, timed apart)
says which pixels are moving solids; the CPU keeps the camera step (sensors + LK check), the candidates' paths, the
rules (baseline 039's), and carries the target's outline between net frames.

  candidates: on net frames, the connected blobs of the net's decision 'moving'; each continues the nearest blob of the
    previous net frame it could have come from (carried by the camera steps since and its own motion), within reach and
    moving its way; its motion = its centre's shift beyond the camera's, per frame; proven by the path rule (steady
    frames, travel); the fastest proven, of those moving with it the top one (shadows and reflections lie below), once
    proven (waitbest); a rival ~2x faster and apart takes over (switch2);
  target: its LK points give its motion every frame; its outline is carried (camera step + its motion); on net frames
    the blob overlapping the carried outline most (else the nearest within reach moving its way) is its new outline;
    with none it coasts up to max_misses; still for 45 frames: dropped (stophold).
"""

from __future__ import annotations

import time

import cv2
import os

import numpy as np

from lite_tracker import N_BG, N_TARGET, REFILL_EVERY, STILL_PX, LiteCandidate, LiteTracker
from tracker import FLAGS, Observation
import motion_evidence as ME
import appearance as AP

GROW_LEVEL = float(np.log((1 - ME.ALPHA) / ME.ALPHA))  # design 047's decision level (ALPHA = 0.001: 6.9)


class NetCandidate(LiteCandidate):
    def __init__(self, u, v, flow, pts, label, area):
        super().__init__(u, v, flow, pts)
        self.label, self.area = label, area


class NetTracker(LiteTracker):
    def __init__(self, K, **kw):
        super().__init__(K, **kw)
        self.H_since = np.eye(3)  # the camera's steps since the last net frame
        self.frames_since = 0
        self.blob_lab = None

    # ------------------------------------------------------------------ the frame
    def update(self, rgb, R_prev_to_curr, detect=True, H=None, blobs=None, up=None, object_map=None, fovea=None, light_map=None,
               cam_t=None, cam_t_cov=None, net=None):
        T = {}
        t0 = time.perf_counter()
        self.up = up
        self.belief.new_frame()
        self.frame_no += 1
        gray = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (5, 5), 0)
        self._rgb = rgb
        self._pts_ev = []  # (points, own motion beyond the camera's) followed this frame - design 047's evidence
        self._bg_s2 = None
        self._own_s2 = None
        T["pre"] = time.perf_counter() - t0
        if self.prev_gray is None or H is None:
            self.prev_gray = gray
            self.bg_pts = self._refill(gray, None, N_BG)
            return Observation("acquire")
        # camera: the sensors' step, a small rotation fitted on the points a robust fit keeps (as LiteTracker robrot)
        t1 = time.perf_counter()
        H_used = H
        # searched from where the sensors' step puts each point (a fast turn is beyond LK's reach from scratch)
        bg_new, ok = self._lk(self.prev_gray, gray, self.bg_pts, self._carry(H, self.bg_pts).reshape(-1, 1, 2).astype(np.float32))
        import os
        if os.environ.get("NET_DEBUG") and self.frame_no in {int(x) for x in os.environ["NET_DEBUG"].split(",")}:
            print("DBGCAM f", self.frame_no, "bg", len(self.bg_pts), "ok", int(ok.sum()),
                  "sensor-predicted residual med", np.round(np.median(bg_new[ok].reshape(-1, 2) - self._carry(H, self.bg_pts[ok]), 0), 2) if ok.any() else None, flush=True)
            if os.environ.get("BGDUMP") and ok.any():
                for q0, q1 in zip(self.bg_pts[ok].reshape(-1, 2), bg_new[ok].reshape(-1, 2) - self._carry(H, self.bg_pts[ok].reshape(-1, 2))):
                    print("BG", self.frame_no, int(q0[0]), int(q0[1]), np.round(q1, 1).tolist(), flush=True)
        bg_in = None
        if ok.sum() >= 12:
            p0, p1 = self.bg_pts[ok].reshape(-1, 2), bg_new[ok].reshape(-1, 2)
            A, inl = cv2.estimateAffinePartial2D(self._carry(H, p0).astype(np.float32), p1.astype(np.float32), method=cv2.RANSAC, ransacReprojThreshold=2.0)
            if A is not None and inl is not None and inl.sum() >= 6:
                k = inl.ravel() > 0
                H_used = self._rotation_fix(H, p0[k], p1[k])
                if os.environ.get("NET_BGIN") == "1":
                    # (user 2026-11-19) a background point is kept only while it fits the camera: one off the fit
                    # moves on its own (55 of 105 points had been dragged along by a capsule's shadow and outvoted the
                    # still world: the fitted step 9 px off the sensors' right one, a still box 'moving' 8.8 px a frame,
                    # capsule_carpet_s303 f103); refilled from the picture as before
                    bg_in = p1[k]
                # LK's noise unit (per component) from the background points' residuals: |d|^2 ~ s2 chi2(2)
                d_ = p1[k] - self._carry(H_used, p0[k])
                self._bg_s2 = float(np.median((d_ ** 2).sum(1))) / ME.chi2_level(0.5, 2)
        if os.environ.get("NET_DEBUG") and self.frame_no in {int(x) for x in os.environ["NET_DEBUG"].split(",")}:
            c_ = np.array([[rgb.shape[1] / 2, rgb.shape[0] / 2]])
            print("DBGFIX f", self.frame_no, "sensor step at centre", np.round(self._carry(H, c_)[0] - c_[0], 2).tolist(),
                  "fitted", np.round(self._carry(H_used, c_)[0] - c_[0], 2).tolist(), flush=True)
        self.frames_since += 1
        T["camera"] = time.perf_counter() - t1
        # candidates from the net's blobs
        t2 = time.perf_counter()
        fresh = net is not None
        if fresh:
            self._net_candidates(net, gray, H_used)
        elif os.environ.get("NET_MID") == "1" and self.lite_cands:
            self._mid_evidence(gray, H_used)
        T["cands"] = time.perf_counter() - t2
        # the target
        t3 = time.perf_counter()
        obs = Observation("acquire")
        if self.tracking:
            obs = self._follow(gray, H_used, net)
            if self.tracking and fresh and detect and "switch2" in FLAGS:
                obs = self._maybe_switch_net(gray, obs)
        if not self.tracking and detect and fresh:
            obs = self._acquire_net(gray)
        T["target"] = time.perf_counter() - t3
        t4 = time.perf_counter()
        keep = bg_new[ok] if len(bg_new) else bg_new
        if os.environ.get("NET_BGIN") == "1":
            if bg_in is not None:
                keep = bg_in
            # one point per refill spacing (goodFeaturesToTrack's 6 px at half size): points carried onto one spot
            # (several on one pixel of the shadow's edge) are one measure, not several votes
            q = keep.reshape(-1, 2)
            if len(q) > 1:
                d2 = ((q[:, None] - q[None]) ** 2).sum(-1)
                drop = np.zeros(len(q), bool)
                for i_ in range(len(q)):
                    if not drop[i_]:
                        drop[i_ + 1:] |= d2[i_, i_ + 1:] < 12.0 ** 2
                keep = q[~drop]
        if len(keep) < N_BG * 0.7 or self.frame_no % REFILL_EVERY == 0:
            extra = self._refill(gray, self.object_mask, N_BG - len(keep))
            keep = np.concatenate([keep.reshape(-1, 1, 2), extra]) if len(extra) else keep
        self.bg_pts = keep.reshape(-1, 1, 2).astype(np.float32)
        T["refill"] = time.perf_counter() - t4
        if fresh:
            self.H_since, self.frames_since = np.eye(3), 0
        self.prev_gray = gray
        for k_, v in T.items():
            self.timing.setdefault(("net:" if fresh else "mid:") + k_, []).append(v)
        if os.environ.get("LITE_TIMING") and self.frame_no % 60 == 0:
            print("TIMING f", self.frame_no, {k_: round(1000 * float(np.median(v)), 2) for k_, v in sorted(self.timing.items())},
                  "p90", {k_: round(1000 * float(np.percentile(v, 90)), 2) for k_, v in sorted(self.timing.items())}, flush=True)
        return obs

    # ------------------------------------------------------------------ candidates
    def _net_candidates(self, net, gray, H):
        """Blobs of the net's decision; each one's motion from LK points on it (this frame back to the one before,
        beyond the camera's step) - a blob's centre jumps as its shape changes (a still box half taken, a shadow's
        corner) and looked fast; its centre's shift only when it has fewer than 3 points. Its light: the mean of the
        net's p(light) over it."""
        mask = net["mask"].astype(np.uint8)
        n, lab, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
        self.blob_lab = lab
        k = max(self.frames_since, 1)
        # LK points on the blobs
        pts_flow, pts_of, pts_res = {}, {}, {}
        pmask = mask
        self.net_count = getattr(self, "net_count", 0) + 1
        if os.environ.get("NET_ROI") == "1" and self.tracking and self.net_count % 2 == 1 and n > 1:
            # (user 2026-11-18: once locked, look near the target) on every 2nd net frame only the blobs near the
            # target are measured on their own points (its reach as _follow searches, carried by the camera's step);
            # the others keep their path by their centres (unmeasured: they cannot switch the lock this frame) and are
            # measured on the net frame after - a faster rival is found at most one net frame later (user: a late
            # switch is not a failure)
            cu, cv_ = self._carry(H, np.array([[self.u, self.v]]))[0]
            R = self.half * self.reach_sizes + self.reach_px + 2 * np.hypot(*self.vel)
            x, y, bw, bh = stats[1:, 0], stats[1:, 1], stats[1:, 2], stats[1:, 3]
            near = (x <= cu + R) & (x + bw >= cu - R) & (y <= cv_ + R) & (y + bh >= cv_ - R)
            pmask = np.isin(lab, np.nonzero(near)[0] + 1).astype(np.uint8) if near.any() else np.zeros_like(mask)
        if n > 1 and pmask.any():
            p = self._gftt(gray, 12 * (n - 1), 0.01, 3, pmask)
            if p is not None:
                # started where the camera's step puts each point in the frame before: LK then measures only the
                # point's own motion (from scratch, a fast turn of ~36 px a frame is beyond its reach of ~30 px, and a
                # plain box's edge was 'found' short of it: a still box seen moving 13 px a frame, capsule f35)
                p = p.astype(np.float32)
                guess = self._carry(np.linalg.inv(H), p).reshape(-1, 1, 2).astype(np.float32)
                back, ok = self._lk(gray, self.prev_gray, p, guess)
                if ok.any():
                    p1 = p.reshape(-1, 2)[ok]
                    res = p1 - self._carry(H, back.reshape(-1, 2)[ok])
                    self._pts_ev.append((p1, res))
                    ids = lab[np.clip(p1[:, 1].astype(int), 0, lab.shape[0] - 1), np.clip(p1[:, 0].astype(int), 0, lab.shape[1] - 1)]
                    if os.environ.get("NET_DEBUG") and self.frame_no in {int(x) for x in os.environ["NET_DEBUG"].split(",")}:
                        for i in np.unique(ids):
                            if i > 0:
                                print("PTS f", self.frame_no, "blob", int(i), np.round(res[ids == i], 1).tolist(), flush=True)
                    for i in np.unique(ids):
                        if i > 0 and (ids == i).sum() >= 3:
                            pts_flow[int(i)] = np.median(res[ids == i], axis=0)
                            pts_of[int(i)] = p1[ids == i]
                            pts_res[int(i)] = res[ids == i]
        if os.environ.get("NET_PATCH") == "1":
            # (user 2026-11-18) a blob with fewer than 3 corner points: its centre's shift is no evidence (a still
            # box's false blob changes shape as the camera turns and its centre drifts one way, hall_wood_window f8);
            # it is measured as one patch - one LK window over its whole box (+8 px, as _gftt), started where the
            # camera's step puts it: the structure inside (the box's edge) decides; a still edge measures ~0. No
            # structure or forward-backward disagreement: unmeasured (unknown) as before.
            for i in range(1, n):
                if i in pts_flow or (pmask is not mask and not pmask[lab == i].any()):
                    continue
                x, y, bw, bh = stats[i][:4]
                win = int(max(bw, bh)) + 16
                win += 1 - win % 2
                c0 = np.array([[x + bw / 2.0, y + bh / 2.0]], np.float32)
                g = self._carry(np.linalg.inv(H), c0).reshape(1, 1, 2).astype(np.float32)
                b1, st, _ = cv2.calcOpticalFlowPyrLK(gray, self.prev_gray, c0.reshape(1, 1, 2), g.copy(), winSize=(win, win),
                                                     maxLevel=2, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
                if st[0, 0] != 1:
                    continue
                f1, st2, _ = cv2.calcOpticalFlowPyrLK(self.prev_gray, gray, b1, c0.reshape(1, 1, 2).copy(), winSize=(win, win),
                                                      maxLevel=2, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
                if st2[0, 0] != 1 or np.hypot(*(f1.reshape(2) - c0[0])) >= 1.0:
                    continue
                pts_flow[int(i)] = c0[0] - self._carry(H, b1.reshape(1, 2))[0]
                if os.environ.get("NET_DEBUG") and self.frame_no in {int(x) for x in os.environ["NET_DEBUG"].split(",")}:
                    print("PATCH f", self.frame_no, "blob", i, "box", (int(x), int(y), int(bw), int(bh)), "win", win,
                          "flow", np.round(pts_flow[int(i)], 2).tolist(), flush=True)
        light_sum = np.zeros(n)  # each blob's light, summed on its own box (not over the whole picture)
        for i in range(1, n):
            x, y, bw, bh = stats[i][:4]
            light_sum[i] = float(net["light"][y:y + bh, x:x + bw][lab[y:y + bh, x:x + bw] == i].sum(dtype=np.float64))
        # each blob of the net frame before is continued by at most one blob now: the nearest pairs first (several
        # small blobs next to the target all took its path and, without points, a centre-to-centre "motion")
        pairs = []
        for i in range(1, n):
            for j, o in enumerate(self.lite_cands):
                pu, pv = self._carry(self.H_since, np.array([[o.u, o.v]]))[0] + k * o.flow
                d = float(np.hypot(cents[i][0] - pu, cents[i][1] - pv))
                if d < self.reach_px + np.sqrt(max(o.area, 1) / np.pi):
                    pairs.append((d, i, j))
        parent, used = {}, set()
        for d, i, j in sorted(pairs):
            if i not in parent and j not in used:
                parent[i] = self.lite_cands[j]
                used.add(j)
        still_split = set()
        if os.environ.get("NET_SPLIT") in ("1", "2", "3"):
            # (user 2026-11-18, one-object rule: adjacent regions moving differently are split) a blob continuing a
            # moving one, its corner points split by their own motion - each to the nearer of its parent's motion and
            # still: a ball passing a still box made one blob with both (hall_wood_window_s310 f113: 8 points ~0, 4 at
            # 3-5 px a frame), measured still by their median, and took the ball's history and the lock. Both groups
            # with 3 points or more: its pixels go to the group of their nearest point; the moving part continues the
            # parent, the still part is a new blob. Only the still group with 3 or more: the blob is still - not the
            # parent's continuation (unknown where the mover is: no sighting this frame).
            stats, cents = list(stats), list(cents)
            for i in range(1, n):
                o, r = parent.get(i), pts_res.get(i)
                if o is None or r is None or np.hypot(*o.flow) <= STILL_PX:
                    continue
                dm, ds = np.linalg.norm(r - o.flow, axis=1), np.linalg.norm(r, axis=1)
                mov = dm < ds
                if os.environ.get("NET_SPLIT") in ("2", "3"):
                    # still: within the still limit (1 px a frame); points neither still nor with the parent (an
                    # occlusion edge's false motion, -4 px a frame where a box passed another: boxes_tile f93) go to
                    # neither group - they made the 'still' part move backwards and take the mover's history
                    stl = ds <= STILL_PX
                    mov = mov & ~stl
                    r_, p_ = r[mov | stl], pts_of[i][mov | stl]
                    mov = mov[mov | stl]
                    r, pts_of[i] = r_, p_
                if (~mov).sum() < 3:
                    continue
                if mov.sum() < 3:
                    del parent[i]
                    still_split.add(i)
                    continue
                x, y, bw, bh = stats[i][:4]
                sub = lab[y:y + bh, x:x + bw]
                blob = sub == i
                pp = np.clip((pts_of[i] - [x, y]).astype(int), 0, [bw - 1, bh - 1])
                if os.environ.get("NET_SPLIT") == "3":
                    # (user 2026-11-19) the cut along colour boundaries: the blob's box cut into colour regions
                    # (design 044's colour edges); each point votes for the regions it lies in or touches (corners lie
                    # on edges); a region goes to the still part when its still votes outnumber its moving ones - a
                    # region without votes, or tied, stays with the mover (unknown: not cut). Edge pixels: still only
                    # next to a still region and no moving one. (Nearest point cut a plain box through its middle:
                    # its inside, without corners, went with the table legs' still points - bedroom_s321 f47.)
                    import boundary as BD
                    edge = BD.colour_edges(np.ascontiguousarray(self._rgb[y:y + bh, x:x + bw]))
                    nreg, reg = cv2.connectedComponents((~edge).astype(np.uint8), connectivity=4)
                    vs, vm = np.zeros(nreg), np.zeros(nreg)
                    for (px_, py_), m_ in zip(pp, mov):
                        ids_ = np.unique(reg[max(0, py_ - 1):py_ + 2, max(0, px_ - 1):px_ + 2])
                        ids_ = ids_[ids_ > 0]
                        (vm if m_ else vs)[ids_] += 1
                    st_reg = vs > vm
                    st_reg[0] = False
                    sr = st_reg[reg]
                    mr = (reg > 0) & ~sr
                    k3 = np.ones((3, 3), np.uint8)
                    near_s = cv2.dilate(sr.astype(np.uint8), k3) > 0
                    near_m = cv2.dilate(mr.astype(np.uint8), k3) > 0
                    part = blob & (sr | (edge & near_s & ~near_m))
                else:
                    mark = np.ones((bh, bw), np.uint8)
                    mark[pp[:, 1], pp[:, 0]] = 0
                    _, near = cv2.distanceTransformWithLabels(mark, cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL)
                    # each point's label in the transform: the one at its own pixel
                    grp = np.zeros(near.max() + 1, bool)
                    grp[near[pp[:, 1], pp[:, 0]]] = ~mov
                    part = blob & grp[near]
                if not part.any() or part.sum() == blob.sum():
                    continue
                L = n
                n += 1
                sub[part] = L
                ys_, xs_ = np.nonzero(part)
                stats.append(np.array([x, y, bw, bh, int(part.sum())]))
                cents.append(np.array([xs_.mean() + x, ys_.mean() + y]))
                ys_, xs_ = np.nonzero(sub == i)
                stats[i] = np.array([x, y, bw, bh, int(len(xs_))])
                cents[i] = np.array([xs_.mean() + x, ys_.mean() + y])
                pts_flow[L], pts_of[L], pts_res[L] = np.median(r[~mov], axis=0), pts_of[i][~mov], r[~mov]
                pts_flow[i], pts_of[i], pts_res[i] = np.median(r[mov], axis=0), pts_of[i][mov], r[mov]
                still_split.add(L)
                light_sum = np.append(light_sum, float(net["light"][y:y + bh, x:x + bw][part].sum(dtype=np.float64)))
                light_sum[i] = float(net["light"][y:y + bh, x:x + bw][sub == i].sum(dtype=np.float64))
                if os.environ.get("NET_DEBUG") and self.frame_no in {int(x_) for x_ in os.environ["NET_DEBUG"].split(",")}:
                    print("SPLIT f", self.frame_no, "blob", i, "moving", int(mov.sum()), "px", int(stats[i][4]), "still", int((~mov).sum()), "px", int(part.sum()), flush=True)
        cands = []
        for i in range(1, n):
            u, v = float(cents[i][0]), float(cents[i][1])
            ys, xs = np.nonzero(lab[stats[i][1]:stats[i][1] + stats[i][3], stats[i][0]:stats[i][0] + stats[i][2]] == i)
            pts = np.c_[xs + stats[i][0], ys + stats[i][1]][:: max(1, len(xs) // 20)].astype(np.float32)
            c = NetCandidate(u, v, np.zeros(2), pts, i, int(stats[i][4]))
            c.light = float(light_sum[i] / max(stats[i][4], 1))
            c.still_split = i in still_split
            c.measured = i in pts_flow  # its motion from its own points; else from its centre's shift: unknown, not fast
            o = parent.get(i)
            if i in pts_flow:
                c.flow = np.asarray(pts_flow[i], float)
            elif o is not None:
                cu, cv_ = self._carry(self.H_since, np.array([[o.u, o.v]]))[0]
                c.flow = np.array([u - cu, v - cv_]) / k
            c.travel = float(np.hypot(*c.flow)) * k
            c.lk_pts = pts_of.get(i)
            c.mid_flow = None
            mid = getattr(o, "mid_flow", None) if o is not None else None
            if mid is not None:
                # NET_MID (user 2026-11-18): the frame in between was measured on its own points; the evidence is
                # counted at the camera's 15 fps - this frame's step and the in-between one, each measured
                c.travel = float(np.hypot(*c.flow)) * (k - 1) + float(np.hypot(*mid))
            # where it was first seen, carried by the camera's steps since (its displacement, NET_DISP)
            c.origin = (self._carry(self.H_since, np.asarray(o.origin, float)[None])[0] if o is not None and hasattr(o, "origin")
                        else np.array([u, v], float))
            if o is not None and (np.hypot(*o.flow) <= STILL_PX or float(np.dot(c.flow, o.flow)) > 0):  # moving its way
                c.hits = o.hits + 1
                if mid is not None and (np.hypot(*o.flow) <= STILL_PX or float(np.dot(mid, o.flow)) > 0):
                    c.hits += 1  # the in-between sighting, moving its way
                c.travel += o.travel
            if os.environ.get("NET_DISP") == "1":
                # (user 2026-11-18) how far it has moved is its NET displacement from where it was first seen, the
                # camera's share taken out - not the length of its path: a still box's false blob whose centre jitters
                # +-1 px a frame summed 8 px of path in 7 sightings and was locked (walker_on_tile f15)
                c.travel = float(np.hypot(u - c.origin[0], v - c.origin[1]))
            # (user 2026-11-20) a lock needs at least NET_MINAREA pixels (~7x7): a smaller blob is not measurable as an
            # object - it never starts, takes or replaces a lock (walker_on_tile_s304 f100: a 2 px lock coasted off the box)
            c.small = c.area < int(os.environ.get("NET_MINAREA", "0"))
            c.pts_res = pts_res.get(i)
            c.box = tuple(int(v) for v in stats[i][:4])
            if os.environ.get("NET_SEETHRU") in ("1", "2") and np.hypot(*c.flow) > STILL_PX:
                c.seethru = self._seethru(gray, H, lab, stats[i], i, c.flow)
                rs = pts_res.get(i)
                if os.environ.get("NET_SEETHRU") == "2" and not c.seethru and rs is not None and c.measured:
                    # (user 2026-11-20) a thin shadow has no interior: its own corner points - its rim moving with the
                    # target, the floor's texture inside it still - a blob measured moving with significantly many
                    # still points (more than 1% false matches explain, binomial at ALPHA) is see-through or mixed
                    # with something still: not taken as the target's
                    from math import comb
                    n_, k_ = len(rs), int((np.linalg.norm(rs, axis=1) <= STILL_PX).sum())
                    tail = sum(comb(n_, j) * 0.01 ** j * 0.99 ** (n_ - j) for j in range(k_, n_ + 1)) if k_ > 0 else 1.0
                    # (user 2026-11-20) only a shadow's shape: the still points enclosed by the moving ones (its rim
                    # moves all round it); still points off to one side are a mover joined to something still
                    # (walker_on_tile_s304 f98: the box with the background beside it), not see-through
                    po = pts_of.get(i)
                    stl = np.linalg.norm(rs, axis=1) <= STILL_PX
                    enclosed = False
                    if tail <= ME.ALPHA and po is not None and (~stl).sum() >= 3:
                        hull = cv2.convexHull(po[~stl].astype(np.float32))
                        cs = po[stl].mean(0)
                        enclosed = cv2.pointPolygonTest(hull, (float(cs[0]), float(cs[1])), False) > 0
                    if enclosed:
                        c.seethru = True
                        if os.environ.get("NET_DEBUG") and self.frame_no in {int(x_) for x_ in os.environ["NET_DEBUG"].split(",")}:
                            print("SEETHRU-PTS f", self.frame_no, "blob", i, "pts", n_, "still", k_, flush=True)
                if c.seethru:
                    c.light = 1.0  # see-through: the net's light in effect (never taken, never switched to)
            cands.append(c)
        self.lite_cands = cands
        self.candidates = cands

    def _unlike(self, c, carried):
        """design 051: the blob looks like the target's surroundings, not like the target (True); unknown -> False"""
        ap = getattr(self, "appear", None)
        if ap is None or carried is None or not carried.any():
            return False
        u = getattr(c, "_unlike", None)
        if u is None:
            x, y, w, h = c.box
            crop = self._rgb[y:y + h, x:x + w]
            if getattr(self, "_ap_frame", None) != self.frame_no:  # the target's own test, once a frame
                bx, by, bw, bh = cv2.boundingRect(carried.astype(np.uint8))
                self._ap_frame = self.frame_no
                self._ap_ok = ap.evidence(self._rgb[by:by + bh, bx:bx + bw], carried[by:by + bh, bx:bx + bw] > 0) >= AP.LEVEL
            if self._ap_ok:
                u = ap.evidence(crop, self.blob_lab[y:y + h, x:x + w] == c.label) <= -AP.LEVEL
            else:
                u = False  # the models cannot tell target from surroundings: no evidence
            c._unlike = u
            if os.environ.get("NET_DEBUG") and self.frame_no in {int(x_) for x_ in os.environ["NET_DEBUG"].split(",")}:
                print("APPEAR f", self.frame_no, "blob", c.label, "at", (round(c.u), round(c.v)), "area", c.area, "unlike", u, flush=True)
        return u

    @staticmethod
    def _not_with(c, own):
        """(user 2026-11-20) NET_PTSWITH: a blob is the target's only when its own points move with the target - point
        by point, not their median (walker_on_wood f131: 36 of 43 points still, median 2 px a frame, taken; the lock's
        points then sat on the floor and it followed still things). Not the target's: significantly many still points
        (more than 1% false matches explain, binomial at ALPHA) and at most half moving with the target. The target
        not measured moving, or the blob without points: no evidence."""
        rs = getattr(c, "pts_res", None)
        if rs is None or own is None or np.hypot(*own) <= STILL_PX:
            return False
        from math import comb
        n = len(rs)
        k = int((np.linalg.norm(rs, axis=1) <= STILL_PX).sum())
        w = int((np.linalg.norm(rs - np.asarray(own), axis=1) <= 3 + 0.4 * np.hypot(*own)).sum())
        tail = sum(comb(n, j) * 0.01 ** j * 0.99 ** (n - j) for j in range(k, n + 1)) if k > 0 else 1.0
        return tail <= ME.ALPHA and w <= n / 2

    def _seethru(self, gray, H, lab, st, i, flow):
        """(user 2026-11-20, design 050 v2) A shadow is the floor with less light: inside it the floor's own texture
        stays where it was (still against the camera) while the blob moves. LK on the blob's interior - beyond LK's
        window (7 px) and the blur's radius from its rim - from this frame back to the one before, guessed by the camera
        step; kept when the forward-backward check holds (0.5 px). A moving solid's interior moves with it: a point
        found still there is a false match, taken as at most P0 = 1% of points. See-through when the still points
        are too many for that (binomial tail <= ALPHA) and the points moving with the blob are not (else a solid and
        its shadow in one blob). No interior or no points: unknown, nothing changed."""
        x, y, bw, bh = st[:4]
        m = np.pad((lab[y:y + bh, x:x + bw] == i).astype(np.uint8), 9)  # outside the box: not the blob
        inner = cv2.erode(m, np.ones((17, 17), np.uint8))[9:-9, 9:-9]
        ys, xs = np.nonzero(inner)
        if len(xs) == 0:
            return None
        q1 = (np.c_[xs + x, ys + y][:: max(1, len(xs) // 60)]).astype(np.float32).reshape(-1, 1, 2)
        g = self._carry(np.linalg.inv(H), q1.reshape(-1, 2)).reshape(-1, 1, 2).astype(np.float32)
        lk = dict(winSize=(15, 15), maxLevel=2, flags=cv2.OPTFLOW_USE_INITIAL_FLOW, minEigThreshold=1e-4)
        q0, s0, _ = cv2.calcOpticalFlowPyrLK(gray, self.prev_gray, q1, g.copy(), **lk)
        qb, s1, _ = cv2.calcOpticalFlowPyrLK(self.prev_gray, gray, q0, q1.copy(), **lk)
        ok = (s0.ravel() == 1) & (s1.ravel() == 1) & (np.linalg.norm((qb - q1).reshape(-1, 2), axis=1) < 0.5)
        n = int(ok.sum())
        if n == 0:
            return None
        r = (q1.reshape(-1, 2) - self._carry(H, q0.reshape(-1, 2)))[ok]
        still = int((np.linalg.norm(r, axis=1) <= STILL_PX).sum())
        withb = int((np.linalg.norm(r - np.asarray(flow), axis=1) <= STILL_PX + 0.4 * np.hypot(*flow)).sum())
        from math import comb
        p0 = 0.01

        def tail(m):  # P(at least m of n by chance p0)
            return sum(comb(n, j) * p0 ** j * (1 - p0) ** (n - j) for j in range(m, n + 1)) if m > 0 else 1.0
        is_still = tail(still) <= ME.ALPHA
        is_with = tail(withb) <= ME.ALPHA
        if os.environ.get("NET_DEBUG") and self.frame_no in {int(x_) for x_ in os.environ["NET_DEBUG"].split(",")}:
            print("SEETHRU f", self.frame_no, "blob", i, "box", (int(x), int(y), int(bw), int(bh)), "pts", len(q1), "measured", n,
                  "still", still, "with", withb, "flow", np.round(flow, 2).tolist(), "->", bool(is_still and not is_with), flush=True)
        return bool(is_still and not is_with)

    @staticmethod
    def _gftt(gray, n, quality, dist, mask):
        """goodFeaturesToTrack on the mask's bounding box (+8 px: the corner measure's window stays whole) - the same
        corners as on the whole picture (its quality level is relative to the best inside the mask), less to scan."""
        bx, by, bw, bh = cv2.boundingRect(mask)
        if bw == 0:
            return None
        h, w = gray.shape
        x0, x1, y0, y1 = max(0, bx - 8), min(w, bx + bw + 8), max(0, by - 8), min(h, by + bh + 8)
        p = cv2.goodFeaturesToTrack(np.ascontiguousarray(gray[y0:y1, x0:x1]), n, quality, dist, mask=np.ascontiguousarray(mask[y0:y1, x0:x1]) * 255)
        if p is not None:
            p = p + np.array([x0, y0], np.float32)
        return p

    def _mid_evidence(self, gray, H):
        """A frame without the net (it runs every 2nd frame): each candidate's corner points from the net frame,
        followed to now (LK started at the camera's step); their median own motion is a sighting, at the camera's rate.
        Fewer than 3 points followed: no sighting (unknown, not counted). All candidates' points and the target's go
        in one LK call (each point is followed on its own: the same result, one pyramid build instead of many)."""
        sets, seeds = [], []
        for c in self.lite_cands:
            c.mid_flow = None
            pts = getattr(c, "lk_pts", None)
            if pts is None or len(pts) < 3:
                continue
            p0 = pts.reshape(-1, 2).astype(np.float32)
            sets.append((c, p0))
            seeds.append(self._carry(H, p0))
        tg = self.tg_pts.reshape(-1, 2).astype(np.float32) if self.tracking and len(self.tg_pts) else np.zeros((0, 2), np.float32)
        allp = np.concatenate([p for _, p in sets] + [tg]) if sets or len(tg) else np.zeros((0, 2), np.float32)
        if len(allp) == 0:
            return
        allg = np.concatenate(seeds + [self._carry(H, tg) + self.vel if len(tg) else np.zeros((0, 2))])
        nxt, ok = self._lk(self.prev_gray, gray, allp.reshape(-1, 1, 2), allg.reshape(-1, 1, 2).astype(np.float32))
        nxt = nxt.reshape(-1, 2)
        nc = sum(len(p) for _, p in sets)
        if nc:
            okc = ok[:nc]
            self._pts_ev.append((nxt[:nc][okc], nxt[:nc][okc] - self._carry(H, allp[:nc][okc])))
        i = 0
        for c, p0 in sets:
            k = slice(i, i + len(p0))
            i += len(p0)
            if ok[k].sum() >= 3:
                c.mid_flow = np.median(nxt[k][ok[k]] - self._carry(H, p0[ok[k]]), axis=0)
        if len(tg):  # the target's own LK, for _follow this frame
            self._tg_lk = (self.frame_no, self.tg_pts, nxt[i:].reshape(-1, 1, 2), ok[i:])

    def _vote(self, net):
        """(user 2026-11-19) The net's pixels snapped to colour edges by majority vote. The net's blobs are placed only
        to its cell (s px, its output upsampled); colour edges to the blur's radius. Window: the target's box padded by
        2 cells (the net's fringe is within one, so the outside part of a region reaching past the target is at least
        twice as wide as the fringe in it). Per colour region, the share of its pixels the target holds:
        - above 1/2 and closed in the window: the whole region is the target's;
        - below 1/2: the target's pixels in it within one cell of the target's edge are dropped (a region reaching the window's edge is larger than seen,
          its true share lower still);
        - unknown, kept as the net has it: a region reaching the window's edge with share above 1/2 (its true share
          not seen), and a region holding half or more of the target's pixels here while below 1/2 (its colour edge
          to the target has a gap: ball and floor one region).
        Colour-edge pixels follow the regions beside them."""
        import boundary as BD

        m = self.object_mask
        if m is None or not m.any() or "q_lo" not in net:
            return
        h, w = m.shape
        s = max(1, w // net["q_lo"].shape[1])
        bx, by, bw, bh = cv2.boundingRect(m)
        pad = 2 * s
        x0, y0, x1, y1 = max(0, bx - pad), max(0, by - pad), min(w, bx + bw + pad), min(h, by + bh + pad)
        mw = m[y0:y1, x0:x1]
        edge = BD.colour_edges(np.ascontiguousarray(self._rgb[y0:y1, x0:x1]))
        n, reg = cv2.connectedComponents((~edge).astype(np.uint8), connectivity=4)
        size = np.bincount(reg.ravel(), minlength=n).astype(float)
        held = np.bincount(reg.ravel(), mw.ravel().astype(float), n)
        share = held / np.maximum(size, 1)
        part = held / max(float(mw[reg > 0].sum()), 1.0)
        touch = np.zeros(n, bool)
        for e_ in (reg[0, :], reg[-1, :], reg[:, 0], reg[:, -1]):
            touch[np.unique(e_)] = True
        join = (share > 0.5) & ~touch
        out = (share < 0.5) & ~(part >= 0.5)
        join[0] = out[0] = False
        k3 = np.ones((3, 3), np.uint8)
        J = join[reg]
        # the net is off only within one cell of its blob's edge: deeper pixels are its detection, never dropped
        depth = cv2.distanceTransform(np.pad(mw, 1).astype(np.uint8), cv2.DIST_L2, 3)[1:-1, 1:-1]
        O = out[reg] & (mw > 0) & (depth <= s)
        new = mw.copy()
        new[J] = 1
        new[O] = 0
        # edge pixels: the target's when beside a joined region, not when only beside dropped ones
        nearJ = cv2.dilate(J.astype(np.uint8), k3) > 0
        nearO = cv2.dilate(out[reg].astype(np.uint8), k3) > 0
        keepreg = ~(join | out)
        keepreg[0] = False
        nearK = cv2.dilate(keepreg[reg].astype(np.uint8), k3) > 0
        new[edge & nearJ] = 1
        new[edge & nearO & ~nearJ & ~nearK] = 0
        if new.any():
            mw[:] = new
            if getattr(self, "_E", None) is not None:
                Ew = self._E[y0:y1, x0:x1]
                Ew[J] = np.maximum(Ew[J], 0)
        if os.environ.get("NET_DEBUG") and self.frame_no in {int(x_) for x_ in os.environ["NET_DEBUG"].split(",")}:
            for i_ in np.nonzero(held > 0)[0]:
                print("  VREG id", int(i_), "size", int(size[i_]), "held", int(held[i_]), "share", round(float(share[i_]), 2),
                      "part", round(float(part[i_]), 2), "touch", bool(touch[i_]), "join", bool(join[i_]), "out", bool(out[i_]), flush=True)
            print("VOTE f", self.frame_no, "s", s, "regions", n - 1, "join", int(join.sum()), "out", int(out.sum()),
                  "unknown", int(((held > 0) & ~join & ~out).sum() - (held[0] > 0)), "mask", int(m.sum()), flush=True)

    def _grow(self, net, own):
        """Design 047 (user 2026-11-19): the target completed and trimmed region by region over the frames. Each frame
        Q of S sectors around the target's centre (in rotation) are cut into colour regions (design 044's thin colour
        edges) on a window holding the target and a band around it (its own motion this frame + 2 px, the blur's
        radius). Evidence per region, as log-likelihood ratio 'moves with the target' against 'still', added to the
        evidence map E (carried with the target): its LK points followed this frame (no extra LK), each
        (|r|^2 - |r - own|^2) / (2 s2), s2 the larger of the background's and the target's own point scatter -
        only while the target moves beyond STILL_PX (else the two coincide); a region without points, on net frames,
        its border's mean equal-prior log-odds of 'moving' (design 044's measure), not when light. E held within
        +-log((1-ALPHA)/ALPHA): a region at +level touching the target and closed in the window joins it; at -level
        it leaves it. Unknown adds nothing."""
        import boundary as BD

        m = self.object_mask
        if m is None or not m.any() or getattr(self, "_E", None) is None:
            return
        E = self._E
        m[E < 0] = 0  # the net's pixels where the evidence is against (design 044's sign rule), and joined regions turned
        if not m.any():
            return
        h, w = m.shape
        sp = 0.0 if own is None else float(np.hypot(*own))
        r = int(np.ceil(sp)) + 2
        bx, by, bw, bh = cv2.boundingRect(m)
        X0, Y0, X1, Y1 = max(0, bx - r - 1), max(0, by - r - 1), min(w, bx + bw + r + 1), min(h, by + bh + r + 1)
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        D = cv2.dilate(m[Y0:Y1, X0:X1], ker) > 0
        ys, xs = np.nonzero(D)
        if len(xs) == 0:
            return
        mys, mxs = np.nonzero(m[Y0:Y1, X0:X1])
        cy, cx = mys.mean(), mxs.mean()
        S, Q = int(os.environ.get("NET_GROW_S", "8")), int(os.environ.get("NET_GROW_Q", "2"))
        sec = (((np.arctan2(ys - cy, xs - cx) + np.pi) / (2 * np.pi)) * S).astype(int) % S
        pts = np.concatenate([p for p, _ in self._pts_ev]) if self._pts_ev else np.zeros((0, 2))
        res = np.concatenate([q for _, q in self._pts_ev]) if self._pts_ev else np.zeros((0, 2))
        s2 = max(v for v in (self._bg_s2, getattr(self, "_own_s2", None), 0.0) if v is not None)
        use_pts = len(pts) > 0 and s2 > 0 and sp > STILL_PX
        k3 = np.ones((3, 3), np.uint8)
        joined = dropped = 0
        # (user 2026-11-19) design 047 (b), for joining only: a plain region's border, the net's mean equal-prior
        # log-odds of 'moving' (design 044's measure), accumulated in G (carried as E); dropping stays with the points
        # (E) and the vote. The window grows: a sector holding a region for the target that reaches its edge is cut on
        # a window twice as large next time, until the region closes or its evidence turns against
        qf = lf = None
        if net is not None and "q_lo" in net:
            qf = cv2.resize(net["q_lo"], (w, h), interpolation=cv2.INTER_LINEAR)
            lf = cv2.resize(net["light_lo"], (w, h), interpolation=cv2.INTER_LINEAR)
        G = self._G
        pads = self._grow_pad
        # sectors whose window is growing first (a region on its way to closing), then the rotation
        order = [k for k in range(S) if pads[k] > 0][:Q] if os.environ.get("NET_GROW_PRIO") == "1" else []
        rot = [(self._grow_k + j) % S for j in range(S) if (self._grow_k + j) % S not in order]
        order += rot[:Q - len(order)]
        for k_ in order:
            sel = sec == k_
            if not sel.any():
                continue
            pd = int(pads[k_])
            x0, x1 = max(0, X0 + int(xs[sel].min()) - 2 - pd), min(w, X0 + int(xs[sel].max()) + 3 + pd)
            y0, y1 = max(0, Y0 + int(ys[sel].min()) - 2 - pd), min(h, Y0 + int(ys[sel].max()) + 3 + pd)
            if x1 - x0 < 3 or y1 - y0 < 3:
                continue
            edge = BD.colour_edges(np.ascontiguousarray(self._rgb[y0:y1, x0:x1]))
            n, reg = cv2.connectedComponents((~edge).astype(np.uint8), connectivity=4)
            ev, has = np.zeros(n), np.zeros(n, bool)
            if use_pts:
                inw = (pts[:, 0] >= x0) & (pts[:, 0] < x1) & (pts[:, 1] >= y0) & (pts[:, 1] < y1)
                if inw.any() and os.environ.get("NET_GROW_EDGE") == "1":
                    # a point whose LK window crosses the target's edge measures the target's motion wherever it sits
                    # (the occluding edge is the target's): only points one half window (7 px) or more from that edge
                    mw_ = m[y0:y1, x0:x1]
                    din = cv2.distanceTransform(np.pad(mw_, 1).astype(np.uint8), cv2.DIST_L2, 3)[1:-1, 1:-1]
                    dout = cv2.distanceTransform(np.pad(1 - mw_, 1, constant_values=1).astype(np.uint8), cv2.DIST_L2, 3)[1:-1, 1:-1]
                    pi_ = np.nonzero(inw)[0]
                    yy_, xx_ = pts[pi_, 1].astype(int) - y0, pts[pi_, 0].astype(int) - x0
                    inw[pi_[np.maximum(din[yy_, xx_], dout[yy_, xx_]) < 7]] = False
                if inw.any():
                    lab = reg[pts[inw, 1].astype(int) - y0, pts[inw, 0].astype(int) - x0]
                    rr = res[inw]
                    llr = ((rr ** 2).sum(1) - ((rr - own) ** 2).sum(1)) / (2 * s2)
                    np.add.at(ev, lab, llr)
                    has[lab] = True
            evb, hasb = np.zeros(n), np.zeros(n, bool)
            if qf is not None:
                pr = np.pad(reg, 1, mode="edge")
                border = (reg > 0) & ((pr[:-2, 1:-1] != reg) | (pr[2:, 1:-1] != reg) | (pr[1:-1, :-2] != reg) | (pr[1:-1, 2:] != reg))
                # the edge a region shares with the target is the target's outline, its motion the target's own: only
                # the region's other edges tell whether it moves (border pixels beyond the blur's radius, 2 px, of it)
                if os.environ.get("NET_GROW_EDGE") == "1":
                    border &= ~(cv2.dilate(m[y0:y1, x0:x1], np.ones((5, 5), np.uint8)) > 0)
                qq = np.clip(qf[y0:y1, x0:x1], 1e-4, 1 - 1e-4)
                lo = np.log(qq / (1 - qq))
                cnt = np.bincount(reg[border], minlength=n).astype(float)
                mean_lo = np.bincount(reg[border], lo[border], n) / np.maximum(cnt, 1)
                size_ = np.bincount(reg.ravel(), minlength=n)
                lt = np.bincount(reg.ravel(), lf[y0:y1, x0:x1].ravel(), n) / np.maximum(size_, 1)
                hasb = ~has & (cnt > 0) & (lt <= 0.5)
                evb[hasb] = mean_lo[hasb]
            mw = m[y0:y1, x0:x1]
            # a region holding half or more of the target's pixels here: its colour edge to the target has a gap
            # (design 044's mixed case) - unknown
            share = np.bincount(reg.ravel(), mw.ravel().astype(float), n) / max(float(mw.sum()), 1.0)
            has &= share < 0.5
            hasb &= share < 0.5
            has[0] = hasb[0] = False
            if not (has.any() or hasb.any()):
                pads[k_] = 0
                continue
            Ew, Gw = E[y0:y1, x0:x1], G[y0:y1, x0:x1]
            size = np.bincount(reg.ravel(), minlength=n)
            meanE = np.bincount(reg.ravel(), Ew.ravel().astype(np.float64), n) / np.maximum(size, 1)
            meanG = np.bincount(reg.ravel(), Gw.ravel().astype(np.float64), n) / np.maximum(size, 1)
            newE = np.clip(meanE + ev, -GROW_LEVEL, GROW_LEVEL)
            newG = np.clip(meanG + evb, -GROW_LEVEL, GROW_LEVEL)
            hp, hb = has[reg], hasb[reg]
            Ew[hp] = newE[reg][hp]
            Gw[hb] = newG[reg][hb]
            tot = np.where(has, newE, meanE) + np.where(hasb, newG, meanG)
            touch = np.zeros(n, bool)
            for e_ in (reg[0, :], reg[-1, :], reg[:, 0], reg[:, -1]):
                touch[np.unique(e_)] = True
            meet = np.bincount(reg.ravel(), (cv2.dilate(mw, k3) > 0).ravel().astype(float), n) > 0
            inside = np.bincount(reg.ravel(), mw.ravel().astype(float), n) > 0
            full = np.bincount(reg.ravel(), mw.ravel().astype(float), n) >= size
            cand = (has | hasb) & meet & ~full
            join = cand & (tot >= GROW_LEVEL) & ~touch
            drop = has & (newE < 0) & inside
            join[0] = drop[0] = False
            want = cand & (tot > 0) & touch
            want[0] = False
            pads[k_] = pd + max(x1 - x0, y1 - y0) // 2 if want.any() else 0
            if join.any() and os.environ.get("NET_DEBUG") and self.frame_no in {int(x_) for x_ in os.environ["NET_DEBUG"].split(",")}:
                for i_ in np.nonzero(join)[0]:
                    print("  JOIN f", self.frame_no, "sec", k_, "pad", pd, "size", int(size[i_]), "evpts", round(float(ev[i_]), 2), "pts", bool(has[i_]),
                          "evb", round(float(evb[i_]), 2), "meanE", round(float(meanE[i_]), 2), "meanG", round(float(meanG[i_]), 2),
                          "nborder", int(cnt[i_]) if qf is not None else None, flush=True)
            if join.any():
                J = np.isin(reg, np.nonzero(join)[0])
                J = (cv2.dilate(J.astype(np.uint8), k3) > 0) & (J | edge)
                mw[J] = 1
                Ew[J] = np.maximum(Ew[J], GROW_LEVEL)
                joined += int(join.sum())
            if drop.any():
                mw[np.isin(reg, np.nonzero(drop)[0])] = 0
                dropped += int(drop.sum())
        self._grow_k = (self._grow_k + len([k for k in order if k in rot])) % S
        if os.environ.get("NET_DEBUG") and self.frame_no in {int(x_) for x_ in os.environ["NET_DEBUG"].split(",")}:
            print("GROW f", self.frame_no, "own", None if own is None else np.round(own, 2).tolist(), "s2", round(s2, 3),
                  "pts", len(pts), "joined", joined, "dropped", dropped, "mask", int(m.sum()), "pads", pads.tolist(), flush=True)

    def _refine_target(self, net, gray=None, H=None, own=None, carried=None):
        """(user 2026-11-17/18) The target's plain faces: the net marks a plain-coloured mover where it changes - its
        edges - and its inside looks still. Around the target's blobs, colour-uniform regions whose own border the
        net's equal-prior evidence calls moving (motion_net.refine: mean log-odds > 0, not light, not reaching the
        window's edge) are taken as the target's; only those meeting its blobs. The window: the target's box padded by
        twice its size (refine's own windows, padded by the size once, then stay inside it)."""
        import motion_net as MN

        m = self.object_mask > 0
        bx, by, bw, bh = cv2.boundingRect(m.astype(np.uint8))
        if bw == 0:
            return
        H_, W_ = m.shape
        pad = 2 * max(bw, bh) + 2
        x0, y0, x1, y1 = max(0, bx - pad), max(0, by - pad), min(W_, bx + bw + pad), min(H_, by + bh + pad)
        s = W_ // net["q_lo"].shape[1]
        q = cv2.resize(net["q_lo"], (W_, H_), interpolation=cv2.INTER_LINEAR)[y0:y1, x0:x1]
        lt = cv2.resize(net["light_lo"], (W_, H_), interpolation=cv2.INTER_LINEAR)[y0:y1, x0:x1]
        rgb = np.ascontiguousarray(self._rgb[y0:y1, x0:x1])
        dec = m[y0:y1, x0:x1]
        if os.environ.get("NET_REFINE") == "2":
            # design 044: colour regions added AND the net's fringe in still regions dropped (boundary.target_outline)
            import boundary as BD

            veto = None
            if os.environ.get("NET_VETO") == "1" and gray is not None and H is not None:
                tgt = np.asarray(own if own is not None else self.vel, float)
                g = gray[y0:y1, x0:x1]

                def veto(region):
                    # the region's own motion from its corner points (this frame back to the one before, started at
                    # the camera's step): fewer than 3 points - unknown, not vetoed; else vetoed when it differs from
                    # the target's own motion beyond the tolerance the tracker uses for "moving with" (3 + 0.4 x speed)
                    p = cv2.goodFeaturesToTrack(np.ascontiguousarray(g), 12, 0.01, 3, mask=region.astype(np.uint8) * 255)
                    if p is None or len(p) < 3:
                        return False
                    p = (p.reshape(-1, 2) + np.array([x0, y0], np.float32)).astype(np.float32)
                    guess = self._carry(np.linalg.inv(H), p).reshape(-1, 1, 2).astype(np.float32)
                    back, ok = self._lk(gray, self.prev_gray, p.reshape(-1, 1, 2), guess)
                    if ok.sum() < 3:
                        return False
                    res = np.median(p[ok] - self._carry(H, back.reshape(-1, 2)[ok]), axis=0)
                    return bool(np.hypot(*(res - tgt)) > 3 + 0.4 * max(np.hypot(*res), np.hypot(*tgt)))

            span = None
            if os.environ.get("NET_SPAN") == "1":
                span = np.zeros_like(dec)
                ys_, xs_ = np.nonzero(dec)
                if len(xs_):
                    span[ys_.min():ys_.max() + 1, xs_.min():xs_.max() + 1] = True
                if carried is not None:
                    span |= carried[y0:y1, x0:x1] > 0
            out = BD.target_outline(rgb, q, lt, dec, veto, span)
            if out.any():
                self.object_mask[y0:y1, x0:x1] = out.astype(np.uint8)
            return
        ref = MN.refine(rgb, q, lt, dec)
        n, lab = cv2.connectedComponents(ref.astype(np.uint8), connectivity=8)
        keep = np.unique(lab[dec & (lab > 0)])
        add = np.isin(lab, keep) & (lab > 0)
        self.object_mask[y0:y1, x0:x1] |= add.astype(np.uint8)

    def _blob_mask(self, c):
        return (self.blob_lab == c.label).astype(np.uint8)

    # ------------------------------------------------------------------ lock / switch
    def _lock_net(self, gray, c, path):
        self.template = np.zeros(1)
        self.object_mask = self._blob_mask(c)
        self.u, self.v = c.u, c.v
        self.vel = c.flow.copy()
        self.lock_vel, self.lock_loom = c.flow.copy(), 0.0
        self.motion = [tuple(c.flow)]
        self.still_frames = 0
        self.misses = 0
        self.lock_path = path
        self.target_labels = {c.label}
        if os.environ.get("NET_APPEAR") == "1":
            # design 051 (user 2026-11-20): what the target looks like, from the blob it was locked on
            self.appear = AP.Appearance(self._rgb, self.object_mask > 0)
        self._E = np.zeros(gray.shape, np.float32)  # design 047: evidence per pixel, log-odds 'the target's'
        self._G = np.zeros(gray.shape, np.float32)  # design 047 (b): the net's border evidence, for joining only
        self._grow_pad = np.zeros(int(os.environ.get("NET_GROW_S", "8")), int)
        self._grow_k = 0
        self._half_from_mask()
        self.tg_pts = np.zeros((0, 1, 2), np.float32)
        self.tg_cand, self.tg_cand_n = np.zeros((0, 2), np.float32), np.zeros(0, int)
        self._refill_in_mask(gray)
        return Observation("track", self.u, self.v, 1.0, self.half)

    def _acquire_net(self, gray):
        if os.environ.get("NET_DEBUG") and self.frame_no in {int(x) for x in os.environ["NET_DEBUG"].split(",")}:
            print("ACQ f", self.frame_no, [(round(c.u), round(c.v), np.round(c.flow, 2).tolist(), "mid", None if getattr(c, "mid_flow", None) is None else np.round(c.mid_flow, 2).tolist(),
                                           c.hits, round(c.travel, 1), round(c.light, 2), c.area, getattr(c, "measured", None)) for c in self.lite_cands], flush=True)
        cs = [c for c in self.lite_cands if c.light <= 0.5 and not getattr(c, "small", False)]  # the net's light (shadow, reflection) is never taken
        if os.environ.get("NET_ACQMOV") == "1":
            # (user 2026-11-19) only moving objects are locked: a blob measured still now is not taken, whatever it
            # travelled before (capsule_carpet_s303 f109: a still box, 18 px of travel from a head turn beyond LK's
            # reach, taken at 0.01 px a frame); unmeasured stays unknown, not excluded
            cs = [c for c in cs if not (getattr(c, "measured", False) and np.hypot(*c.flow) <= STILL_PX)]
        if not cs:
            return Observation("acquire")
        fast = max(cs, key=lambda c: c.speed)
        alike = [c for c in cs if np.hypot(*(c.flow - fast.flow)) <= 3 + 0.4 * fast.speed]
        if os.environ.get("NET_ALIKE") == "1":
            # (user 2026-11-18) moving with the fastest needs moving at all: a still box measured ~0 next to a ball at
            # 4.3 px a frame fell within the tolerance (3 + 0.4 x 4.3), was higher in the picture, was taken as the one
            # to lock and, never moving, never proven - the ball waited 28 frames (hall_wood_window_s310)
            alike = [c for c in alike if c is fast or np.hypot(*c.flow) > STILL_PX]
        best = max(alike, key=lambda c: c.u * self.up[0] + c.v * self.up[1]) if self.up is not None else fast
        if not (best.hits >= self.steady_frames and best.travel >= self.steady_travel):
            return Observation("acquire")  # waitbest: the one to take is not proven yet
        return self._lock_net(gray, best, f"net@{best.u:.0f},{best.v:.0f}")

    def _maybe_switch_net(self, gray, obs):
        mine = float(np.hypot(*self.vel))
        import os
        if os.environ.get("NET_DEBUG") and self.frame_no in {int(x) for x in os.environ["NET_DEBUG"].split(",")}:
            print("DBG f", self.frame_no, "me", (round(self.u), round(self.v)), "vel", np.round(self.vel, 2), "half", self.half,
                  [(round(c.u), round(c.v), np.round(c.flow, 2).tolist(), c.hits, round(c.travel, 1), round(c.light, 2), c.area) for c in self.lite_cands], flush=True)
        if os.environ.get("NET_COAST") == "1" and getattr(self, "_no_measure", False):
            # (user 2026-11-19) the lock has neither its points nor its blob: it is not shown on a moving object; the
            # fastest steady mover measured on its own points takes it (no "twice as fast": the lock's speed is unknown)
            go = [c for c in self.lite_cands if c.hits >= self.steady_frames and c.travel >= self.steady_travel and c.light <= 0.5
                  and getattr(c, "measured", False) and c.speed > STILL_PX and c.label not in getattr(self, "target_labels", set())
                  and not getattr(c, "small", False)]
            if go:
                c = max(go, key=lambda c: c.speed)
                self.drops["switched"] = self.drops.get("switched", 0) + 1
                if os.environ.get("NET_DEBUG"):
                    print("SWITCH(coast) f", self.frame_no, "to", (round(c.u), round(c.v)), "flow", np.round(c.flow, 2).tolist(), flush=True)
                return self._lock_net(gray, c, f"coast@{c.u:.0f},{c.v:.0f}")
        for c in self.lite_cands:
            if not (c.hits >= self.steady_frames and c.travel >= self.steady_travel) or c.light > 0.5 or getattr(c, "small", False):
                continue
            if not getattr(c, "measured", True):
                continue  # its speed is unknown (a plain blob, no points): it cannot be shown faster
            if np.hypot(*(c.flow - self.vel)) <= 3 + 0.4 * max(c.speed, mine) and not (
                    # NET_SWMOV (user 2026-11-19): moving with needs moving at all (as NET_ALIKE): the lock measured
                    # still, a blob measured moving is not moving with it (wood_circle f129: the lock on a still thing
                    # at 0.5 px a frame, the ball at 3.9 px a frame within 3 + 0.4 x 3.9 of it, never switched to)
                    os.environ.get("NET_SWMOV") == "1" and mine <= STILL_PX and c.speed > STILL_PX):
                continue  # moving with the target
            if c.label in getattr(self, "target_labels", set()):
                continue  # a piece of the target
            if np.hypot(c.u - self.u, c.v - self.v) > self.half + self.reach_px and c.speed > 2.0 * max(mine, STILL_PX):
                self.drops["switched"] = self.drops.get("switched", 0) + 1
                if os.environ.get("NET_DEBUG"):
                    print("SWITCH f", self.frame_no, "from", (round(self.u), round(self.v)), "vel", np.round(self.vel, 2).tolist(),
                          "to", (round(c.u), round(c.v)), "flow", np.round(c.flow, 2).tolist(), "measured", getattr(c, "measured", None), flush=True)
                return self._lock_net(gray, c, f"switch@{c.u:.0f},{c.v:.0f}")
        return obs

    # ------------------------------------------------------------------ follow
    def _half_from_mask(self):
        ys, xs = np.nonzero(self.object_mask)
        if len(xs):
            self.half = int(max(np.ptp(xs), np.ptp(ys)) / 2) + 1

    def _refill_in_mask(self, gray):
        need = N_TARGET - len(self.tg_pts)
        if need <= 0 or self.object_mask is None or not self.object_mask.any():
            return
        p = self._gftt(gray, need, 0.01, 4, (self.object_mask > 0).astype(np.uint8))
        if p is not None and os.environ.get("NET_HOLD") == "1" and len(self.tg_pts):
            # design 053 (user 2026-11-20): corner points only (Shi-Tomasi: plain faces give their outline's corners);
            # a new point joins the target's group only after moving with it for 2 frames (a point seeded on the
            # floor, a shadow or a still thing inside the outline is still: it never joins)
            q = p.reshape(-1, 2).astype(np.float32)
            have = np.concatenate([self.tg_pts.reshape(-1, 2), getattr(self, "tg_cand", np.zeros((0, 2), np.float32)).reshape(-1, 2)])
            if len(have):
                q = q[(((q[:, None] - have[None]) ** 2).sum(-1) >= 16).all(1)]
            self.tg_cand = np.concatenate([getattr(self, "tg_cand", np.zeros((0, 2), np.float32)).reshape(-1, 2), q])
            self.tg_cand_n = np.concatenate([getattr(self, "tg_cand_n", np.zeros(0, int)), np.zeros(len(q), int)])
        elif p is not None:
            self.tg_pts = np.concatenate([self.tg_pts.reshape(-1, 1, 2), p.astype(np.float32)])

    def _follow(self, gray, H, net):
        h, w = gray.shape
        # its motion from its own points (beyond the camera's), when it has some
        own = None
        if len(self.tg_pts):
            # started where the camera's step and its own last motion put each point (from scratch, a fast head
            # turn left the target's points behind: plain_crossing f31, the mask 80 px off the ball)
            done = getattr(self, "_tg_lk", None)
            if done is not None and done[0] == self.frame_no and done[1] is self.tg_pts:
                new, ok = done[2], done[3]  # followed already with the candidates' points (_mid_evidence)
            else:
                guess = (self._carry(H, self.tg_pts) + self.vel).reshape(-1, 1, 2).astype(np.float32)
                new, ok = self._lk(self.prev_gray, gray, self.tg_pts, guess)
            if ok.sum() >= 3:
                p0, p1 = self.tg_pts[ok].reshape(-1, 2), new[ok].reshape(-1, 2)
                res = p1 - self._carry(H, p0)
                med = np.median(res, axis=0)
                keep = np.linalg.norm(res - med, axis=1) <= 3 + 0.4 * float(np.hypot(*med))
                self.tg_pts = p1[keep].reshape(-1, 1, 2).astype(np.float32)
                if keep.sum() >= 3:
                    own = np.median(res[keep], axis=0)
                    if os.environ.get("NET_HOLD") == "1" and keep.sum() < 0.5 * len(keep) and np.hypot(*(own - self.vel)) > 3 + 0.4 * np.hypot(*self.vel):
                        # design 053: most of the group lost and the rest moving unlike its prediction: not trusted
                        # this frame (unknown) - the group may have slid onto something else
                        own = None
                    self._pts_ev.append((p1[keep], res[keep]))
                    # the target's own points scatter about its motion by this (per component)
                    self._own_s2 = float(np.median(((res[keep] - own) ** 2).sum(1))) / ME.chi2_level(0.5, 2)
            else:
                self.tg_pts = np.zeros((0, 1, 2), np.float32)
        if os.environ.get("NET_HOLD") == "1" and len(getattr(self, "tg_cand", ())):
            # design 053: the probation points, followed as the group; those moving with it count up, the others go;
            # 2 frames moving with it: they join. The group not measured moving: no test (kept as they are)
            c0 = self.tg_cand.reshape(-1, 1, 2).astype(np.float32)
            g_ = (self._carry(H, c0.reshape(-1, 2)) + self.vel).reshape(-1, 1, 2).astype(np.float32)
            c1, okc = self._lk(self.prev_gray, gray, c0, g_)
            r_ = c1.reshape(-1, 2) - self._carry(H, c0.reshape(-1, 2))
            n_ = self.tg_cand_n.copy()
            if own is not None and np.hypot(*own) > STILL_PX:
                tol_ = 3 + 0.4 * np.hypot(*own)
                # with the group, and told apart from still (a slow group's tolerance holds still points too)
                withg = (np.linalg.norm(r_ - own, axis=1) <= tol_) & (np.linalg.norm(r_, axis=1) > tol_)
                okc &= withg
                n_ = n_ + 1
            c1, n_ = c1.reshape(-1, 2)[okc], n_[okc]
            join = n_ >= 2
            if join.any():
                self.tg_pts = np.concatenate([self.tg_pts.reshape(-1, 1, 2), c1[join].reshape(-1, 1, 2)]).astype(np.float32)
            self.tg_cand, self.tg_cand_n = c1[~join].astype(np.float32), n_[~join]
        if os.environ.get("NET_DEBUG") and self.frame_no in {int(x) for x in os.environ["NET_DEBUG"].split(",")}:
            print("OWN f", self.frame_no, "cand", len(getattr(self, "tg_cand", ())), "own", None if own is None else np.round(own, 2).tolist(), "npts", len(self.tg_pts), "vel", np.round(self.vel, 2).tolist(), flush=True)
        step = own if own is not None else self.vel
        # the outline carried: the camera's step, then its own motion
        M = np.array([[1, 0, step[0]], [0, 1, step[1]], [0, 0, 1]]) @ H
        carried = cv2.warpPerspective(self.object_mask, M, (w, h), flags=cv2.INTER_NEAREST) if self.object_mask is not None else None
        grow = os.environ.get("NET_GROW") == "1"
        if grow and getattr(self, "_E", None) is not None:
            self._E = cv2.warpPerspective(self._E, M, (w, h), flags=cv2.INTER_NEAREST)  # evidence moves with the target
            self._G = cv2.warpPerspective(self._G, M, (w, h), flags=cv2.INTER_NEAREST)
        cu, cv_ = self._carry(M, np.array([[self.u, self.v]]))[0]
        measured = None
        if net is not None:
            best = None
            self.target_labels = set()
            if os.environ.get("NET_HOLD") == "1" and "light" in net:
                # design 053: a shadow's corner moves with the target (common motion cannot tell it): the net's light
                # (strongest on a shadow's rim) at a point puts it out of the group (walker_on_wood f105: 5 of the
                # group's 8 points on its shadow's corner)
                def _lit(q):
                    q = q.reshape(-1, 2)
                    if not len(q):
                        return np.zeros(0, bool)
                    return net["light"][np.clip(q[:, 1].astype(int), 0, h - 1), np.clip(q[:, 0].astype(int), 0, w - 1)] > 0.5
                lit = _lit(self.tg_pts)
                if lit.any():
                    self.tg_pts = self.tg_pts.reshape(-1, 2)[~lit].reshape(-1, 1, 2).astype(np.float32)
                if len(getattr(self, "tg_cand", ())):
                    litc = _lit(self.tg_cand)
                    self.tg_cand, self.tg_cand_n = self.tg_cand.reshape(-1, 2)[~litc], self.tg_cand_n[~litc]
            if os.environ.get("NET_HOLD") == "1":
                # design 053: the net's blob never replaces the lock: it joins the outline only when it holds the
                # group's own points, or its own points (>= 3) move with the group for the most part
                gp = self.tg_pts.reshape(-1, 2)
                held = set()
                if len(gp):
                    xs_g = np.clip(gp[:, 0].astype(int), 0, w - 1)
                    ys_g = np.clip(gp[:, 1].astype(int), 0, h - 1)
                    held = {int(i) for i in np.unique(self.blob_lab[ys_g, xs_g]) if i > 0}
                near_ = set()
                if carried is not None and carried.any():
                    near_ = {int(i) for i in np.unique(self.blob_lab[cv2.dilate(carried, np.ones((9, 9), np.uint8)) > 0]) if i > 0}
                held &= near_ if near_ else held
                for c in self.lite_cands:
                    rs = getattr(c, "pts_res", None)
                    if c.label in held or c.label not in near_ or rs is None or len(rs) < 3 or own is None or np.hypot(*own) <= STILL_PX:
                        continue
                    tol_ = 3 + 0.4 * np.hypot(*own)
                    if ((np.linalg.norm(rs - own, axis=1) <= tol_) & (np.linalg.norm(rs, axis=1) > tol_)).sum() > len(rs) / 2:
                        held.add(c.label)
                held = {i for i in held if not any(c.label == i and (c.light > 0.5 or getattr(c, "seethru", None)) for c in self.lite_cands)}
                if os.environ.get("NET_DEBUG") and self.frame_no in {int(x_) for x_ in os.environ["NET_DEBUG"].split(",")}:
                    print("HOLD f", self.frame_no, "group", np.round(gp).astype(int).tolist(), "held", sorted(held),
                          [(c.label, round(c.u), round(c.v), c.area) for c in self.lite_cands if c.label in held], flush=True)
                if held:
                    self.target_labels = set(held)
                    parts = [c for c in self.lite_cands if c.label in held]
                    best = max(parts, key=lambda c: c.area) if parts else None
            elif carried is not None and carried.any():
                ids = np.unique(self.blob_lab[carried > 0])
                ids = [int(i) for i in ids if i > 0]
                if os.environ.get("NET_SPLIT") in ("1", "2", "3"):
                    split_ = {c.label for c in self.lite_cands if getattr(c, "still_split", False)}
                    ids = [i for i in ids if i not in split_]
                if os.environ.get("NET_FOLLOWMOV") in ("1", "2") and own is not None and np.hypot(*own) > STILL_PX:
                    # (user 2026-11-19) moving with the target needs moving: its own points measure it moving, so a
                    # blob measured still is not its (a ball passing a still box made one blob with it, measured
                    # 0.06 px a frame against the ball's 5: hall_wood_window_s310 f115, the lock slid onto the box);
                    # none left: its outline is carried by its own motion until it shows as a blob of its own
                    still_ = {c.label for c in self.lite_cands if getattr(c, "measured", False) and np.hypot(*c.flow) <= STILL_PX}
                    ids = [i for i in ids if i not in still_]
                if os.environ.get("NET_SEETHRU") in ("1", "2"):
                    sth = {c.label for c in self.lite_cands if getattr(c, "seethru", None)}
                    ids = [i for i in ids if i not in sth]
                if os.environ.get("NET_APPEAR") == "1" and ids:
                    ids = [i for i in ids if not any(c.label == i and self._unlike(c, carried) for c in self.lite_cands)]
                if os.environ.get("NET_PTSWITH") == "1" and ids:
                    nw = {c.label for c in self.lite_cands if self._not_with(c, own)}
                    ids = [i for i in ids if i not in nw]
                if os.environ.get("NET_MINAREA") and ids:
                    # its pieces together under the least lock: no outline from the net this frame (it follows on its
                    # own points, its outline carried)
                    tot = sum(c.area for c in self.lite_cands if c.label in set(ids))
                    if tot < int(os.environ["NET_MINAREA"]):
                        ids = []
                if os.environ.get("NET_SHRINK") == "1" and ids:
                    # (user 2026-11-20) an object does not shrink to a quarter between two net frames: pieces that small
                    # against its carried outline are no outline of it this frame (walker_on_wood f96: a full-box lock of
                    # 14933 px replaced by a 59 px blob on its shadow's corner, the box's own blob missing)
                    tot = sum(c.area for c in self.lite_cands if c.label in set(ids))
                    if tot < 0.25 * float(carried.sum()):
                        ids = []
                if ids:
                    # the net may cut it in pieces: every blob on its carried outline is its own
                    self.target_labels = set(ids)
                    parts = [c for c in self.lite_cands if c.label in self.target_labels]
                    best = max(parts, key=lambda c: c.area) if parts else None
            if best is None and not os.environ.get("NET_HOLD") == "1":
                reach = self.half * self.reach_sizes + self.reach_px + 2 * np.hypot(*self.vel)
                near = [c for c in self.lite_cands if np.hypot(c.u - cu, c.v - cv_) <= reach
                        and not (os.environ.get("NET_SPLIT") in ("1", "2", "3") and getattr(c, "still_split", False))
                        and not (os.environ.get("NET_FOLLOWMOV") in ("1", "2") and own is not None and np.hypot(*own) > STILL_PX
                                 and getattr(c, "measured", False) and np.hypot(*c.flow) <= STILL_PX)
                        # (user 2026-11-19) NET_FOLLOWMOV=2: the target measured moving takes a blob near it only when that
                        # blob is measured moving too - one of unknown speed is no evidence (pulsing_light_wood f117: its
                        # merged blob rightly left out, a 37 px blob without points beside it took the lock)
                        and not (os.environ.get("NET_FOLLOWMOV") == "2" and own is not None and np.hypot(*own) > STILL_PX
                                 and not (getattr(c, "measured", False) and np.hypot(*c.flow) > STILL_PX))
                        and not (os.environ.get("NET_SEETHRU") in ("1", "2") and getattr(c, "seethru", None))
                        and not getattr(c, "small", False)
                        and not (os.environ.get("NET_PTSWITH") == "1" and self._not_with(c, own))
                        and not (os.environ.get("NET_APPEAR") == "1" and self._unlike(c, carried))
                        and not (os.environ.get("NET_SHRINK") == "1" and carried is not None and c.area < 0.25 * float(carried.sum()))
                        and (np.hypot(*self.vel) <= STILL_PX or float(np.dot(c.flow, self.vel)) >= 0)]
                if near:
                    best = min(near, key=lambda c: np.hypot(c.u - cu, c.v - cv_))
            if best is not None:
                self.target_labels.add(best.label)
                self.object_mask = np.isin(self.blob_lab, list(self.target_labels)).astype(np.uint8)
                if grow:
                    # design 047: the net's pixels now, and what the evidence has joined (carried with the target)
                    if carried is not None and getattr(self, "_E", None) is not None:
                        self.object_mask |= ((carried > 0) & (self._E >= GROW_LEVEL)).astype(np.uint8)
                    self._vote(net)
                    self._grow(net, own)
                elif os.environ.get("NET_REFINE") in ("1", "2") and "q_lo" in net:
                    self._refine_target(net, gray, H, own, carried)
                if os.environ.get("NET_CONNECTED") == "1":
                    # (user 2026-11-18) the target is ONE connected region: the one holding its main blob; blobs met by
                    # the carried outline but apart from it are not the target (camo_wood f130: a still box beside it
                    # joined, then took the lock)
                    # on the mask's own box only (all of it lies there: the same result, less to label)
                    bx_, by_, bw_, bh_ = cv2.boundingRect(self.object_mask)
                    box = (slice(by_, by_ + bh_), slice(bx_, bx_ + bw_))
                    n_, lab_ = cv2.connectedComponents(np.ascontiguousarray(self.object_mask[box]), connectivity=8)
                    if n_ > 2:
                        main = self.blob_lab[box] == best.label
                        ids_ = np.bincount(lab_[main & (lab_ > 0)], minlength=n_)
                        if ids_.any():
                            keep = (lab_ == int(ids_.argmax())).astype(np.uint8)
                            self.object_mask = np.zeros_like(self.object_mask)
                            self.object_mask[box] = keep
                            sub = self.blob_lab[box]
                            self.target_labels = {i for i in self.target_labels if (keep[sub == i] > 0).any()} | {best.label}
                if getattr(self, "appear", None) is not None and self.object_mask.any():
                    # the rematch accepted: the models learn its look now (0.9 old + 0.1 new)
                    self.appear.update(self._rgb, self.object_mask > 0)
                ys_, xs_ = np.nonzero(self.object_mask)
                best_uv = (float(xs_.mean()), float(ys_.mean()))
                if os.environ.get("NET_DEEP") == "1" and len(xs_):
                    # (user 2026-11-19) the tracker's point: the mask's deepest pixel (farthest from its edge) - always
                    # on the mask, the least moved by its edge's errors (a centre can fall off a corner piece's fringe)
                    bx_, by_, bw_, bh_ = cv2.boundingRect(self.object_mask)
                    dt_ = cv2.distanceTransform(np.pad(self.object_mask[by_:by_ + bh_, bx_:bx_ + bw_], 1), cv2.DIST_L2, 3)[1:-1, 1:-1]
                    yy_, xx_ = np.unravel_index(int(np.argmax(dt_)), dt_.shape)
                    best_uv = (float(bx_ + xx_), float(by_ + yy_))
                self._half_from_mask()
                measured = np.array(best_uv)
                self.misses = 0
                # its points: those on its new outline (points slid onto the background are dropped)
                pts = self.tg_pts.reshape(-1, 2)
                if len(pts) and not os.environ.get("NET_HOLD") == "1":  # design 053: the group's points are kept by their motion, not the outline
                    xs = np.clip(pts[:, 0].astype(int), 0, w - 1)
                    ys = np.clip(pts[:, 1].astype(int), 0, h - 1)
                    self.tg_pts = pts[self.object_mask[ys, xs] > 0].reshape(-1, 1, 2).astype(np.float32)
            else:
                # the net sees moving solids only: a target that has stopped is no blob; its own points saying it is
                # still, it is kept where it is (the stop hold drops it after 3 s); otherwise a miss
                if not (own is not None and (np.hypot(*own) <= STILL_PX or os.environ.get("NET_HOLD") == "1")):
                    self.misses += 1  # design 053: followed by its own points, a frame without its blob is no miss
                self.object_mask = carried
                if grow:
                    self._grow(net, own)
        else:
            self.object_mask = carried
            if grow:
                self._grow(None, own)
        if self.misses >= self.max_misses:
            self._drop_target("net_lost")
            self.lost_left = 15
            return Observation("acquire")
        prev_uv = np.array([self.u, self.v])
        if measured is not None:
            self.u, self.v = float(measured[0]), float(measured[1])
        else:
            self.u, self.v = float(cu), float(cv_)
        moved = own if own is not None else (np.array([self.u, self.v]) - self._carry(H, prev_uv[None])[0])
        if os.environ.get("NET_NOJUMP") in ("1", "2") and own is not None and len(self.motion) >= 2:
            # (user 2026-11-19) a mover does not stop within one frame: a stop is a slowing over frames. The target
            # measured still right after moving, by more than its frame-to-frame change so far (its own acceleration's
            # scatter over its recent frames, plus the measurement noise of both frames) explains at ALPHA, is not
            # the target stopping: its lock slid onto something still (a still box it passed: wood_fast f71), or the
            # lock was wrong (a switch measured during a head turn beyond LK's reach: capsule_carpet_s303 f103).
            # Then a blob near it moving on as the target did takes the lock; none: the lock is let go.
            last = np.asarray(self.motion[-1], float)
            if np.hypot(*last) > STILL_PX and np.hypot(*own) <= STILL_PX:
                hist = np.asarray(self.motion, float)
                d_ = np.diff(hist, axis=0)
                s2a = float(np.median((d_ ** 2).sum(1))) / ME.chi2_level(0.5, 2)
                s2m = max(v for v in (self._own_s2, self._bg_s2, 0.0) if v is not None)
                lev = ME.chi2_level(ME.ALPHA, 2)
                var = s2a + 2 * s2m
                if var > 0 and float(((own - last) ** 2).sum()) / var > lev:
                    on = None
                    if net is not None:
                        reach = self.half * self.reach_sizes + self.reach_px + 2 * np.hypot(*last)
                        go = [c for c in self.lite_cands if getattr(c, "measured", False) and c.light <= 0.5
                              and np.hypot(c.u - self.u, c.v - self.v) <= reach
                              and float(((np.asarray(c.flow) - last) ** 2).sum()) / var <= lev]
                        if go:
                            on = min(go, key=lambda c: np.hypot(c.u - self.u, c.v - self.v))
                    if os.environ.get("NET_DEBUG") and self.frame_no in {int(x_) for x_ in os.environ["NET_DEBUG"].split(",")} or os.environ.get("NOJUMP_LOG"):
                        print("NOJUMP f", self.frame_no, "last", np.round(last, 2).tolist(), "own", np.round(own, 2).tolist(),
                              "var", round(var, 3), "to", None if on is None else (round(on.u), round(on.v), np.round(on.flow, 2).tolist()), flush=True)
                    if on is not None:
                        return self._lock_net(gray, on, "nojump")
                    if os.environ.get("NET_NOJUMP") == "1":
                        self._drop_target("net_jump")
                        return Observation("acquire")
                    # NET_NOJUMP=2 (user 2026-11-19): a mover can stop within one frame (stop_and_go_wood_s304 f46) and
                    # a moving target can be measured still for a frame (carpet_rolling f7): a still measure alone is no
                    # proof of a slide; the lock moves only to a blob that moves on as the target did, else it stays
        # NET_COAST (user 2026-11-19): without its own points the target's motion is unknown - a blob centre's jump
        # is not its motion (bedroom_carpet_walker_s310 f76: a jump of 13 px taken as its speed, then coasted on, so
        # no rival was ever twice as fast); its speed is left as it was last measured. With neither its points nor
        # its blob (net frame) the lock is not shown on a moving object: _maybe_switch_net lets a mover take it.
        coast = os.environ.get("NET_COAST") == "1"
        self._no_measure = own is None and measured is None
        if not (coast and own is None):
            self.vel = 0.6 * self.vel + 0.4 * moved
            self.motion = (self.motion + [tuple(moved)])[-15:]
            self.still_frames = self.still_frames + 1 if np.hypot(*moved) <= STILL_PX else 0
        if self.still_frames >= (45 if "stophold" in FLAGS else self.motion_timeout):
            self._drop_target("net_still")
            return Observation("acquire")
        if net is not None or len(self.tg_pts) < N_TARGET // 2:
            self._refill_in_mask(gray)
        self.belief.step()
        return Observation("track", self.u, self.v, 1.0 if self.misses == 0 else 0.5, self.half)
