"""036e: what the camera did between two frames, from the whole picture, as animals do it.

Efference copy and vestibular sense first: the gyro's rotation and the joints' translation predict
where every still point should go. The picture then corrects them (flow parsing): points whose
structure beats the camera's noise are followed from where the prediction puts them, and the six
pose numbers are fitted to all of them together with the sensors as priors of their declared
accuracy, each source weighted by its own error. What moves on its own does not fit the common
motion and is dropped (a few passes); it is a minority.

Depth: a translating camera moves a near point more than a far one. On the floor the depth is known
from geometry (the camera's height and the floor's direction, from the joints); elsewhere it is not,
and a point's shift along its parallax direction is left free over the depths it could have (nearer
than nothing the head could see, NEAREST_DEPTH_M, out to infinity).

Axes are cv2's; X_new = R X_old + t (metres). Only robot inputs; no MuJoCo.
"""

from __future__ import annotations

import cv2
import numpy as np

from scene_tracker import EXTRA_PX, NEAREST_DEPTH_M, _cell_ceiling, _noise_ceiling, eig2, noise_sigma, structure


def rotvec(w: np.ndarray) -> np.ndarray:
    R, _ = cv2.Rodrigues(np.asarray(w, dtype=np.float64).reshape(3, 1))
    return R


class FlowParsing:
    def __init__(
        self,
        K: np.ndarray,
        rot_sd: float,
        pos_sd: float,
        window: int = 15,
        cell: int = 20,
        false_alarm: float = 1e-3,
        rounds: int = 2,
    ):
        """`rot_sd` rad and `pos_sd` m: the sensors' declared error per frame and axis."""
        self.K, self.K_inv = K, np.linalg.inv(K)
        self.rot_sd, self.pos_sd = rot_sd, pos_sd
        self.window, self.cell, self.rounds = window, cell, rounds
        self.ceiling_unit = _noise_ceiling(window, false_alarm)  # per site: the corner test at a chosen point
        self.cell_ceiling_unit = _cell_ceiling(window, cell, false_alarm)  # the cell's strongest site
        self.limit2 = -2.0 * np.log(false_alarm)
        self.prev: np.ndarray | None = None
        self.prev_floor: tuple | None = None
        self.R = np.eye(3)
        self.t = np.zeros(3)
        self.cov = np.diag([rot_sd**2] * 3 + [pos_sd**2] * 3)
        self.prior_cov: np.ndarray | None = None  # 036h: full 6x6 from the kinematics, else diag(rot_sd, pos_sd)
        self.H_step: np.ndarray | None = None
        self.H_floor: np.ndarray | None = None
        self.floor_used: tuple | None = None  # 037s: (normal, height) of the floor H_floor was made with
        self.used = 0
        self.moving_points = 0

    # ------------------------------------------------------------------ points
    def _points(self, gray: np.ndarray, exclude: np.ndarray | None, sigma: float):
        """The strongest measurable site in each cell: spread over the whole picture."""
        a, b, c = structure(gray, self.window)
        big, small, d_big = eig2(a, b, c)
        ceiling = self.ceiling_unit * sigma**2
        cell_ceiling = self.cell_ceiling_unit * sigma**2
        h, w = gray.shape
        r = self.window
        pts = []
        for y0 in range(r, h - r, self.cell):
            for x0 in range(r, w - r, self.cell):
                blk = big[y0 : min(y0 + self.cell, h - r), x0 : min(x0 + self.cell, w - r)]
                if blk.size == 0:
                    continue
                iy, ix = np.unravel_index(int(np.argmax(blk)), blk.shape)
                y, x = y0 + iy, x0 + ix
                if big[y, x] <= cell_ceiling or (exclude is not None and exclude[y, x]):
                    continue
                pts.append((x, y))
        if not pts:
            return None
        p = np.array(pts)
        xs, ys = p[:, 0], p[:, 1]
        return xs, ys, big[ys, xs], small[ys, xs], d_big[ys, xs], small[ys, xs] > ceiling

    # ------------------------------------------------------------------ model
    def _project(self, rays: np.ndarray, inv_depth: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
        """Pixels in the new frame of points on `rays` (z = 1) at inverse depth `inv_depth` (0 = far).
        X_new ~ R ray + inv_depth * t (scaled by depth, which projection ignores)."""
        X = rays @ R.T + inv_depth[:, None] * t[None, :]
        q = X @ self.K.T
        return q[:, :2] / q[:, 2:3]

    # ------------------------------------------------------------------ update
    def update(
        self,
        gray: np.ndarray,
        R_gyro: np.ndarray,
        t_joints: np.ndarray,
        floor_normal: np.ndarray,
        floor_height: float,
        floor_prob: np.ndarray | None = None,
        exclude: np.ndarray | None = None,
    ) -> None:
        """`floor_normal`, `floor_height`: the floor (unit normal pointing down, camera height) in
        this frame's camera axes; `floor_prob`: the network's chance that a pixel is floor (this
        frame); `exclude`: pixels known to be the target."""
        before, self.prev = self.prev, gray
        floor_before, self.prev_floor = self.prev_floor, (floor_normal, floor_height, floor_prob, exclude)
        self.R, self.t = R_gyro, np.asarray(t_joints, float)
        self.H_step = self.K @ self.R @ self.K_inv
        # the floor plane's map (X_new = (R + t n^T / h) X on n.X = h): what most of the picture,
        # and anything standing on the floor near it, does; for carrying positions and frames
        self.H_floor = self.H_step
        self.floor_used = None if floor_before is None else (np.asarray(floor_before[0], float), float(floor_before[1]))
        if floor_before is not None:
            self.H_floor = self.K @ (self.R + np.outer(self.t, floor_before[0]) / max(floor_before[1], 1e-6)) @ self.K_inv
        self.cov = self.prior_cov if self.prior_cov is not None else np.diag([self.rot_sd**2] * 3 + [self.pos_sd**2] * 3)
        self.used = self.moving_points = 0
        if before is None or floor_before is None:
            return
        n_b, h_b, fprob_b, excl_b = floor_before
        sigma = max(noise_sigma(before), 0.5)
        sites = self._points(before, excl_b, sigma)
        if sites is None or len(sites[0]) < 12:
            return
        xs, ys, big, small, d_big, two = sites
        rays = np.c_[xs, ys, np.ones(len(xs))] @ self.K_inv.T  # z = 1
        # depth on the floor, from geometry: n . X = h with X = Z * ray
        nd = rays @ n_b
        on_floor = nd > 1e-6
        if fprob_b is not None:
            on_floor &= fprob_b[ys, xs] > 0.5
        inv_depth = np.where(on_floor, nd / max(h_b, 1e-6), 0.0)
        x = np.zeros(6)
        all_sites = (xs, ys, big, small, d_big, two, rays, inv_depth, on_floor)
        for round_ in range(self.rounds):
            xs, ys, big, small, d_big, two, rays, inv_depth, on_floor = all_sites
            # measured: followed from where the sensors (then the refined fit) say they go
            R0, t0 = rotvec(x[:3]) @ R_gyro, self.t + x[3:]
            pred0 = self._project(rays, np.where(on_floor, inv_depth, 0.0), R0, t0).astype(np.float32)
            old = np.stack([xs, ys], 1).astype(np.float32)
            new, found, _ = cv2.calcOpticalFlowPyrLK(
                before, gray, old, pred0.copy(), winSize=(self.window, self.window), maxLevel=3,
                flags=cv2.OPTFLOW_USE_INITIAL_FLOW, minEigThreshold=1e-6,
            )
            ok = found.ravel() == 1
            # a point the camera has carried out of the picture (predicted there, or "found" there) has no
            # window to be measured in: LK still reports some of them (036h, wood_fast 18: a 170 px turn
            # took 117 of 257 points out, 10 came back "found", 29 px off)
            h, w = gray.shape
            m = self.window
            for q in (pred0, new):
                ok &= (q[:, 0] >= m) & (q[:, 0] <= w - 1 - m) & (q[:, 1] >= m) & (q[:, 1] <= h - 1 - m)
            if ok.sum() < 12:
                return
            xs, ys, big, small, d_big, two = xs[ok], ys[ok], big[ok], small[ok], d_big[ok], two[ok]
            rays, inv_depth, on_floor, new = rays[ok], inv_depth[ok], on_floor[ok], new[ok].astype(np.float64)
            x, A, keep = self._fit(x, R_gyro, rays, inv_depth, on_floor, new, big, small, d_big, two, sigma)
        self.R = rotvec(x[:3]) @ R_gyro
        self.t = self.t + x[3:]
        self.cov = np.linalg.inv(A)
        self.H_step = self.K @ self.R @ self.K_inv
        self.H_floor = self.K @ (self.R + np.outer(self.t, n_b) / max(h_b, 1e-6)) @ self.K_inv
        self.used = int(keep.sum())
        self.moving_points = int((~keep).sum())

    def _fit(self, x, R_gyro, rays, inv_depth, on_floor, new, big, small, d_big, two, sigma):
        # each point's error: along its strong direction 2 s^2 / lambda, along the weak one the same
        # if it is a corner, else unmeasured; plus the calibrated extra error
        d_small = np.stack([-d_big[:, 1], d_big[:, 0]], 1)
        var_big = 2 * sigma**2 / big + EXTRA_PX**2
        var_small = np.where(two, 2 * sigma**2 / np.maximum(small, 1e-9) + EXTRA_PX**2, 1e6)
        rho_max = 1.0 / NEAREST_DEPTH_M
        prior_inv = np.linalg.inv(self.prior_cov) if self.prior_cov is not None else np.diag([1 / self.rot_sd**2] * 3 + [1 / self.pos_sd**2] * 3)
        n = len(rays)
        keep = np.ones(n, bool)
        for _ in range(4):
            R = rotvec(x[:3]) @ R_gyro
            t = self.t + x[3:]
            rho = np.where(on_floor, inv_depth, 0.0)
            pred = self._project(rays, rho, R, t)
            # off the floor the depth is unknown: the shift along the parallax direction is left
            # free (no information there); across it, it is measured as usual
            # Known limit (036h): on a plain glossy floor most of what is seen is the room mirrored in
            # it, whose virtual depth lies beyond the floor; taken at floor depth it under-reads the
            # turn (plain_crossing: yaw -2.4 %, gone with reflectance 0). Giving floor points a depth
            # range instead cost every textured floor 2-3x in accuracy (cmp_variants, 10 tuning
            # worlds), so floor depth stays; telling mirror from floor per point is for later.
            # The bias grows with the turn: stop_and_go 85 (160 px head turn, tiled floor) is 7.0 px off
            # on the clean render and 1.1 px with reflections removed (same trajectory and inputs replayed;
            # sensors alone 2.2 px), so the cost lands on fast turns.
            par = self._project(rays, np.where(on_floor, inv_depth, rho_max), R, t) - pred
            par = np.where(on_floor[:, None], 0.0, par)
            norm = np.linalg.norm(par, axis=1, keepdims=True)
            u_par = np.where(norm > 1e-9, par / np.maximum(norm, 1e-9), 0.0)
            r = new - pred
            Cs = (
                var_big[:, None, None] * np.einsum('ni,nj->nij', d_big, d_big)
                + var_small[:, None, None] * np.einsum('ni,nj->nij', d_small, d_small)
                + 1e6 * np.einsum('ni,nj->nij', u_par, u_par) * (norm[:, :, None] > 1e-2)
            )
            Wm = np.linalg.inv(Cs)
            # numerical Jacobian of the prediction
            J = np.zeros((n, 2, 6))
            for j in range(6):
                dx = np.zeros(6)
                dx[j] = 1e-5 if j < 3 else 1e-5
                Rj = rotvec(x[:3] + dx[:3]) @ R_gyro
                tj = self.t + x[3:] + dx[3:]
                J[:, :, j] = (self._project(rays, rho, Rj, tj) - pred) / dx[j]
            if _ == 0:
                # First, every point against the SENSORS' prediction, with the sensors' own error
                # added (J P0 J^T): a point the gyro and joints cannot explain within their error is
                # moving on its own or mismeasured, and takes no part. (Fitting all points first let
                # movers and bad tracks pull the fit, after which the good points were the ones
                # dropped: 036g, held-out frames with 5-8 px errors.)
                P0 = np.linalg.inv(prior_inv)
                Cp = Cs + np.einsum('nia,ab,njb->nij', J, P0, J)
                chi = np.einsum('ni,nij,nj->n', r, np.linalg.inv(Cp), r)
            else:
                chi = np.einsum('ni,nij,nj->n', r, Wm, r)
            keep = chi <= self.limit2
            if keep.sum() < 12:
                keep = np.ones(n, bool)
            Jk, Wk, rk = J[keep], Wm[keep], r[keep]
            A = np.einsum('nia,nij,njb->ab', Jk, Wk, Jk) + prior_inv
            g = np.einsum('nia,nij,nj->a', Jk, Wk, rk) - prior_inv @ x
            step = np.linalg.solve(A, g)
            x = x + step
        return x, A, keep

    def map_cov(self, u: float, v: float) -> np.ndarray:
        """2x2 covariance, at pixel (u, v) of the previous frame, of where the rotation map puts a far
        still point: the fitted rotation's own uncertainty, carried to the picture."""
        ray = self.K_inv @ np.array([u, v, 1.0])
        base = self._project(ray[None], np.zeros(1), self.R, self.t)[0]
        J = np.zeros((2, 3))
        for j in range(3):
            dx = np.zeros(3)
            dx[j] = 1e-5
            J[:, j] = (self._project(ray[None], np.zeros(1), rotvec(dx) @ self.R, self.t)[0] - base) / 1e-5
        return J @ self.cov[:3, :3] @ J.T
