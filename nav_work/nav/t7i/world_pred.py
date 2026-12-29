"""t7i/world_pred.py: design 055 T7i - the locked target's state in the WORLD (odometry) frame, from what the robot has
(head pose + trunk odometry -> camera pose, g7/cam.py; no truth).
Measurement (tracker measured its blob on a net frame, object-mask bbox bb): bearing = ray through (tracker u, blob bottom
y1); range = floor hit of that ray (front contact) + half the blob's width in metres (centre of a roughly round object,
at most WP_HALFMAX); blob touching the picture's bottom, ray not hitting the floor or range > WP_RMAX -> no range sample.
Range state = median of the range samples of the last WP_RWIN s (none yet: the bottom row's floor hit, capped).
Ground point P = camera + bearing * range. Velocity = Theil-Sen slope of P over the last WP_VWIN s (>= 3 points over
>= 0.25 s), set to 0 below WP_VMIN, clipped to WP_VMAX.
j4 (trk_i.py, env WP_TOUCH=1): no range sample from a blob that touches another net blob; hint only with >= WP_RN valid samples.
Gate (WP_GATE deg, 0 = off): a measurement whose bearing differs from the prediction by more than the gate is not taken
(the target is kept predicted) unless WP_GATEN net frames in a row disagree (then the state restarts from the tracker).
Not measured (tracker misses > 0, or gated): P = P_last + v * TAU * (1 - exp(-dt / TAU)) (WP_TAU s), projected with the
current camera pose into a pixel (off the picture allowed; behind the camera -> a far pixel ~89 deg off the axis, same side).
State resets on a new lock (acquire -> track or lock_path change)."""
import os, math, sys
import numpy as np
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/g7')
from cam import pix_dir, F as FPX, CX, CY

W, H = 360, 640


def envf(k, d):
    return float(os.environ.get(k, d))


def ang(a, b):
    return abs(math.degrees(math.atan2(a[0] * b[1] - a[1] * b[0], a[0] * b[0] + a[1] * b[1])))


class WorldPred:
    def __init__(self):
        self.tau = envf('WP_TAU', 1.0); self.vwin = envf('WP_VWIN', 1.0); self.vmax = envf('WP_VMAX', 1.2)
        self.vmin = envf('WP_VMIN', 0.2); self.rmax = envf('WP_RMAX', 6.0); self.rwin = envf('WP_RWIN', 1.0)
        self.halfmax = envf('WP_HALFMAX', 0.3); self.gate = envf('WP_GATE', 0.0); self.gaten = int(envf('WP_GATEN', 4))
        self.reset(); self.path = None

    def reset(self):
        self.hist = []; self.rh = []; self.P = None; self.t_last = None; self.vel = np.zeros(2); self.nbad = 0; self.nmeas = 0

    def range_n(self, t):
        """T7i j4: valid range samples in the last WP_RWIN s"""
        return sum(1 for x in self.rh if t - x[0] <= self.rwin)

    def bearing_range(self, t, C, Rwc, u, bb, touch_other=False):
        d = pix_dir(Rwc, np.array([u]), np.array([bb[3] + 0.5]))[0]
        hz = np.hypot(d[0], d[1]); az = np.array([d[0], d[1]]) / max(hz, 1e-9)
        r0 = C[2] * hz / -d[2] if d[2] < -1e-3 else None
        if r0 is not None and bb[3] < H - 3 and r0 <= self.rmax and not touch_other:
            half = min(0.5 * (bb[2] - bb[0] + 1) / FPX * r0, self.halfmax)
            self.rh.append((t, r0 + half))
        self.rh = [x for x in self.rh if t - x[0] <= self.rwin]
        if self.rh: r = float(np.median([x[1] for x in self.rh]))
        else: r = min(r0, self.rmax) if r0 is not None else self.rmax
        return az, r

    def take(self, t, P):
        self.hist.append((t, P)); self.hist = [h for h in self.hist if t - h[0] <= self.vwin]
        v = np.zeros(2)
        if len(self.hist) >= 3 and self.hist[-1][0] - self.hist[0][0] >= 0.25:
            ts = np.array([h[0] for h in self.hist]); ps = np.array([h[1] for h in self.hist])
            ii, jj = np.triu_indices(len(ts), 1); dt = ts[jj] - ts[ii]; ok = dt > 0.05
            if ok.any():
                v = np.median((ps[jj] - ps[ii])[ok] / dt[ok][:, None], 0)
        s = np.hypot(*v)
        self.vel = np.zeros(2) if s < max(self.vmin, 1e-9) else v * min(1.0, self.vmax / s)
        self.P = P; self.t_last = t; self.nmeas += 1

    def pred_ground(self, t):
        dt = max(0.0, t - self.t_last)
        return self.P + self.vel * self.tau * (1 - math.exp(-dt / self.tau))

    def project(self, C, Rwc, P):
        d = (np.array([P[0], P[1], 0.0]) - C) @ Rwc   # camera (forward, left, up)
        z = d[0]
        if z < 0.02:
            lat = np.array([d[1], d[2]]); lat = lat / max(np.hypot(*lat), 1e-9)
            z = 0.0175; d = np.array([z, lat[0], lat[1]])
        return float(CX - FPX * d[1] / z), float(CY - FPX * d[2] / z)

    def step(self, t, C, Rwc, st, path, u, misses, bb, net, touch_other=False):
        """once per frame after the tracker; returns the (u, v) to report instead of the tracker's, or None"""
        if st != 'track':
            self.reset(); self.path = None; return None
        if path != self.path:
            self.reset(); self.path = path
        if misses == 0 and net and bb is not None:
            az, r = self.bearing_range(t, C, Rwc, u, bb, touch_other)
            if self.gate > 0 and self.P is not None:
                Pp = self.pred_ground(t)
                if ang(az, Pp - C[:2]) > self.gate:
                    self.nbad += 1
                    if self.nbad < self.gaten:
                        return self.project(C, Rwc, Pp)
                    self.reset(); self.path = path
                    az, r = self.bearing_range(t, C, Rwc, u, bb)
            self.nbad = 0
            self.take(t, C[:2] + az * r); return None
        if self.P is None: return None
        if misses > 0 or self.nbad > 0:
            return self.project(C, Rwc, self.pred_ground(t))
        return None
