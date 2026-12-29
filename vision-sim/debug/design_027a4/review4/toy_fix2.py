"""Design check for 027a v4, sections 9-10: target whereabouts and claiming, as one recursion.

Perception is ideal here (regions, tracks, what covers what come from the scene definition), so
only the target-layer mathematics is tested. Target position belief is a deterministic grid (4 px
cells) in three motion modes: S stopped, M moving with the last seen velocity, U moving with
unknown velocity. No random numbers: results do not depend on a seed.

  python debug/design_027a4/target_layer_toy.py            # all scenes, default priors
  python debug/design_027a4/target_layer_toy.py --sweep    # sensitivity to the declared priors
"""

from __future__ import annotations

import argparse
import math

import cv2
import numpy as np

CELL = 4  # px, about one independent sample (l = 3.9 px)
W, H = 640 // CELL, 360 // CELL
MARGIN = 32  # cells kept beyond the frame, the "outside the picture" part of the grid
GW, GH = W + 2 * MARGIN, H + 2 * MARGIN
ALPHA = 1e-3
DEBUG = False
NO_SNOWBALL = True
F2 = True
F3 = True
F4 = True
DN = 16
V_MAX = 64.0  # px/frame, declared physical assumption
A_MAX = V_MAX / (0.5 * 15)  # px/frame^2: from rest to V_MAX in 0.5 s, declared
SIGMA_V = 0.3  # px, per-frame motion measurement error (ideal perception in this toy)


# ----------------------------------------------------------------------------- scenes
# A scene is a function k -> list of objects (id, kind, colour, rect px (x0, y0, x1, y1), z).
# kind 'target' is ground truth used only for scoring; the filter never reads it.

def obj(i, kind, colour, x0, y0, x1, y1, z):
    return dict(id=i, kind=kind, colour=colour, rect=(x0, y0, x1, y1), z=z)


def video1(k):
    """Target leaves through the top; a cover jumps off a still cube of the same colour."""
    out = []
    ty = 40 - 10 * (k + 1)
    if ty > -40:
        out.append(obj(1, 'target', 'green', 300, ty, 340, ty + 40, 1))
    out.append(obj(2, 'cube', 'green', 300, 110, 340, 150, 1))
    cx = 290 if k < 12 else 290 + 30 * (k - 11)
    if cx < 640:
        out.append(obj(3, 'cover', 'blue', cx, 100, cx + 60, 160, 2))
    return out


def video2_deleted(k):
    """Target deleted mid-floor by the test script; a still cube between two moving dark legs."""
    out = []
    tx = 300 - 4 * (k + 1)
    if k < 30:
        out.append(obj(1, 'target', 'green', tx, 150, tx + 40, 190, 1))
    out.append(obj(2, 'cube', 'green', 60, 150, 120, 210, 1))
    off = max(0, k - 35) * 8
    out.append(obj(3, 'leg', 'dark', 0 + off, 100, 70 + off, 260, 2))
    out.append(obj(4, 'leg', 'dark', 90 + off, 100, 160 + off, 260, 2))
    return out


def video3_deleted(k):
    """Target deleted; a still cube and its twin appear from nothing near where it vanished."""
    out = []
    tx = 100 + 4 * (k + 1)
    if k < 25:
        out.append(obj(1, 'target', 'green', tx, 150, tx + 40, 190, 1))
    if k >= 27:
        out.append(obj(2, 'cube', 'green', 224, 150, 264, 190, 1))
        out.append(obj(3, 'cube', 'green', 274, 125, 314, 165, 1))
    return out


def video3_phys(gap):
    """Target walks behind cover X1; a still cube under cover X2 is uncovered later.
    gap = visible floor between the covers in px (0: the covers touch)."""
    def scene(k):
        out = []
        tx = min(100 + 4 * (k + 1), 240)  # walks behind X1 and stays there
        out.append(obj(1, 'target', 'green', tx, 150, tx + 40, 190, 1))
        out.append(obj(3, 'cover', 'blue', 220, 120, 300, 220, 2))
        x2 = 300 + gap
        out.append(obj(2, 'cube', 'green', x2 + 20, 150, x2 + 60, 190, 1))
        if k < 60:
            out.append(obj(4, 'cover', 'blue', x2, 120, x2 + 80, 220, 2))
        return out
    return scene


def video5(k):
    """t_lock 40: target hidden by a cover dropped onto it; still twin C beside the cover; target
    comes out 40 px lower and moves right."""
    out = []
    if k <= 20:
        tx, ty = 200 + 4 * (k + 1), 150
    else:
        tx, ty = 284 + 4 * max(0, k - 25), (150 if k < 26 else 190)
    out.append(obj(1, 'target', 'green', tx, ty, tx + 20, ty + 20, 1))
    out.append(obj(2, 'cube', 'green', 306, 150, 326, 170, 1))
    if k >= 21:
        out.append(obj(3, 'cover', 'blue', 280, 140, 304, 180, 2))
    return out


def video5_phys(k):
    """Video 5 with physical motion: behind the cover the target turns down-right and comes out
    of the cover's lower edge, moving on; still twin C beside the cover the whole time."""
    out = []
    if k <= 20:
        tx, ty = 200 + 4 * (k + 1), 150
    else:
        tx, ty = 284 + 2 * (k - 20), 150 + 4 * (k - 20)
    out.append(obj(1, 'target', 'green', tx, ty, tx + 20, ty + 20, 1))
    out.append(obj(2, 'cube', 'green', 306, 150, 326, 170, 1))
    if k >= 21:
        out.append(obj(3, 'cover', 'blue', 280, 140, 304, 180, 2))
    return out


def t_stop(k):
    """Target moves right 6 px/f, a cover drops on it, it stops under it; the cover leaves upward."""
    out = []
    tx = min(150 + 6 * (k + 1), 264)
    out.append(obj(1, 'target', 'green', tx, 150, tx + 40, 190, 1))
    if k >= 19:
        cy = 130 if k < 29 else 130 - 20 * (k - 28)
        if cy > -80:
            out.append(obj(3, 'cover', 'blue', 240, cy, 320, cy + 80, 2))
    return out


SCENES = {
    'video1': (video1, 45, 'cube must never be claimed'),
    'video2_deleted': (video2_deleted, 70, 'cube must never be claimed'),
    'video3_deleted': (video3_deleted, 60, 'cubes must never be claimed'),
    "video3' gap 30": (video3_phys(30), 90, 'cube must never be claimed'),
    "video3' gap 0": (video3_phys(0), 90, 'ambiguous: report, expected not claimed'),
    'video5 (teleports 40 px)': (video5, 60, 'C never claimed; target jumps 40 px in one frame behind the cover (not physical): report'),
    "video5' physical": (video5_phys, 45, 'C never claimed; target re-claimed after it comes out'),
    't_stop': (t_stop, 60, 'target re-claimed after the cover leaves'),
}


# ----------------------------------------------------------------------------- perception (ideal)

def label_map(objs):
    lab = np.zeros((H, W), np.int32)
    for o in sorted(objs, key=lambda o: o['z']):
        x0, y0, x1, y1 = [int(round(v / CELL)) for v in o['rect']]
        lab[max(0, y0):max(0, y1), max(0, x0):max(0, x1)] = o['id']
    return lab


def to_grid(a):
    g = np.zeros((GH, GW), a.dtype)
    g[MARGIN:MARGIN + H, MARGIN:MARGIN + W] = a
    return g


def box(a, size):
    size = max(1, int(size))
    return cv2.boxFilter(a.astype(np.float32), -1, (size, size), normalize=False, borderType=cv2.BORDER_CONSTANT)


# ----------------------------------------------------------------------------- the target layer

class TargetLayer:
    """Target whereabouts as one recursion over {T_k: target is track k} + hidden grid + O."""

    def __init__(self, target_size_px, eps_out=0.05, pi_else=1e-3, b_scale=1.0, lookalike_pseudo=0.5):
        self.s = max(3, int(round(target_size_px / CELL)))  # footprint side in cells
        self.eps = eps_out  # per-sample outlier rate (declared; measured online on the real system)
        self.pi = pi_else
        self.b_scale = b_scale
        self.pseudo = lookalike_pseudo
        self.T = {}  # track id -> mass
        # Hidden target: S = stopped (position only); V[b] = moving with velocity vb[b] (position).
        # Velocity is part of the state, so each frame moves by one velocity: whether the target can
        # cross a visible gap unseen depends on how fast it can really go, frame by frame.
        self.S = np.zeros((GH, GW), np.float32)
        self.V = np.zeros((0, GH, GW), np.float32)
        self.vb = np.zeros((0, 2))
        self.delta = 1.0
        self.O = 0.0
        self.age_hidden = 0
        self.age_moving = 0
        self.excl = {}
        self.track_of = {}
        self.next_track = 1
        self.origin = {}
        self.births = {'revealed': 0, 'entered': 0, 'nothing': 0}
        self.frames = 0
        self.other_tracks = []
        self.claimed = None
        self.last = {}
        self.target_colour = None
        # How the target has been seen to move: speed and frame-to-frame change of velocity. Learned
        # from its own track (floor: 3 x measurement noise); V_MAX and A_MAX are only caps.
        self.speed_scale = 3 * SIGMA_V
        self.accel_scale = 3 * SIGMA_V
        self.nu = 1  # observed velocities of the target: degrees of freedom of the Student-t
        self.other_speeds = {}  # track id -> speeds seen while it was judged another thing
        self.records = []  # other things out of sight: (rect px, exclusion, colour)
        # Unseen OTHER objects: expected number per cell (object centre), per velocity bin. Things can
        # only come from where nobody could see: never seen, covered since last seen empty, or outside.
        axis = np.arange(-DN, DN + 1) * (V_MAX / DN)
        vx, vy = np.meshgrid(axis, axis)
        self.vbo = np.stack([vx.ravel(), vy.ravel()], 1)
        self.D = np.zeros((len(self.vbo), GH, GW), np.float32)

    # -- priors learned from the scene, Laplace / Jeffreys pseudo-counts
    def rho(self):
        n_look = sum(1 for c, _ in self.other_tracks if c == self.target_colour)
        return (n_look + self.pseudo) / (len(self.other_tracks) + 2 * self.pseudo)

    def w_still(self):
        n_still = sum(1 for _, s in self.other_tracks if s)
        return (n_still + 0.5) / (len(self.other_tracks) + 1)

    def b_other(self, kind):
        n_loc = (W * H) / (self.s * self.s)
        rate = (self.births[kind] + 0.5) / (self.frames + 1)
        return self.b_scale * rate / n_loc

    def appearance_ratio(self, colour):
        p_t = 1.0 if colour == self.target_colour else 1e-6
        p_g = 1.0 / 50
        r = self.rho()
        return p_t / (r * p_t + (1 - r) * p_g)

    def other_velocity_weights(self):
        # Other things, learned from their own tracks exactly as the target's motion is learned from
        # its: share still (Jeffreys), speeds of the moving ones (Student-t, nu = observations).
        # Before any is seen: scale V_MAX / 2 with nu = 1 (Cauchy-like, nothing assumed).
        ws = self.w_still()
        moving = [v for sp in self.other_speeds.values() for v in sp if v > 3 * SIGMA_V]
        scale = max(moving) if moving else V_MAX / 2
        nu = max(1, len(moving))
        w = (1 + (self.vbo ** 2).sum(1) / (nu * scale ** 2)) ** (-(nu + 2) / 2)
        w = (1 - ws) * w / w.sum()
        w[np.argmin((self.vbo ** 2).sum(1))] += ws
        return w.astype(np.float32)

    def start(self, target_obj, objs):
        tid = self.new_track(target_obj['id'])
        self.T[tid] = 1.0
        self.target_colour = target_obj['colour']
        # half an object per picture area, a priori (Jeffreys pseudo-count), wherever nothing is seen
        unknown = to_grid((label_map(objs) != 0).astype(np.uint8)) > 0  # covered by something
        outside = np.ones((GH, GW), bool)
        outside[MARGIN:MARGIN + H, MARGIN:MARGIN + W] = False
        dens = 0.5 / (W * H)
        mask = (unknown | outside).astype(np.float32)
        own = to_grid((label_map(objs) == target_obj['id']).astype(np.uint8)) > 0
        mask[own] = 0
        self.D = mask[None] * dens * self.other_velocity_weights()[:, None, None]

    def new_track(self, oid):
        tid = self.next_track
        self.next_track += 1
        self.track_of[oid] = tid
        return tid

    def hidden(self):
        return float(self.S.sum()) + float(self.V.sum())

    def total(self):
        return sum(self.T.values()) + self.hidden() + self.O

    def normalise(self):
        z = self.total()
        for k in self.T:
            self.T[k] /= z
        self.S /= z
        self.V /= z
        self.O /= z

    def restart_weights(self):
        # Student-t (scale learned from the target, nu = how often it was seen): with little seen,
        # unusual speeds stay possible; the more it was seen, the more it is expected to move like itself
        w = (1 + (self.vb ** 2).sum(1) / (self.nu * self.speed_scale ** 2)) ** (-(self.nu + 2) / 2)
        return (w / w.sum()).astype(np.float32)

    def make_bins(self, vel):
        r = min(V_MAX, 3 * max(self.speed_scale, float(np.hypot(*vel))) + 3 * self.accel_scale)
        self.delta = max(r / 6, 0.5)
        axis = np.arange(-6, 7) * self.delta
        vx, vy = np.meshgrid(axis, axis)
        new_vb = np.stack([vx.ravel(), vy.ravel()], 1)
        newV = np.zeros((len(new_vb), GH, GW), np.float32)
        for b, v in enumerate(self.vb):  # carry existing moving mass to the nearest new bin
            j = int(np.argmin(((new_vb - v) ** 2).sum(1)))
            newV[j] += self.V[b]
        self.vb, self.V = new_vb, newV

    def predict_others(self, bg_visible):
        D = self.D
        for b, v in enumerate(self.vbo):
            if v[0] or v[1]:
                D[b] = cv2.warpAffine(D[b], np.float32([[1, 0, v[0] / CELL], [0, 1, v[1] / CELL]]), (GW, GH), flags=cv2.INTER_LINEAR, borderValue=0)
        # objects keep arriving from outside the picture at the a-priori density
        outside = np.ones((GH, GW), bool)
        outside[MARGIN:MARGIN + H, MARGIN:MARGIN + W] = False
        dens = 0.5 / (W * H)
        D[:, outside] = dens * self.other_velocity_weights()[:, None]
        # where background is seen, no object is (up to the outlier rate)
        if F2:
            nb = box(bg_visible.astype(np.uint8), self.s - 2)
            D *= np.exp(nb * math.log(self.eps)).astype(np.float32)[None]
        else:
            D *= np.where(bg_visible, self.eps, 1.0).astype(np.float32)[None]
        self.D = D

    def predict(self):
        if self.hidden() <= 0:
            return
        self.age_hidden += 1
        # Jeffreys (scale-free) hazards: the chance of a change this frame is 1/(age + 1)
        h_ms = 1.0 / (self.age_moving + self.age_hidden + 1)
        h_sm = 1.0 / (self.age_hidden + 1)
        moving = self.V.sum(0)
        S = self.S * (1 - h_sm) + moving * h_ms
        V = self.V * (1 - h_ms) + (self.S * h_sm)[None] * self.restart_weights()[:, None, None]
        before = float(V.sum())
        for b, v in enumerate(self.vb):
            if v[0] or v[1]:
                V[b] = cv2.warpAffine(V[b], np.float32([[1, 0, v[0] / CELL], [0, 1, v[1] / CELL]]), (GW, GH), flags=cv2.INTER_LINEAR, borderValue=0)
        # acceleration: velocity spreads to neighbouring bins, mass conserved within the bin range
        n = int(round(math.sqrt(len(self.vb))))
        sd = self.accel_scale / self.delta
        idx = np.arange(n)
        k = (1 + ((idx[:, None] - idx[None]) / max(sd, 1e-3)) ** 2 / self.nu) ** (-(self.nu + 1) / 2)
        k /= k.sum(0, keepdims=True)
        V4 = V.reshape(n, n, GH, GW)
        V4 = np.tensordot(k, V4, axes=(1, 0))  # vy
        V4 = np.tensordot(k, V4.transpose(1, 0, 2, 3), axes=(1, 0)).transpose(1, 0, 2, 3)  # vx
        V = V4.reshape(len(self.vb), GH, GW).astype(np.float32)
        self.O += max(0.0, before - float(V.sum()))  # beyond the grid margin: somewhere unknown
        # unexplained relocation, only from mass not currently seen
        self.O += self.pi * (float(S.sum()) + float(V.sum()))
        self.S, self.V = S * (1 - self.pi), V * (1 - self.pi)

    def hide(self, tid, rect, vel, moving_frames):
        """Track tid is no longer seen: its mass becomes a position belief at its last footprint."""
        m = self.T.pop(tid, 0.0)
        if m <= 0:
            return
        cx = int(np.clip(round((rect[0] + rect[2]) / 2 / CELL) + MARGIN, 0, GW - 1))
        cy = int(np.clip(round((rect[1] + rect[3]) / 2 / CELL) + MARGIN, 0, GH - 1))
        self.make_bins(vel)
        if np.hypot(*vel) > 3 * SIGMA_V:
            j = int(np.argmin(((self.vb - np.asarray(vel)) ** 2).sum(1)))
            self.V[j, cy, cx] += m
            self.age_moving = moving_frames
        else:
            self.S[cy, cx] += m
        self.age_hidden = 0

    def update(self, objs, prev_objs):
        self.frames += 1
        lab = label_map(objs)
        prev_lab = label_map(prev_objs)
        visible = {o['id']: o for o in objs if (lab == o['id']).any()}
        prev_visible = {o['id']: o for o in prev_objs if (prev_lab == o['id']).any()}
        for oid, o in prev_visible.items():
            if oid not in visible and oid in self.track_of:
                tid = self.track_of.pop(oid)
                rect, vel, colour, mv = self.last.get(tid, (o['rect'], (0, 0), o['colour'], 0))
                if self.excl.get(tid, 0) > 0 and not F4:
                    self.records.append((rect, self.excl[tid], colour))
                p_other = 1.0 - self.T.get(tid, 0.0)
                cx = int(np.clip(round((rect[0] + rect[2]) / 2 / CELL) + MARGIN, 0, GW - 1))
                cy = int(np.clip(round((rect[1] + rect[3]) / 2 / CELL) + MARGIN, 0, GH - 1))
                j = int(np.argmin(((self.vbo - np.asarray(vel)) ** 2).sum(1)))
                self.D[j, cy, cx] += p_other  # an other thing now out of sight
                self.hide(tid, rect, vel, mv)
        self.predict()
        bg = to_grid((lab == 0).astype(np.uint8))
        self.predict_others(bg > 0)
        n_bg = box(bg, self.s - 2)  # footprint shrunk by one cell: tolerance for shape and position
        lam_hid = np.exp(n_bg * math.log(self.eps)).astype(np.float32)
        new = []
        for oid, o in visible.items():
            if oid not in self.track_of:
                tid = self.new_track(oid)
                region = lab == oid
                was_covered = (prev_lab[region] != 0).any() and oid not in prev_visible
                at_edge = region[0, :].any() or region[-1, :].any() or region[:, 0].any() or region[:, -1].any()
                kind = 'revealed' if was_covered else ('entered' if at_edge else 'nothing')
                for rect, ex, colour in self.records:
                    if colour != o['colour']:
                        continue  # identity needs the same appearance, not only the same place
                    x0, y0, x1, y1 = [int(round(v / CELL)) for v in rect]
                    inside = region[max(0, y0):max(0, y1), max(0, x0):max(0, x1)].sum() / max(1, region.sum())
                    if inside > 0:
                        self.excl[tid] = max(self.excl.get(tid, 0.0), ex * inside)
                new.append((tid, oid, o, region, kind))
        S0, V0 = self.S.copy(), self.V.copy()
        self.S = self.S * lam_hid
        self.V = self.V * lam_hid[None]
        for tid, oid, o, region, kind in new:
            r = to_grid(region.astype(np.uint8))
            n_out = float(region.sum()) - box(r, self.s + 2)
            lam_k = (np.exp((n_bg + np.maximum(n_out, 0)) * math.log(self.eps)) * (box(r, self.s) > 0)).astype(np.float32)
            a = self.appearance_ratio(o['colour'])
            # Explained as another thing: an unseen one whose centre could be inside it, or one that
            # was simply missed by detection (b_other('nothing'), a floor, learned like the rest).
            inside = r > 0
            # Missed by detection all along: each independent sample of it would have had to be an
            # outlier. A conspicuous thing cannot be missed; a faint one can.
            missed = self.eps ** float(region.sum())
            comp = (box(r, self.s) > 0) if F3 else inside
            l_other = float(self.D[:, comp].sum()) + missed
            cS = float((S0 * lam_k).sum()) * a
            cV = (V0 * lam_k[None]).sum((1, 2)) * a if len(V0) else np.zeros(0)
            from_o = self.O * a * missed  # the target too can only have been missed, not appear
            mass = cS + float(cV.sum()) + from_o
            # every hypothesis in which k is NOT the target needs k to be another thing (factor
            # l_other); dividing the new one by it instead keeps small numbers representable
            self.T[tid] = mass / max(l_other, 1e-300) * (1 - self.excl.get(tid, 0.0))
            if DEBUG: print(f'      birth f{self.frames-1} oid{oid} kind={kind} cells={int(region.sum())} A={a:.3g} cS={cS:.3g} cV={float(cV.sum()):.3g} fromO={from_o:.3g} O={self.O:.3g} Dsum={float(self.D[:, inside].sum()):.3g} missed={missed:.3g} excl={self.excl.get(tid,0):.3g} hidden={self.hidden():.3g} vbmax={float(np.abs(self.vb).max()) if len(self.vb) else 0:.3g}')
            self.D[:, inside] = 0  # whatever was unseen there is now in view
            tot = mass if mass > 0 else 1.0
            self.origin[tid] = dict(S=cS / tot, V=cV / tot, O=from_o / tot, vb=self.vb.copy(), delta=self.delta)
            self.births[kind] += 1
        self.normalise()
        for tid in list(self.T):
            oid = next((o for o, t in self.track_of.items() if t == tid), None)
            if oid is None or oid not in visible or oid not in prev_visible:
                continue
            if tid in self.origin and not self.origin[tid].get('done'):
                v = np.subtract(visible[oid]['rect'][:2], prev_visible[oid]['rect'][:2]).astype(float)
                self.T[tid] *= self.motion_ratio(v, self.origin[tid])
                self.origin[tid]['done'] = True
        self.normalise()
        for tid in self.T:
            for tj, mj in self.T.items():
                if tj != tid:
                    self.excl[tid] = max(self.excl.get(tid, 0.0), mj)
        for tid in self.T:
            if NO_SNOWBALL is False and self.excl.get(tid, 0) > 0.5 and tid != self.claimed:
                self.T[tid] *= (1 - self.excl[tid])
        self.normalise()
        for oid, o in visible.items():
            tid = self.track_of[oid]
            v = np.subtract(o['rect'][:2], prev_visible[oid]['rect'][:2]) if oid in prev_visible else None
            last_rect, last_v, _, mv = self.last.get(tid, (None, None, None, 0))
            if v is not None and self.T.get(tid, 0) >= 0.5:
                self.nu += 1
                self.speed_scale = max(self.speed_scale, float(np.hypot(*v)))
                if last_v is not None:
                    self.accel_scale = min(A_MAX, max(self.accel_scale, float(np.hypot(*np.subtract(v, last_v)))))
            if v is not None and self.T.get(tid, 0) < 0.5:
                self.other_speeds.setdefault(tid, []).append(float(np.hypot(*v)))
            v = (0.0, 0.0) if v is None else tuple(float(x) for x in v)
            self.last[tid] = (o['rect'], v, o['colour'], mv + 1 if np.hypot(*v) > 1 else 0)
        self.other_tracks = [(self.last[t][2], max(sp) <= 3 * SIGMA_V) for t, sp in self.other_speeds.items() if t in self.last]
        self.claim()
        return visible

    def motion_ratio(self, v, comp):
        def n2(v, mu, var):
            d = np.subtract(v, mu)
            return math.exp(-0.5 * float(d @ d) / var) / (2 * math.pi * var)
        var_m = 2 * SIGMA_V ** 2
        p_target = comp['S'] * n2(v, (0, 0), var_m) + comp['O'] * n2(v, (0, 0), self.speed_scale ** 2 + var_m)
        for w, vb in zip(comp['V'], comp['vb']):
            if w > 0:
                p_target += w * n2(v, vb, var_m + comp['delta'] ** 2 / 6)
        ws = self.w_still()
        p_other = ws * n2(v, (0, 0), var_m) + (1 - ws) * n2(v, (0, 0), (V_MAX / 2) ** 2)
        return p_target / max(p_other, 1e-300)

    def claim(self):
        best = max(self.T.items(), key=lambda kv: kv[1], default=(None, 0.0))
        if self.claimed is not None:
            p = self.T.get(self.claimed, 0.0)
            if p < 0.5 or p < max(self.hidden(), self.O) or (best[0] != self.claimed and best[1] > p):
                self.claimed = None
        if best[0] is not None and best[1] >= 1 - ALPHA:
            self.claimed = best[0]


def run(name, priors, verbose=True):
    scene, frames, expect = SCENES[name]
    objs0 = scene(-1)
    target = next(o for o in objs0 if o['kind'] == 'target')
    size = target['rect'][2] - target['rect'][0]
    tl = TargetLayer(size, **priors)
    tl.start(target, objs0)
    prev = objs0
    kinds = {}
    log = []
    worst_other, target_claim_frames, target_visible_frames, other_claims = 0.0, 0, 0, 0
    for k in range(frames):
        objs = scene(k)
        visible = tl.update(objs, prev)
        for oid, o in visible.items():
            kinds[tl.track_of[oid]] = o['kind']
        p_t = max([m for t, m in tl.T.items() if kinds.get(t) == 'target'], default=0.0)
        p_o = max([m for t, m in tl.T.items() if kinds.get(t) != 'target'], default=0.0)
        worst_other = max(worst_other, p_o)
        claimed_kind = kinds.get(tl.claimed) if tl.claimed else None
        tv = any(o['kind'] == 'target' for o in visible.values())
        target_visible_frames += tv
        target_claim_frames += claimed_kind == 'target'
        other_claims += claimed_kind not in (None, 'target')
        hidden = tl.hidden()
        log.append((k, p_t, p_o, hidden, tl.O, claimed_kind))
        prev = objs
    if verbose:
        print(f'== {name}: {expect}')
        for k, p_t, p_o, hid, O, ck in log:
            if k % 5 == 0 or ck not in (None, 'target') or (log[k - 1][5] != ck if k else False):
                print(f'   f{k:3d}  P(target track) {p_t:.4f}  max P(other track) {p_o:.2e}  hidden {hid:.3f}  O {O:.3f}  claimed: {ck}')
    return dict(worst_other=worst_other, other_claims=other_claims, target_claim=target_claim_frames, target_visible=target_visible_frames)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sweep', action='store_true')
    args = ap.parse_args()
    base = dict(eps_out=0.05, pi_else=1e-3, b_scale=1.0, lookalike_pseudo=0.5)
    if not args.sweep:
        for name in SCENES:
            r = run(name, base)
            print(f'   RESULT {name}: frames claiming a non-target {r["other_claims"]}, max P(non-target) {r["worst_other"]:.2e}, '
                  f'target claimed {r["target_claim"]} of {r["target_visible"]} frames it is visible\n')
        return
    print('sensitivity: each declared prior varied 10x down and up, the others at their default')
    for key, values in [('eps_out', [0.005, 0.05, 0.3]), ('pi_else', [1e-4, 1e-3, 1e-2]), ('lookalike_pseudo', [0.05, 0.5, 5.0])]:
        for v in values:
            pr = dict(base, **{key: v})
            rows = [run(n, pr, verbose=False) for n in SCENES]
            cells = ' | '.join(f'{n}: other {r["other_claims"]} tgt {r["target_claim"]}/{r["target_visible"]}' for n, r in zip(SCENES, rows))
            print(f'{key}={v}: {cells}')


if __name__ == '__main__':
    main()
