"""Moving edges, fifth version: each edge matched in 2-D as a whole (user, 2026-11-10).

v4 matched each outline point along its own normal (a 1-D profile), which assumes the edge runs on unchanged
along itself: false near an edge's end, where the earlier frame along the normal shows whatever lay beyond the
edge then (walker f21: the side face's 9 px bottom edge read 7-10 px along its normal for a true 4-6). v4 then
needed patches: widening for the normal's angle error, each edge's own turn, validity near ends.

Here an edge's cost at a velocity v is the strip just inside it (R_IN px, its own side only; the outline pixel
is mixed and outside is background, user) compared with the earlier frame at x - v, summed over the strip: one
cost grid per edge. A straight edge's strip slid along itself still matches (a flat direction: the aperture
problem, by itself); slid past its end it does not (real information); no normals enter the cost.

Edges: the outline cut at its corners (smoothed outline leaving the raw one by a pixel); length counted corner
to corner, at least MIN_EDGE (user); the corners' neighbours give no velocity (user). An edge whose two halves
need different motions (beyond chance) is split there (user: its pixels move alike), recorded.
Then as v4: three states (moves / stays / cannot tell), first moving edge then the next, conflicts recorded,
shared edges set aside, majority by points, under STILL_PX a frame is still, unfixed directions take no motion,
the uncovered side votes on the edges' motion.
Analysis only; truth only labels the printout.
  python debug/design_039/edge_vel5.py file.npz frame [min_area] [drawing.png]   (ALL=1: every piece)
"""

import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import edge_regions as ER  # noqa: E402
import edge_corner as EC  # noqa: E402
import edge_vel4 as V4  # noqa: E402
import edge_geo as G  # noqa: E402
import copy  # noqa: E402
import motion_evidence as ME  # noqa: E402

R_IN, R_OUT, U, GRID = V4.R_IN, V4.R_OUT, V4.U, V4.GRID
far_floor = V4.far_floor
MIN_EDGE, SMOOTH = V4.MIN_EDGE, V4.SMOOTH
CHI, psearch, bil, densify = V4.CHI, V4.psearch, V4.bil, V4.densify
STILL_PX = float(os.environ.get("STILL_PX", "1.0"))
V4.STILL_PX = STILL_PX  # the uncovered side (v4's) reads it there
SIGMA_K, SCALE_MAX, SCALE_STEP = V4.SIGMA_K, V4.SCALE_MAX, V4.SCALE_STEP
EDGE_TAIL = float(os.environ.get("EDGE_TAIL", "1.0"))
SIGMA_W = float(os.environ.get("SIGMA_W", "0.05"))  # turn per frame (rad), prior; to be measured
W_MAX = 0.2
BSPAN, BSTEP, KMAX = U + 8.0, 0.5, 6  # then's crossings searched along each normal line
AREA_CORR = ME.CORR_LEN * V4.POINT_CORR  # blurred pixels sharing one's evidence (as v4: CORR_LEN across, POINT_CORR along)
# Boundary positions along an edge share their errors over B_CORR points: measured on 580 still floor edges
# (edge_bcalib.py, 2026-11-11: integrated autocorrelation of the residual 3.75 points; v4's POINT_CORR was 2.2).
B_CORR = float(os.environ.get("B_CORR", "3.75"))
# Only the boundary residual's smooth part along the edge counts (offset, tilt, bend: what a shift, a turn and a
# growth of the piece do to it); the rest is the two frames' noise wobbling the crossing (correlated over
# B_CORR points), which a slide along the edge re-pairs and so can always fit better somewhere (plain_crossing
# f35: a straight shadow edge slid 3.5 px along itself for 25 less). Along a straight edge, then, the boundary
# says nothing; its ends and corners do.
B_DEG = int(os.environ.get("B_DEG", "2"))
from statistics import NormalDist  # noqa: E402
# option A (user, 2026-11-12): one pass; shared edges go to whoever the occlusion rule says, else cannot tell
ONE_PASS = os.environ.get("ONE_PASS", "1") == "1"
# edges and corners from the outline's shape (edge_geo); a straight, untextured edge fixes only its normal motion,
# the motion along it comes from its end corners (user, 2026-11-12)
GEO = os.environ.get("GEO", "1") == "1"
NORMAL_ONLY = os.environ.get("NORMAL_ONLY", "1") == "1"
# what an edge tells along itself, continuously from its bend and its strip's texture, instead of straight or not
ALONG_CONT = os.environ.get("ALONG_CONT", "1") == "1"
# corners join an edge's measure only once whose edge it is has been told (user, 2026-11-12)
CORNERS_LATE = os.environ.get("CORNERS_LATE", "1") == "1"
# beyond an edge: the floor or the sky (background) is never in front, and two regions moving alike (stripes of
# one surface) are one thing: the edge is not cut there for the occlusion rule (user, 2026-11-12)
BG_JOIN = os.environ.get("BG_JOIN", "1") == "1"
# a neighbour's motion from its own edges only: its edges shared with a third region pass the occlusion rule first
OWN_NB = os.environ.get("OWN_NB", "1") == "1"
_CAM = {}


# Where a still point can go depends on where it is in the picture, not on the piece it belongs to (far f75: over
# the sky, aligned by the floor's map, the far end of the still segment differs by 11 px between the sky's centre
# and the horizon). Each edge (and each outline point of the 1 px rule) takes the still set at its own place.
STILL_LOCAL = os.environ.get("STILL_LOCAL", "1") == "1"
STRAIGHT_TRIM = os.environ.get("STRAIGHT_TRIM", "1") == "1"
# A still edge's points each move as a still point at their own place and depth; along a straight edge the
# inverse depth is affine (projective geometry), so still is one point of each end's still segment, the motion
# between them linear: a shift, growth and turn, the same freedom the edge's own best fit has (far f75: the sky
# beside a pillar, still within 0.1 of its best shift, called moving by the turn alone, 16.7 better).
STILL_AFFINE = os.environ.get("STILL_AFFINE", "1") == "1"
# with the still set at the edge's own place the still test does not depend on the caller: done once per edge
STILL_MEMO = os.environ.get("STILL_MEMO", "1") == "1"
STILL_GRID = 2  # px: the place rounded to this (the set changes under 0.1 px per px)
_STILL = {"fn": None, "cache": {}}


def set_still(fn, raw=None):
    """fn(u, v) -> the still set (shifts, covs) densified at pixel (u, v), or None; raw(u, v) the same at its
    depth samples (not densified): for this frame."""
    _STILL["fn"] = fn
    _STILL["raw"] = raw
    _STILL["cache"] = {}
    _STILL["rcache"] = {}


def still_raw(p):
    if not STILL_LOCAL or _STILL.get("raw") is None:
        return None
    k = (int(round(p[0] / STILL_GRID)), int(round(p[1] / STILL_GRID)))
    c = _STILL["rcache"]
    if k not in c:
        c[k] = _STILL["raw"](k[0] * float(STILL_GRID), k[1] * float(STILL_GRID))
    return c[k]


def still_at(p, fallback):
    if not STILL_LOCAL or _STILL["fn"] is None:
        return fallback
    k = (int(round(p[0] / STILL_GRID)), int(round(p[1] / STILL_GRID)))
    c = _STILL["cache"]
    if k not in c:
        c[k] = _STILL["fn"](k[0] * float(STILL_GRID), k[1] * float(STILL_GRID))
    return c[k] if c[k] is not None else fallback


def still_far(pts, disp, sp0):
    """Each outline point's distance from its still set (its own place's)."""
    if not STILL_LOCAL or _STILL["fn"] is None:
        return np.min(np.hypot(disp[:, None, 0] - sp0[None, :, 0], disp[:, None, 1] - sp0[None, :, 1]), 1)
    out = np.empty(len(pts))
    for i, (p, d) in enumerate(zip(pts, disp)):
        s = still_at(p, (sp0, None))[0]
        out[i] = np.min(np.hypot(d[0] - s[:, 0], d[1] - s[:, 1]))
    return out


def set_cam(K, ground_normal):
    """The camera and the ground's normal (camera frame) for this frame: the horizon, for the sky."""
    _CAM["Kinv"] = np.linalg.inv(K)
    _CAM["n"] = np.asarray(ground_normal, float)


def above_horizon(m):
    """Every pixel of m sees above the horizon (its ray never meets the ground). Without the camera: unknown."""
    if "Kinv" not in _CAM:
        return False
    h, w = m.shape
    ys, xs = np.nonzero(m)
    r = _CAM["Kinv"] @ np.stack([xs, ys, np.ones(len(xs))])
    val = _CAM["n"] @ r
    s0 = np.sign(_CAM["n"] @ (_CAM["Kinv"] @ np.array([w / 2, h - 1, 1.0])))  # bottom centre: the ground's side
    return bool(len(xs)) and bool(np.all(np.sign(val) != s0))
Z_ALPHA = NormalDist().inv_cdf(1 - ME.ALPHA)  # one-sided normal level at ALPHA (3.09): a ripple's reach


class Edge:
    """One edge: its deep strip (the object's own texture) and its boundary as coverage (user, 2026-11-10).

    Deep strip: pixels BLEED..BLEED+R_IN-1 inside, where the outside no longer bleeds in, compared in colour with
    the earlier frame where the motion says they came from.
    Boundary: across the outline (s = -(BLEED-1)..BLEED-1 along the normal) each pixel's coverage by the object,
    alpha = (c - b).(a - b) / |a - b|^2, a the object's colour (deep inside, now), b the background's in the
    same frame just beyond the bleed. Now's alpha at x against then's at x - d(x), then's computed with then's own
    background, read just outside where the edge then was: the two backgrounds differ once the object has moved
    and are never compared with each other; each only says what is not the object there. Where then's outside
    is the object's own colour (within chance), the edge was not there then: a failed test for that motion
    (a trailing edge under staying). Where a and a background are alike, alpha is unknown and weighs little."""

    def __init__(self, P, N, sn, st, valid, unit, gain, din=None, corners=None, nonly=False, along=None):
        self.unit = unit
        self._corner_setup(sn, st, valid, corners)
        self.st = st.astype(np.float32) * np.asarray(gain, np.float32)
        self.vf = (valid > 0).astype(np.float32)
        self.level = max(unit, 0.1) * ME.chi2_level(ME.ALPHA, 3)
        n_p = len(P)
        deep = np.arange(BLEED, BLEED + R_IN, dtype=float)
        self.D = (P[:, None, :] - deep[None, :, None] * N[:, None, :]).reshape(-1, 2)  # deep strip
        if din is not None:  # every strip pixel BLEED from the whole outline, not only from its own edge
            Di = np.clip(np.round(self.D).astype(int), 0, [din.shape[1] - 1, din.shape[0] - 1])
            keep = din[Di[:, 1], Di[:, 0]] >= BLEED
            self.D = self.D[keep] if keep.sum() >= 2 else self.D
        self.dnow = bil(sn, self.D[:, 0], self.D[:, 1]).reshape(-1, 3)
        ref = np.arange(BLEED, BLEED + 3, dtype=float)
        self.a = bil(sn, *(P[:, None, :] - ref[None, :, None] * N[:, None, :]).reshape(-1, 2).T).reshape(n_p, 3, 3).mean(1)
        self.O = (P[:, None, :] + ref[None, :, None] * N[:, None, :])  # outside references (n, 3, 2)
        bo_now = bil(sn, *self.O.reshape(-1, 2).T).reshape(n_p, 3, 3)
        b = bo_now.mean(1)
        # the outside check can only tell where the outside, now, is not the object's colour: where it is (a
        # low-contrast side, a textured floor), then's outside looking like the object says nothing (calibration,
        # 2026-11-11: 3 of 4 still floor pieces called moving failed that check under staying)
        self.O_ok = ((bo_now - self.a[:, None, :]) ** 2).sum(-1) > self.level  # (n, 3)
        span = np.arange(-(BLEED - 1), BLEED, dtype=float)
        self.T = P[:, None, :] + span[None, :, None] * N[:, None, :]  # boundary samples (n, S, 2)
        cn = bil(sn, *self.T.reshape(-1, 2).T).reshape(n_p, len(span), 3)
        ab = self.a - b
        self.cn2 = (ab**2).sum(-1)  # contrast now
        self.alpha_now = ((cn - b[:, None, :]) * ab[:, None, :]).sum(-1) / np.maximum(self.cn2, 1e-9)[:, None]
        self.P, self.Nrm = P, N
        self._boundary_setup(sn)
        self.px, self.py = self.D[:, 0], self.D[:, 1]  # (the deep strip's pixels, for its centre)
        g = np.arange(-U, U + GRID / 2, GRID)
        self.vx, self.vy = np.meshgrid(g, g)
        sr, cr = self.raw(np.stack([self.vx.ravel(), self.vy.ravel()], 1))
        # each part in its noise, or its misfit if larger (as v4), over the evidence blurred pixels share
        self.sig2 = max(unit, float(np.nanmin(np.where(np.isfinite(sr), sr, np.inf))) / max(len(self.D), 1) / 3.0)
        self.scale = 1.0 / (self.sig2 * AREA_CORR)
        self.cscale = 1.0 / AREA_CORR  # failed tests, blurred pixels sharing evidence
        tot = sr * self.scale + cr * self.cscale
        self.S = np.where(np.isfinite(tot), tot, 1e9).reshape(self.vx.shape)
        self.n = n_p
        self.flat = None
        self.nonly = None
        self.along = None
        if along is not None:
            self._along_setup(sr, cr, *along)
        elif nonly:
            self._nonly_setup()
        elif os.environ.get("FLAT_ALONG", "0") == "1":
            self._flat_setup()

    def _along_setup(self, sr, cr, fg, ft):
        """How much it tells along itself, continuously (user, 2026-11-13): fg the real share of its bend (its
        boundary's say along it), ft the texture share of its strip's variation along it (its strip's say). At
        each motion across it, the least along it (tau*) is where each part is read; the part's change along it
        counts by its share: 0 (straight, no texture) is the across-only edge, 1 the full 2-D match. The end
        corners are read at the true motion."""
        fg, ft = float(fg), float(ft)
        if fg >= 1.0 and ft >= 1.0:
            return
        g = np.stack([self.vx.ravel(), self.vy.ravel()], 1)
        cc = self._corners(g, None, None) * AREA_CORR
        Ss = np.minimum(np.where(np.isfinite(sr), sr * self.scale, 1e9), 1e9)
        Sb = np.minimum(np.where(np.isfinite(cr), (cr - cc) * self.cscale, 1e9), 1e9)
        Sc = cc * self.cscale
        if len(self.P) < 2:
            return
        t = np.linalg.svd(self.P - self.P.mean(0), full_matrices=False)[2][0]
        nn = np.array([-t[1], t[0]])
        us = np.arange(-U, U + 0.25, 0.5)
        taus = np.arange(-2 * U, 2 * U + 0.25, 0.5)
        Pg = us[:, None, None] * nn[None, None] + taus[None, :, None] * t[None, None]
        mx = ((Pg[..., 0] + U) / GRID).astype(np.float32)
        my = ((Pg[..., 1] + U) / GRID).astype(np.float32)
        Snc = np.minimum(Ss + Sb, 1e9).reshape(self.vx.shape).astype(np.float32)
        prof = cv2.remap(Snc, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=1e9).astype(float)
        tstar = taus[np.argmin(prof, 1)]
        self.nonly = (t, nn, us, tstar)
        self.along = (fg, ft)
        ug = g @ nn
        Pr = ug[:, None] * nn[None] + np.interp(ug, us, tstar)[:, None] * t[None]
        rx = ((Pr[:, 0] + U) / GRID).astype(np.float32)[None]
        ry = ((Pr[:, 1] + U) / GRID).astype(np.float32)[None]

        def at(Sx):
            return cv2.remap(Sx.reshape(self.vx.shape).astype(np.float32), rx, ry, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=1e9)[0].astype(float)

        As, Ab = at(Ss), at(Sb)
        tot = As + ft * (Ss - As) + Ab + fg * (Sb - Ab) + Sc
        self.S = np.minimum(np.where(np.isfinite(tot), tot, 1e9), 1e9).reshape(self.vx.shape)

    def _nonly_setup(self):
        """A straight edge whose strip has no texture along it: its strip and boundary fix only the motion across
        it (slid along itself it meets the same colours; the cost there only ripples with the frames' noise
        re-paired, slab f125: least by chance at -29 of a flat -40..-8). At each motion across it, the strip and
        boundary are read at their least along it; the end corners are read at the true motion (user)."""
        g = np.stack([self.vx.ravel(), self.vy.ravel()], 1)
        cc = self._corners(g, None, None) * AREA_CORR * self.cscale
        Snc = np.minimum(self.S.ravel() - cc, 1e9).reshape(self.vx.shape).astype(np.float32)
        if len(self.P) < 2:
            return
        t = np.linalg.svd(self.P - self.P.mean(0), full_matrices=False)[2][0]
        nn = np.array([-t[1], t[0]])
        us = np.arange(-U, U + 0.25, 0.5)
        taus = np.arange(-2 * U, 2 * U + 0.25, 0.5)
        Pg = us[:, None, None] * nn[None, None] + taus[None, :, None] * t[None, None]
        mx = ((Pg[..., 0] + U) / GRID).astype(np.float32)
        my = ((Pg[..., 1] + U) / GRID).astype(np.float32)
        prof = cv2.remap(Snc, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=1e9).astype(float)
        tstar = taus[np.argmin(prof, 1)]
        self.nonly = (t, nn, us, tstar)
        ug = g @ nn
        Pr = ug[:, None] * nn[None] + np.interp(ug, us, tstar)[:, None] * t[None]
        ref = cv2.remap(Snc, ((Pr[:, 0] + U) / GRID).astype(np.float32)[None], ((Pr[:, 1] + U) / GRID).astype(np.float32)[None], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=1e9)[0].astype(float)
        self.S = np.minimum(ref + cc, 1e9).reshape(self.vx.shape)

    def without(self, drop):
        """The same edge without the end corners at drop (points): those are not this piece's own (the edge
        beyond them belongs to the piece in front)."""
        if not len(self.Cp) or not len(drop):
            return self
        D = np.asarray(drop, float)
        keep = np.array([np.min(np.hypot(*(D - c).T)) > 0.5 for c in self.Cp0])
        if keep.all():
            return self
        e = copy.copy(self)
        e._still_memo = None
        g = np.stack([self.vx.ravel(), self.vy.ravel()], 1)
        old = self._corners(g, None, None) * AREA_CORR * self.cscale
        e.Cp, e.Cx, e.CAi, e.Cp0 = self.Cp[keep], self.Cx[keep], self.CAi[keep], self.Cp0[keep]
        new = e._corners(g, None, None) * AREA_CORR * e.cscale
        e.S = np.minimum(self.S.ravel() - old + new, 1e9).reshape(self.vx.shape)
        return e

    def _flat_setup(self):
        """Along a straight edge only its normal motion is measured (user, 2026-11-12): slid along itself the strip
        meets the same colour, and the cost only ripples with the two frames' noise re-paired (slab f125: a plain
        face's top edge flat from -40 to -8 px within 46..64, its least by chance at -29). The motion along it comes
        from its end corners. So: the cost (corners left out) along the edge's direction, least over +-1 px across;
        the stretch about its least within the ripple (the stretch's own robust spread, at ALPHA, at least CHI(1))
        is a plateau; wider than 2 BLEED (re-paired pixels, not one blurred dip) the cost there does not depend on
        the position along the edge: read at the plateau's least. Its walls (the strip leaving the object) stay.
        A lone dip beyond the ripple (texture) is kept as it is."""
        g = np.stack([self.vx.ravel(), self.vy.ravel()], 1)
        cc = self._corners(g, None, None) * AREA_CORR * self.cscale
        Snc = np.minimum(self.S.ravel() - cc, 1e9).reshape(self.vx.shape).astype(np.float32)
        d0 = self.P - self.P.mean(0)
        if len(self.P) < 2:
            return
        t = np.linalg.svd(d0, full_matrices=False)[2][0]
        nn = np.array([-t[1], t[0]])
        j = np.unravel_index(int(np.argmin(Snc)), Snc.shape)
        eta0 = self.vx[j] * nn[0] + self.vy[j] * nn[1]
        taus = np.arange(-2 * U, 2 * U + 0.5, 1.0)

        def samp(P2):
            mx = ((P2[:, 0] + U) / GRID).astype(np.float32)[None]
            my = ((P2[:, 1] + U) / GRID).astype(np.float32)[None]
            return cv2.remap(Snc, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=1e9)[0].astype(float)

        prof = np.min([samp((eta0 + de) * nn[None] + taus[:, None] * t[None]) for de in (-1.0, -0.5, 0.0, 0.5, 1.0)], 0)
        k = int(np.argmin(prof))
        pmin = prof[k]
        T = CHI(1)
        for _ in range(6):
            lo, hi = k, k
            while lo > 0 and prof[lo - 1] <= pmin + T:
                lo -= 1
            while hi < len(prof) - 1 and prof[hi + 1] <= pmin + T:
                hi += 1
            vals = prof[lo:hi + 1]
            sd = 1.4826 * float(np.median(np.abs(vals - np.median(vals))))
            T2 = max(CHI(1), Z_ALPHA * sd)
            if abs(T2 - T) < 1e-6:
                break
            T = T2
        self.flat_info = (taus[lo], taus[hi], T)
        if hi - lo <= 2 * BLEED:
            return
        self.flat = (t, nn, taus[lo], taus[hi], taus[k])
        tau_g = g @ t
        inside = (tau_g >= taus[lo]) & (tau_g <= taus[hi])
        ref = samp((g @ nn)[:, None] * nn[None] + taus[k] * t[None])
        self.S = np.where(inside, np.minimum(ref + cc, 1e9), self.S.ravel()).reshape(self.vx.shape)

    def _flat_map(self, V, KW=None, c0=None):
        """Motions on a plateau moved along the edge to the plateau's least (centre motion decides)."""
        t, nn, a, b, tk = self.flat
        vc = V
        if KW is not None:
            r = self.P.mean(0) - c0
            vc = V + KW[:, 0:1] * r[None] + KW[:, 1:2] * np.array([-r[1], r[0]])[None]
        tau = vc @ t
        inside = (tau >= a) & (tau <= b)
        return np.where(inside[:, None], V + ((tk - tau) * inside)[:, None] * t[None], V), inside

    def _nonly_map(self, V, KW=None, c0=None):
        """Motions moved along the edge to where, at their motion across it, its strip and boundary fit best."""
        t, nn, us, tstar = self.nonly
        vc = V
        if KW is not None:
            r = self.P.mean(0) - c0
            vc = V + KW[:, 0:1] * r[None] + KW[:, 1:2] * np.array([-r[1], r[0]])[None]
        ts = np.interp(vc @ nn, us, tstar)
        return V + (ts - vc @ t)[:, None] * t[None], np.ones(len(V), bool)

    def _flat_cost(self, V, KW=None, c0=None):
        if self.along is not None:
            fg, ft = self.along
            Vm, _ = self._nonly_map(V, KW, c0)
            sr0, cr0 = self.raw(Vm, KW, c0)
            c1 = self._corners(V, KW, c0) * AREA_CORR
            b0 = cr0 - self._corners(Vm, KW, c0) * AREA_CORR
            if fg > 0 or ft > 0:
                sr1, cr1 = self.raw(V, KW, c0)
                b1 = cr1 - c1
                with np.errstate(invalid="ignore"):
                    sr = sr0 if ft == 0 else np.where(np.isfinite(sr0) & np.isfinite(sr1), sr0 + ft * (sr1 - sr0), np.inf)
                    b = b0 if fg == 0 else np.where(np.isfinite(b0) & np.isfinite(b1), b0 + fg * (b1 - b0), np.inf)
            else:
                sr, b = sr0, b0
            return sr, b + c1
        Vm, inside = (self._nonly_map if self.nonly is not None else self._flat_map)(V, KW, c0)
        sr, cr = self.raw(Vm, KW, c0)
        if inside.any() and len(self.Cp):
            cr = cr + np.where(inside, (self._corners(V, KW, c0) - self._corners(Vm, KW, c0)) * AREA_CORR, 0.0)
        return sr, cr

    def _corner_setup(self, sn, st, valid, corners):
        """The corners at the edge's ends (user, 2026-11-11: a straight edge fixes only its normal motion; its end
        corners, where the perpendicular edges meet it, fix the other way too): each one's Foerstner point now,
        kept where its window is wholly seen."""
        self.Cp = np.zeros((0, 2))
        self.Cp0 = np.zeros((0, 2))
        if corners is None or not len(corners):
            return
        Mn, self.Mt, self.vwin = EC.frame_maps(sn, st, valid)
        c = np.asarray(corners, float)
        h, w = self.vwin.shape
        ci = np.clip(np.round(c).astype(int), 0, [w - 1, h - 1])
        c = c[self.vwin[ci[:, 1], ci[:, 0]]]
        if not len(c):
            return
        self.Cp = c
        self.Cp0 = c.copy()
        self.Cx, An = EC.read(Mn, c)
        self.CAi = np.linalg.pinv(An)

    def _corners(self, Vb, KWb, c0):
        """Chi of the end corners at motions Vb: now's point moved back against then's point read where the motion
        says it was; beyond CHI(2) (or its window not wholly seen then): one failed test."""
        if not len(self.Cp):
            return np.zeros(len(Vb))
        d = self._disp(self.Cp, Vb, KWb, c0)  # (M, c, 2)
        q = (self.Cp[None] - d).reshape(-1, 2)
        xt, At = EC.read(self.Mt, q)
        h, w = self.vwin.shape
        qi = np.clip(np.round(q).astype(int), 0, [w - 1, h - 1])
        seen = self.vwin[qi[:, 1], qi[:, 0]].reshape(len(Vb), -1)
        r = (self.Cx[None] - d) - xt.reshape(len(Vb), -1, 2)
        C = EC.C_NOISE * self.unit * (self.CAi[None] + np.linalg.pinv(At).reshape(len(Vb), -1, 2, 2)) + EC.C_SYS**2 * np.eye(2)
        # a window with next to no gradient: endless error, no information (not a numerical failure)
        C = np.where(np.isfinite(C), C, 1e12)
        w_, E_ = np.linalg.eigh(np.clip(C, -1e12, 1e12))
        Ci = np.einsum("...ik,...k,...jk->...ij", E_, 1.0 / np.maximum(w_, EC.C_SYS**2), E_)
        chi = np.einsum("mci,mcij,mcj->mc", r, Ci, r)
        chi = np.where(seen & np.isfinite(chi), np.minimum(chi, CHI(2)), CHI(2))
        return chi.sum(1)

    def _crossings(self, img, starts, N):
        """Along lines starts + s N (s from -BSPAN to +BSPAN, step BSTEP): where, going outward, the colour stops
        being the object's (distance to a above chance), sub-pixel, and each one's position error from the
        noise and the profile's steepness there. starts (L, n, 2) -> (L, n, KMAX) positions and variances."""
        L, n_p = starts.shape[:2]
        ss = np.arange(-BSPAN, BSPAN + BSTEP / 2, BSTEP)
        X = starts[:, :, None, :] + ss[None, None, :, None] * N[None, :, None, :]
        c = bil(img, X[..., 0].ravel(), X[..., 1].ravel()).reshape(L, n_p, len(ss), 3)
        d2 = ((c - self.a[None, :, None, :]) ** 2).sum(-1)
        d = np.sqrt(d2)
        lvl = np.sqrt(self.level)
        inside = d <= lvl
        cross = inside[..., :-1] & ~inside[..., 1:]  # (L, n, S-1)
        pos = np.full((L, n_p, KMAX), np.nan)
        var = np.full((L, n_p, KMAX), np.nan)
        li, ni, si = np.nonzero(cross)
        if len(li):
            d0, d1 = d[li, ni, si], d[li, ni, si + 1]
            frac = (lvl - d0) / np.maximum(d1 - d0, 1e-9)
            sp = ss[si] + frac * BSTEP
            slope = np.maximum((d1 - d0) / BSTEP, 1e-6)
            vv = self.unit / slope**2  # the colour's noise (unit, summed over channels) over the steepness
            order = np.lexsort((sp, ni, li))
            li, ni, sp, vv = li[order], ni[order], sp[order], vv[order]
            key = li * n_p + ni
            first = np.r_[True, key[1:] != key[:-1]]
            rank = np.arange(len(key)) - np.maximum.accumulate(np.where(first, np.arange(len(key)), 0))
            keep = rank < KMAX
            pos[li[keep], ni[keep], rank[keep]] = sp[keep]
            var[li[keep], ni[keep], rank[keep]] = vv[keep]
        return pos, var

    def _boundary_setup(self, sn):
        """The boundary now (the crossing nearest the outline), and then's crossings along each point's normal
        line for every whole-pixel slide tau along the edge."""
        P, N = self.P, self.Nrm
        Tg = np.stack([-N[:, 1], N[:, 0]], 1)
        pn, vn = self._crossings(sn, P[None], N)
        k = np.nanargmin(np.where(np.isfinite(pn[0]), np.abs(pn[0]), np.inf), 1)
        self.s_now = pn[0][np.arange(len(P)), k]
        self.v_now = vn[0][np.arange(len(P)), k]
        self.b_ok = np.isfinite(self.s_now) & (np.abs(np.nan_to_num(self.s_now, nan=99)) <= BLEED)
        self.taus = np.arange(-U, U + 0.5, 1.0)
        starts = P[None] - self.taus[:, None, None] * Tg[None]
        self.then_pos, self.then_var = self._crossings(self.st, starts, N)  # (T, n, KMAX), on the gain-corrected then
        self.Tg = Tg
        # the polynomial basis along the edge (its points' position along its main direction, in [-1, 1])
        d0 = P - P.mean(0)
        ax = np.linalg.svd(d0, full_matrices=False)[2][0] if len(P) > 1 else np.array([1.0, 0.0])
        tt = d0 @ ax
        tt = tt / max(np.abs(tt).max(), 1e-9)
        self.Bpoly = np.stack([tt**j for j in range(min(B_DEG, max(len(P) - 2, 0)) + 1)], 1)

    def _boundary(self, Vb, KWb, c0):
        """Chi of the boundary positions at motions Vb: each point's crossing then, on the normal line through
        where the motion puts it, nearest where the boundary should be; none within reach: a failed test."""
        d = self._disp(self.P, Vb, KWb, c0)  # (M, n, 2)
        u = (d * self.Nrm[None]).sum(-1)
        tau = (d * self.Tg[None]).sum(-1)
        ti = np.clip(np.round(tau - self.taus[0]).astype(int), 0, len(self.taus) - 1)
        cand = self.then_pos[ti, np.arange(len(self.P))[None, :]]  # (M, n, KMAX)
        cvar = self.then_var[ti, np.arange(len(self.P))[None, :]]
        target = self.s_now[None, :] - u + (tau - self.taus[ti])  * 0.0
        var = cvar + self.v_now[None, :, None]
        r2 = (cand - target[..., None]) ** 2 / var
        r2 = np.where(np.isfinite(r2), r2, np.inf)
        k = np.argmin(r2, -1)
        r2b = np.take_along_axis(r2, k[..., None], -1)[..., 0]
        dl = np.take_along_axis(cand - target[..., None], k[..., None], -1)[..., 0]
        vb = np.take_along_axis(var, k[..., None], -1)[..., 0]
        inl = (r2b < CHI(1)) & (np.abs(tau) <= U) & self.b_ok[None]  # beyond: no crossing near, a failed test
        fails = (~inl & self.b_ok[None]).sum(1) * CHI(1)
        # weighted fit of the inliers' residual by a polynomial along the edge; its fitted part is the cost
        Wt = np.where(inl, 1.0 / np.where(inl, vb, 1.0), 0.0)  # (M, n)
        dl = np.where(inl, dl, 0.0)
        Bm = self.Bpoly  # (n, p)
        A = np.einsum("mn,ni,nj->mij", Wt, Bm, Bm) + 1e-9 * np.eye(Bm.shape[1])[None]
        rhs = np.einsum("mn,ni,mn->mi", Wt, Bm, dl)
        c = np.linalg.solve(A, rhs[..., None])[..., 0]
        smooth = np.einsum("mi,mi->m", c, rhs)  # fitted part's chi: c' A c = c' rhs
        return (smooth + fails) / B_CORR

    @staticmethod
    def _disp(X, Vb, KWb, c0):
        """Displacement (M, n, 2) of positions X (n, 2) under translations Vb (M, 2), with growth and turn KWb."""
        d = np.repeat(Vb[:, None, :], len(X), 1)
        if KWb is not None:
            r = X - c0
            d = d + KWb[:, 0:1, None] * r[None] + KWb[:, 1:2, None] * np.stack([-r[:, 1], r[:, 0]], 1)[None]
        return d

    def _then(self, X, Vb, KWb, c0):
        q = X[None] - self._disp(X, Vb, KWb, c0)
        qx, qy = q[..., 0].ravel(), q[..., 1].ravel()
        ok = bil(self.vf, qx, qy).reshape(len(Vb), len(X)) > 0.999
        hide = getattr(self, "hide", None)
        if hide is not None:  # where a piece in front was then: not seen, not compared (user, 2026-11-12)
            ok = ok & ~hide(qx, qy).reshape(len(Vb), len(X))
        return bil(self.st, qx, qy).reshape(len(Vb), len(X), 3), ok

    def rehide(self, hide):
        """The same edge measured again with the pixels a piece in front covered then left out."""
        e = copy.copy(self)
        e._still_memo = None
        e.hide = hide
        g = np.stack([self.vx.ravel(), self.vy.ravel()], 1)
        sr, cr = e.raw(g)
        tot = sr * e.scale + cr * e.cscale
        e.S = np.where(np.isfinite(tot), tot, 1e9).reshape(self.vx.shape)
        e.flat = None
        e.nonly = None
        e.along = None
        if getattr(self, "along", None) is not None:
            e._along_setup(sr, cr, *self.along)
        elif self.nonly is not None:
            e._nonly_setup()
        return e

    def raw(self, V, KW=None, c0=None):
        """Deep strip's summed squared colour residual, and the boundary's coverage chi (with failed tests), at
        motions V (M, 2), or with KW (M, 2) = (k, w): x moves by v + k (x - c0) + w J (x - c0). Where under half
        of what is read then was seen: not testable (inf)."""
        out_s, out_c = np.empty(len(V)), np.empty(len(V))
        n_p, n_s = self.T.shape[:2]
        Tf, Of = self.T.reshape(-1, 2), self.O.reshape(-1, 2)
        for j0 in range(0, len(V), 128):
            Vb = V[j0 : j0 + 128]
            KWb = None if KW is None else KW[j0 : j0 + 128]
            th, ok = self._then(self.D, Vb, KWb, c0)
            r = (((self.dnow[None] - th) ** 2).sum(-1) * ok).sum(1)
            fs = ok.mean(1)
            out_s[j0 : j0 + 128] = np.where(fs >= 0.5, r / np.maximum(fs, 1e-9), np.inf)
            # outside, beyond the bleed: not paired with anything (user, 2026-11-10: the background there is
            # another one once the object has moved); only checked: where the motion says the edge then was, the
            # earlier frame just outside it must not be the object's colour. Each such pixel: a failed test.
            bo, okb = self._then(Of, Vb, KWb, c0)
            bo = bo.reshape(len(Vb), n_p, 3, 3)
            okb = okb.reshape(len(Vb), n_p, 3)
            is_obj = (((bo - self.a[None, :, None, :]) ** 2).sum(-1) <= self.level) & okb & self.O_ok[None]  # (M, n, 3)
            out_c[j0 : j0 + 128] = CHI(1) * is_obj.sum((1, 2)) + (self._boundary(Vb, KWb, c0) + self._corners(Vb, KWb, c0)) * AREA_CORR
        return out_s, out_c

    def exact(self, V, **_):
        V = np.atleast_2d(np.asarray(V, float))
        sr, cr = self.raw(V) if self.flat is None and self.nonly is None else self._flat_cost(V)
        c = sr * self.scale + cr * self.cscale
        return np.where(np.isfinite(c), c, 1e9)

    def exact_sim(self, X, c0):
        """Cost at X (M, 4) = (vx, vy, k, w) about c0."""
        X = np.atleast_2d(np.asarray(X, float))
        sr, cr = self.raw(X[:, :2], X[:, 2:4], c0) if self.flat is None and self.nonly is None else self._flat_cost(X[:, :2], X[:, 2:4], c0)
        c = sr * self.scale + cr * self.cscale
        return np.where(np.isfinite(c), c, 1e9)

    def best(self, S=None):
        """Its own least cost: translation on the grid and refined, then with its own growth and turn about its
        centre (priors SIGMA_K, SIGMA_W): a face that narrows or turns moves its ends apart (walker f24: the
        top edge's ends moved 12 and 8 px), which no one translation matches."""
        S = self.S if S is None else S
        j = np.unravel_index(int(np.argmin(S)), S.shape)
        v, c = psearch(self.exact, np.array([self.vx[j], self.vy[j]], float))
        self.c0 = np.array([self.px.mean(), self.py.mean()])
        f = lambda X: self.exact_sim(X, self.c0) + (X[:, 2] / SIGMA_K) ** 2 + (X[:, 3] / SIGMA_W) ** 2  # noqa: E731
        x, c4 = psearch(f, np.r_[v, 0.0, 0.0], scale=[1, 1, 0.02, 0.02], lo=[-U, -U, -SCALE_MAX, -W_MAX], hi=[U, U, SCALE_MAX, W_MAX])
        self.kw = x[2:]
        return x[:2], c4, np.diag(self.hessian(x[:2]))

    def hessian(self, v):
        h = 0.05
        o = np.array([[0, 0], [h, 0], [-h, 0], [0, h], [0, -h], [h, h], [h, -h], [-h, h], [-h, -h]])
        c = self.exact(v + o)
        sxy = (c[5] - c[6] - c[7] + c[8]) / (4 * h**2)
        A = 0.5 * np.array([[(c[1] - 2 * c[0] + c[2]) / h**2, sxy], [sxy, (c[3] - 2 * c[0] + c[4]) / h**2]])
        w_, E = np.linalg.eigh(A)
        return (E * np.maximum(w_, 0)) @ E.T

    def still_gap(self, still_pts, still_covs, smin, **_):
        """Staying: any motion within STILL_PX of a still shift, the camera step's error on top (offset w costs
        w'^T cov^-1 w', w' = w shrunk by STILL_PX); the least cost found on a 0.25 px sample, refined."""
        V, P, SI = [], [], []
        fb = (still_pts, still_covs)
        loc = still_at(self.P.mean(0), fb)
        memo = STILL_MEMO and loc is not fb
        if memo and getattr(self, "_still_memo", None) is not None:
            self.still_cost, self.still_best = self._still_memo
            return self.still_cost - smin
        still_pts, still_covs = loc
        sp, sc = still_pts[::2], still_covs[::2]
        for si, (s, c) in enumerate(zip(sp, sc)):
            w_, _ = np.linalg.eigh(c)
            r = STILL_PX + 3 * np.sqrt(max(w_.max(), 0))
            g = np.arange(-r, r + 0.125, 0.25)
            o = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
            o = o[np.hypot(o[:, 0], o[:, 1]) <= r + 1e-9]
            V.append(s + o)
            P.append(self._pen(o, c))
            SI.append(np.full(len(o), si))
        V, P, SI = np.concatenate(V), np.concatenate(P), np.concatenate(SI)
        q = self.exact(V) + P
        k = int(np.argmin(q))
        s0, c0 = sp[SI[k]], sc[SI[k]]
        w, fq = psearch(lambda W: self.exact(s0 + W) + self._pen(W, c0), V[k] - s0, step=0.125, tol=0.005, lo=[-2 * U] * 2, hi=[2 * U] * 2)
        self.still_best = s0 + w if fq < q[k] else V[k]
        self.still_cost = min(fq, float(q[k]))
        if STILL_AFFINE:
            fa, va = self._still_two_ends()
            if fa is not None and fa < self.still_cost:
                self.still_cost, self.still_best = fa, va
        if memo:
            self._still_memo = (self.still_cost, self.still_best)
        return self.still_cost - smin

    def _still_two_ends(self):
        """Still, each end at its own depth: (cost, shift at the centre), or (None, None)."""
        P = self.P
        if len(P) < 2:
            return None, None
        c = P.mean(0)
        t = np.linalg.svd(P - c, full_matrices=False)[2][0]
        sp_ = (P - c) @ t
        p1, p2 = c + sp_.min() * t, c + sp_.max() * t
        A, B = still_raw(p1), still_raw(p2)
        if A is None or B is None:
            return None, None
        (S1, C1), (S2, C2) = A, B
        r = p2 - p1
        L2 = float(r @ r)
        if L2 < 1.0:
            return None, None
        Jr = np.array([-r[1], r[0]])
        lam = float((c - p1) @ r) / L2
        idx = np.arange(len(S1), dtype=float)

        def field(s1, s2):
            a = np.stack([np.interp(s1, idx, S1[:, 0]), np.interp(s1, idx, S1[:, 1])], 1)
            b = np.stack([np.interp(s2, idx, S2[:, 0]), np.interp(s2, idx, S2[:, 1])], 1)
            d = b - a
            return a + lam * d, d @ r / L2, d @ Jr / L2

        g1, g2 = np.meshgrid(idx, idx, indexing="ij")
        g1, g2 = g1.ravel(), g2.ravel()
        v, k_, w_ = field(g1, g2)
        q0 = self.exact_sim(np.column_stack([v, k_, w_]), c)
        j = int(np.argmin(q0))
        cov = 0.5 * (C1[int(g1[j])] + C2[int(g2[j])])

        def f(X):
            vv, kk, ww = field(X[:, 0], X[:, 1])
            return self.exact_sim(np.column_stack([vv + X[:, 2:4], kk, ww]), c) + self._pen(X[:, 2:4], cov)

        n1 = len(idx) - 1
        x, fx = psearch(f, np.array([g1[j], g2[j], 0.0, 0.0]), step=0.5, scale=[2, 2, 0.5, 0.5], tol=0.01, lo=[0, 0, -2 * U, -2 * U], hi=[n1, n1, 2 * U, 2 * U])
        vv, _, _ = field(x[0:1], x[1:2])
        return float(fx), vv[0] + x[2:4]

    @staticmethod
    def _pen(W, c):
        nw = np.hypot(W[:, 0], W[:, 1])
        sh = W * (np.maximum(nw - STILL_PX, 0) / np.maximum(nw, 1e-9))[:, None]
        return np.einsum("mi,ij,mj->m", sh, np.linalg.pinv(c), sh)

    def beyond_still(self, still_pts):
        """The least cost of a motion more than STILL_PX from every still shift."""
        sp = still_at(self.P.mean(0), still_pts)[0]
        d = np.min(np.hypot(self.vx[..., None] - sp[:, 0], self.vy[..., None] - sp[:, 1]), -1)
        S = np.where(d > STILL_PX + GRID, self.S, np.inf)
        if not np.isfinite(S).any():
            return None, np.inf
        j = np.unravel_index(int(np.argmin(S)), S.shape)

        def f(X):
            dd = np.min(np.hypot(X[:, None, 0] - sp[None, :, 0], X[:, None, 1] - sp[None, :, 1]), 1)
            return np.where(dd > STILL_PX, self.exact(X), np.inf)

        return psearch(f, np.array([self.vx[j], self.vy[j]], float))


# The strip starts where the outside no longer bleeds in: the frames' 5x5 Gaussian (sigma 1.1 px) reaches 3
# sigma, plus half a pixel for where the outline lies (walker f24: a plain red face's bottom and top strips at
# 1..3 px carried the still background's pattern and said the face stayed). Its width stays R_IN.
BLEED = int(os.environ.get("BLEED", str(int(np.ceil(3 * 1.1 + 0.5)))))


def strip(pts, nrm, idx):
    """The inside strip of outline points idx: BLEED..BLEED+R_IN-1 px in from each, against its outward normal."""
    offs = np.arange(BLEED, BLEED + R_IN, dtype=float)
    P = pts[idx][:, None, :] - offs[None, :, None] * nrm[idx][:, None, :]
    return P[..., 0].ravel(), P[..., 1].ravel()


def segments(n_pts, cut, zone):
    """The outline cut at corners: each corner's apex (the point the smoothed outline cuts most, within a run of
    corner points) ends one side and starts the next. Returns (start, end) index pairs, end inclusive, in
    contour order (wrapping); a contour without corners is one segment."""
    corner = cut >= V4.CORNER_CUT
    if not corner.any():
        return [(0, n_pts - 1)]
    apex = []
    i = 0
    seen = np.zeros(n_pts, bool)
    for i in range(n_pts):
        if corner[i] and not seen[i]:
            j = i
            group = []
            while corner[j % n_pts] and not seen[j % n_pts]:
                seen[j % n_pts] = True
                group.append(j % n_pts)
                j += 1
            k = i - 1  # a group wrapping round the start
            while corner[k % n_pts] and not seen[k % n_pts]:
                seen[k % n_pts] = True
                group.insert(0, k % n_pts)
                k -= 1
            apex.append(group[int(np.argmax(cut[group]))])
    apex = sorted(apex)
    segs = []
    for a, b in zip(apex, apex[1:] + [apex[0] + n_pts]):
        segs.append((a, b))
    return segs


def build_edges(m, sn, st, valid, unit, gain, h, w, verbose=False, lab=None, floor=None):
    """The piece's edges: (edge, centre, length, outline indices used, points) per side, split where its two
    halves need different motions."""
    out, splits = [], []
    din = cv2.distanceTransform(np.pad(m.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]  # inside: distance to the outline
    for ci, (pts, nr, clear, sig_t, reach) in enumerate(V4.outline(m, V4.tensor(sn))):
        n_pts = len(pts)
        inb = (pts[:, 0] > U + R_IN + 2) & (pts[:, 0] < w - U - R_IN - 3) & (pts[:, 1] > U + R_IN + 2) & (pts[:, 1] < h - U - R_IN - 3)
        use = clear & inb  # a corner's neighbours give no velocity (user); nor do points whose search leaves the picture
        straight_of = None
        if GEO:
            # corners from the shape alone (edge_geo); the region beyond plays no part (user, 2026-11-12)
            sb, var = G.boundary_now(sn, pts, nr, unit, BLEED, mask=m)
            Q = pts + np.nan_to_num(sb)[:, None] * nr
            cs = G.corners(Q, var)
            if len(cs) >= 2:
                segs = [(a, b if b > a else b + n_pts) for a, b in zip(cs, cs[1:] + [cs[0]])]
            else:
                segs = [(0, n_pts - 1)]
            near = np.zeros(n_pts, bool)
            for c_ in cs:
                near[np.arange(c_ - SMOOTH, c_ + SMOOTH + 1) % n_pts] = True
            use = ~near & inb
            apex = set(cs) if os.environ.get("CORNERS", "1") == "1" else set()
            straight_of = {}
            for a, b in segs:
                ii = np.arange(a, b + 1) % n_pts
                if STRAIGHT_TRIM:
                    # straight: the points that measure it (those clear of its corners), as for its velocity; at a
                    # corner the crossing along the normal finds the other side (far f105: -10 sd at the apex)
                    ii = ii[~near[ii]]
                straight_of[(a, b)] = G.passes(Q[ii], var[ii], 1) is True
        else:
            segs = segments(n_pts, reach[:, 3], reach[:, 4] > 0)
            apex = {a % n_pts for a, _ in segs} if len(segs) > 1 and os.environ.get("CORNERS", "1") == "1" else set()
        if lab is not None and not GEO:
            # only the piece's own corners (user): beyond both of its sides the same region. Where the outside
            # changes at the apex (background on one side, another piece on the other) it is a junction, whose
            # point the other piece's motion pulls (walker f24: the front's corners on the side face's edge)
            def outside(i0, i1):
                ii = np.arange(i0, i1) % n_pts
                qq = np.round(pts[ii] + (R_OUT + 2) * nr[ii]).astype(int)
                ol = lab[np.clip(qq[:, 1], 0, h - 1), np.clip(qq[:, 0], 0, w - 1)]
                v_, c_ = np.unique(ol, return_counts=True)
                return int(v_[np.argmax(c_)])
            apex = {a for a in apex if outside(a - SMOOTH - 3, a - SMOOTH) == outside(a + SMOOTH + 1, a + SMOOTH + 4)}
        ends = lambda sg: [pts[i] for i in (sg[0], sg[-1]) if i in apex]  # noqa: E731
        if GEO:
            # whose edge it is can differ along it (the region beyond changes): cut there for the occlusion rule
            # only; those cut points are not corners (ends() takes only the shape's corners)
            todo = []
            for a, b in segs:
                ii = np.arange(a, b + 1) % n_pts
                qq = np.round(pts[ii] + (R_OUT + 2) * nr[ii]).astype(int)
                ol = lab[np.clip(qq[:, 1], 0, h - 1), np.clip(qq[:, 0], 0, w - 1)] if lab is not None else np.zeros(len(ii), int)
                runs, r0 = [], 0
                for k in range(1, len(ii) + 1):
                    if k == len(ii) or ol[k] != ol[r0]:
                        runs.append([r0, k])
                        r0 = k
                merged = []
                for r in runs:  # a stretch under MIN_EDGE beside another region: part of its neighbour
                    if merged and (r[1] - r[0] < MIN_EDGE or merged[-1][1] - merged[-1][0] < MIN_EDGE):
                        merged[-1][1] = r[1]
                    else:
                        merged.append(r)
                for r0, r1 in merged:
                    todo.append((ii[r0:r1], straight_of[(a, b)], (ci, a, b)))
        else:
            todo = [(np.arange(a, b + 1) % n_pts, False, (ci, a, b)) for a, b in segs]
        while todo:
            seg, straight, segk = todo.pop()
            length = len(seg)  # corner to corner (user: at least MIN_EDGE)
            idx = seg[use[seg]]
            if length < MIN_EDGE or len(idx) < 2:
                continue
            if ALONG_CONT and GEO:
                nonly = False

                def along_of(ii):
                    return (G.curvature_fraction(Q[ii], var[ii]), G.texture_fraction(sn, pts[ii], nr[ii], unit, BLEED, R_IN, AREA_CORR, mask=m))
            else:
                tex = G.strip_textured(sn, pts[idx], nr[idx], unit, BLEED, R_IN, AREA_CORR, mask=m)[0] if straight else None
                nonly = NORMAL_ONLY and straight and tex is not True
                along_of = lambda ii: None  # noqa: E731
            alw = along_of(idx)
            e = Edge(pts[idx], nr[idx], sn, st, valid, unit, gain, din, ends(seg), nonly=nonly, along=alw)
            v, cmin, _ = e.best()
            # its pixels must move alike (user): the two halves, each by itself, against the whole
            if len(seg) >= 2 * MIN_EDGE and len(idx) >= 4:
                half = len(seg) // 2
                parts = [seg[:half], seg[half:]]
                ii = [p_[use[p_]] for p_ in parts]
                if min(len(x) for x in ii) >= 2:
                    e1 = Edge(pts[ii[0]], nr[ii[0]], sn, st, valid, unit, gain, din, ends(parts[0]), nonly=nonly, along=along_of(ii[0]))
                    e2 = Edge(pts[ii[1]], nr[ii[1]], sn, st, valid, unit, gain, din, ends(parts[1]), nonly=nonly, along=along_of(ii[1]))
                    m1, m2 = e1.best()[1], e2.best()[1]
                    # together: one motion with the same freedom each half had (shift, growth, turn about the
                    # whole edge's centre); translation only would read a turning or growing face, whose ends
                    # move apart, as two motions once its end corners fix the motion along it (walker f24)
                    pri = lambda X: (X[:, 2] / SIGMA_K) ** 2 + (X[:, 3] / SIGMA_W) ** 2  # noqa: E731
                    if os.environ.get("SPLIT4", "0") == "1":  # on trial (2026-11-11): changed walker f21's front for the worse
                        _, both = psearch(lambda X: e1.exact_sim(X, e.c0) + e2.exact_sim(X, e.c0) + pri(X), np.r_[v, e.kw], scale=[1, 1, 0.02, 0.02], lo=[-U, -U, -SCALE_MAX, -W_MAX], hi=[U, U, SCALE_MAX, W_MAX])
                    else:
                        _, both = psearch(lambda X: e1.exact(X) + e2.exact(X), v)
                    extra = both - m1 - m2
                    if extra > CHI(2) * EDGE_TAIL**2:
                        splits.append((pts[seg].mean(0), extra))
                        if verbose:
                            print(f"   edge at ({pts[seg].mean(0)[0]:.0f},{pts[seg].mean(0)[1]:.0f}) {length} px split: its halves need different motions (extra misfit {extra:.1f}, allowed {CHI(2) * EDGE_TAIL**2:.1f})")
                        todo += [(p_, straight, segk) for p_ in parts]
                        continue
            tb = tbar(m, pts, nr, seg, lab, h, w, floor) if lab is not None and os.environ.get("TBAR", "0") == "1" else None
            # its own measure without its end corners: whose edge it is is told first; only the corners of edges
            # that are this piece's then join (user, 2026-11-12: each step uses only what is settled)
            if len(e.Cp):
                e0 = e.without(e.Cp0)
                v0, m0, _ = e0.best()
            else:
                e0, v0, m0 = e, v, cmin
            out.append(dict(edge=e, c=pts[idx].mean(0), length=length, idx=idx, pts=pts[idx], nrm=nr[idx], v=v, misfit=cmin, tbar=tb, straight=straight, nonly=nonly, along=alw, ends=ends(seg), free=(e0, v0, m0), segk=segk, spos=int((seg[0] - segk[1]) % n_pts)))
    return out, splits


def tbar(m, pts, nr, seg, lab, h, w, floor=None):
    """Whose edge is it? Where the region beyond it (B) keeps its boundary straight on past the edge's end, with
    a third region on the far side, the edge is the bar of a T: B may lie in front, the edge then B's own, moving
    with B (far_large_wood f105: the blue box's left side is the nearer yellow box's edge; joined into the box it
    read as an 11 % shrink). One frame cannot tell which is in front (user), so such an edge is of unknown owner:
    it neither sets the piece's motion nor votes against it (a contradiction the T explains; agreeing it may
    vote). Returns B's label if either end is a T's bar, else None.
    Not where B is the floor (the floor network's chance over B above one half): a level floor lies in front
    of nothing standing on it, and a reflection is seen in it, not hidden by it (user, 2026-11-11: the blue
    box's bottom ran on along its side face's; slab f25: the floor in two pieces made a 'third region').
    Samples along the line beyond the end over MIN_EDGE px (a continuation shorter than an edge is not one), each
    side at the outside offset; a majority of the seen samples decide; none seen: not known, the edge stays owned."""
    P = pts[seg]
    k_off = R_OUT + 2
    qq = np.round(P + k_off * nr[seg]).astype(int)
    ins = (qq[:, 0] >= 0) & (qq[:, 0] < w) & (qq[:, 1] >= 0) & (qq[:, 1] < h)
    if not ins.any():
        return None
    v_, c_ = np.unique(lab[qq[ins, 1], qq[ins, 0]], return_counts=True)
    B = int(v_[np.argmax(c_)])
    A = int(np.bincount(lab[m]).argmax())
    if B <= 0:
        return None
    if floor is not None and float(floor[lab == B].mean()) > 0.5:
        return None
    c = P.mean(0)
    _, _, Vt = np.linalg.svd(P - c, full_matrices=False)
    t = Vt[0]
    n_out = nr[seg].mean(0)
    n_out = n_out - t * (t @ n_out)
    n_out /= max(np.hypot(*n_out), 1e-9)
    for end in (P[0], P[-1]):
        d = t * np.sign((end - c) @ t)
        hit = seen = 0
        for s_ in range(1, MIN_EDGE + 1):
            q = end + s_ * d
            a_ = np.round(q + k_off * n_out).astype(int)
            b_ = np.round(q - k_off * n_out).astype(int)
            if not (0 <= a_[0] < w and 0 <= a_[1] < h and 0 <= b_[0] < w and 0 <= b_[1] < h):
                continue
            seen += 1
            la, lb = int(lab[a_[1], a_[0]]), int(lab[b_[1], b_[0]])
            hit += la == B and lb not in (A, B)
        if seen and 2 * hit > seen:
            return B
    return None


_PIECE_CACHE = {}  # one frame's pieces: their edges and uncovered side, reused by the shared-edge passes


def _piece_key(m, sn, st, valid, unit, lab, floor=None):
    import hashlib
    hs = lambda a: hashlib.sha1(np.ascontiguousarray(a).tobytes()).hexdigest()  # noqa: E731
    frame = (hs(sn), hs(st), hs(valid), float(unit), hs(lab) if lab is not None else None, hs(floor) if floor is not None else None)
    if _PIECE_CACHE.get("frame") != frame:
        _PIECE_CACHE.clear()
        _PIECE_CACHE["frame"] = frame
    return hs(np.packbits(m))


KS = np.arange(-SCALE_MAX, SCALE_MAX + SCALE_STEP / 2, SCALE_STEP)


def unfixed_out(members, v, kw, centre, verbose=False):
    """A direction these edges together do not fix (sd over a pixel): no motion along it (user; as the
    piece's own fit)."""
    h_ = 0.05
    o9 = np.array([[0, 0], [h_, 0], [-h_, 0], [0, h_], [0, -h_], [h_, h_], [h_, -h_], [-h_, h_], [-h_, -h_]])
    X9 = np.c_[v + o9, np.full(9, kw[0]), np.full(9, kw[1])]
    cj = sum(r["run"].exact_sim(X9, centre) for r in members)
    sxy = (cj[5] - cj[6] - cj[7] + cj[8]) / (4 * h_**2)
    Aj = 0.5 * np.array([[(cj[1] - 2 * cj[0] + cj[2]) / h_**2, sxy], [sxy, (cj[3] - 2 * cj[0] + cj[4]) / h_**2]])
    wj, Ej = np.linalg.eigh(Aj)
    v = np.array(v, float)
    for k_ in range(2):
        if wj[k_] <= 1.0:
            e = Ej[:, k_]
            if verbose:
                print(f"   solver: direction {np.round(e, 2)} not fixed by its edges (sd {1 / np.sqrt(max(wj[k_], 1e-12)):.1f} px): no motion along it")
            v = v - e * (e @ v)
    return v


def joint_fit(members, centre):
    """min over (v0, k, w) about centre of the members' summed cost, each pixel moved by v0 + k (x - c) + w J (x - c);
    the grid (translation, k shifting edge centres) finds the basin. Returns (extra misfit over the members' own
    bests, v0, (k, w))."""
    def shifted(r, k):
        d = k * (r["c"] - centre) / GRID
        S = r["run"].S
        mx = (np.arange(S.shape[1])[None, :] + d[0]).astype(np.float32).repeat(S.shape[0], 0)
        my = (np.arange(S.shape[0])[:, None] + d[1]).astype(np.float32).repeat(S.shape[1], 1)
        return cv2.remap(S.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    best = (np.inf, None, 0.0)
    for k in KS:
        tot = sum(shifted(r, k) for r in members) + (k / SIGMA_K) ** 2
        j = np.unravel_index(int(np.argmin(tot)), tot.shape)
        if tot[j] < best[0]:
            best = (float(tot[j]), np.array([members[0]["run"].vx[j], members[0]["run"].vy[j]], float), k)

    def f(X):
        tot = (X[:, 2] / SIGMA_K) ** 2 + (X[:, 3] / SIGMA_W) ** 2
        for r in members:
            tot = tot + (r["run"].exact_sim(X, centre) if r.get("kind") != "uncovered" else r["run"].exact(X[:, :2]))
        return tot

    x, mval = psearch(f, np.r_[best[1], best[2], 0.0], scale=[1, 1, 0.02, 0.02], lo=[-U, -U, -SCALE_MAX, -W_MAX], hi=[U, U, SCALE_MAX, W_MAX])
    return mval - sum(r["misfit"] for r in members), x[:2], (float(x[2]), float(x[3]))


TRIM = os.environ.get("TRIM", "1") == "1"


def _resid(r, x, centre):
    X = np.array([[x[0][0], x[0][1], x[1][0], x[1][1]]])
    c = r["run"].exact_sim(X, centre)[0] if r.get("kind") != "uncovered" else r["run"].exact(x[0][None])[0]
    return float(c) - r["misfit"]


def trimmed_fit(mv, others, centre, log=None):
    """One motion for the moving edges all together (user, 2026-11-12: not from whichever edge comes first):
    fitted to all, the edge farthest from it beyond chance (CHI(2)) dropped and the rest fitted again, until all
    fit; a dropped edge that fits the final motion comes back; then the other edges join, longest first, while
    they fit. Returns kept, conflicts [(row, extra)], misfit, v, (k, w)."""
    kept = list(mv)
    dropped = []
    cur, v, kw = joint_fit(kept, centre)
    while len(kept) > 1:
        res = [_resid(r, (v, kw), centre) for r in kept]
        j = int(np.argmax(res))
        if res[j] <= CHI(2) * EDGE_TAIL**2:
            break
        dropped.append(kept.pop(j))
        cur, v, kw = joint_fit(kept, centre)
        if log:
            log(f"   dropped edge at ({dropped[-1]['c'][0]:.0f},{dropped[-1]['c'][1]:.0f}) {dropped[-1]['n']} px: {res[j]:.1f} from the moving edges' common motion; now {np.round(v, 2)} scale {kw[0]:+.3f}")
    conflicts = []
    for r in dropped + others:
        mval, v2, kw2 = joint_fit(kept + [r], centre)
        extra = mval - cur
        if extra > CHI(2) * EDGE_TAIL**2:
            conflicts.append((r, extra))
            if log:
                log(f"   CONFLICT edge at ({r['c'][0]:.0f},{r['c'][1]:.0f}) {r['n']} px: its own velocity {np.round(r['v'], 2)}, the piece {np.round(v, 2)} scale {kw[0]:+.3f} (extra misfit {extra:.1f}, allowed {CHI(2) * EDGE_TAIL**2:.1f})")
            continue
        kept.append(r)
        cur, v, kw = mval, v2, kw2
        if log:
            log(f"   joined edge at ({r['c'][0]:.0f},{r['c'][1]:.0f}) {r['n']} px: piece now {np.round(v, 2)} scale {kw[0]:+.3f} turn {kw[1]:+.3f} (extra misfit {extra:.1f})")
    return kept, conflicts, cur, v, kw


def piece_fit(rows, centre):
    """A piece's motion from these edges alone, as analyse_piece builds it (the most moving edge first, the others
    joined while they fit): ('moves', members, misfit), ('still',) when no edge moves and one says it stays, None
    when none can tell (unknown is not evidence)."""
    mv = sorted([r for r in rows if r["raw_moving"]], key=lambda r: -r["gap"])
    if not mv:
        return ("still",) if any(r["state"] == "STILL" for r in rows) else None
    if TRIM:
        kept, _, cur, _, _ = trimmed_fit(mv, sorted([r for r in rows if not r["raw_moving"]], key=lambda r: -r["n"]), centre)
        return ("moves", kept, cur)
    kept = [mv[0]]
    cur, _, _ = joint_fit(kept, centre)
    for r in mv[1:] + sorted([r for r in rows if not r["raw_moving"]], key=lambda r: -r["n"]):
        mval, _, _ = joint_fit(kept + [r], centre)
        if mval - cur <= CHI(2) * EDGE_TAIL**2:
            kept.append(r)
            cur = mval
    return ("moves", kept, cur)


def fit_conflict(r, fit, centre):
    """How far the edge r is from a piece's motion (chi units) and whether beyond chance: against staying, its
    gap to still; against a motion, the extra misfit of joining it."""
    if fit[0] == "still":
        return r["gap"], bool(r["raw_moving"])
    mval, _, _ = joint_fit(fit[1] + [r], centre)
    extra = mval - fit[2]
    return extra, extra > CHI(2) * EDGE_TAIL**2


def edge_rows(built, still_pts, lab, h, w):
    """Each edge's staying test and the region beyond it (no prints, no drawing): for a neighbour's own motion."""
    rows = []
    for b in built:
        e, v_, smin = b["free"] if CORNERS_LATE and "free" in b else (b["edge"], b["v"], b["misfit"])
        gap = e.still_gap(*still_pts, smin=smin)
        testable = e.still_cost < 1e8
        moving = testable and gap > CHI(1) * EDGE_TAIL**2
        stays = False
        if not moving and testable:
            vb, qb = e.beyond_still(still_pts)
            stays = vb is not None and (qb - e.still_cost) > CHI(1) * EDGE_TAIL**2
        q = np.round(b["pts"] + (R_OUT + 2) * b["nrm"]).astype(int)
        ol = lab[np.clip(q[:, 1], 0, h - 1), np.clip(q[:, 0], 0, w - 1)]
        vals, cnt = np.unique(ol, return_counts=True)
        rows.append(dict(c=b["c"], n=b["length"], v=v_, misfit=smin, gap=gap, raw_moving=moving, run=e, pts=b["pts"],
                         outside=int(vals[np.argmax(cnt)]), state="MOVING" if moving else ("STILL" if stays else "cannot tell"), b=b))
    return rows


_LAZY = object()


def piece_built(m, sn, st, valid, unit, lab, floor=None):
    """A piece's edges, from the frame's cache or built (and cached)."""
    h, w = m.shape
    key = _piece_key(m, sn, st, valid, unit, lab, floor)
    if key not in _PIECE_CACHE:
        gain = V4.piece_gain(m, sn, st, valid) if os.environ.get("GAIN", "1") == "1" else np.ones(3)
        built, splits = build_edges(m, sn, st, valid, unit, gain, h, w, False, lab, floor)
        # the uncovered side only enters a piece's own verdict (analyse_piece), not the frame's solver: made there
        unc = _LAZY if os.environ.get("UNCOV", "1") == "1" else None
        _PIECE_CACHE[key] = (gain, built, splits, unc)
    return _PIECE_CACHE[key][1]


def fit_conflict_list(rs, fit, centre):
    """fit_conflict for edges taken together (one stretch cut only by stripes or background beyond it)."""
    if len(rs) == 1:
        return fit_conflict(rs[0], fit, centre)
    if fit[0] == "still":
        return sum(r["gap"] for r in rs), any(bool(r["raw_moving"]) for r in rs)
    mval, _, _ = joint_fit(fit[1] + list(rs), centre)
    extra = mval - fit[2]
    return extra, extra > CHI(2) * EDGE_TAIL**2


def occluded_edges(rows, a_lab, centre, nbr, frames, lab, verbose, pkey=None):
    """The user's occlusion rule (2026-11-11): an edge A shares with B that conflicts with A's motion from its edges
    not shared with B, and does not conflict with B's motion from B's edges not shared with A, is B's: A is hidden
    behind B there, not changing shape (far_large_wood f105). Greedy: the largest such conflict first, then again
    without it. Either motion unknown: no decision (unknown is not evidence); in one pass (option A) such an edge
    is neither's: cannot tell.
    Units (user, 2026-11-12): along one edge (between the shape's corners) the stretches beyond different regions
    are judged apart, except where those regions are one thing: the floor or the sky (never in front: the stretch
    is this piece's, no test), or two regions moving alike by their own edges (stripes of one surface: judged
    together against both as one).
    Speed: fits and conflicts are kept for the frame, keyed by the piece and the edges' places in its list."""
    sn, st, valid, unit, floor = frames
    h, w = lab.shape
    a_floor = is_floor(lab == a_lab, floor)  # floor: its own motion is still, not fitted (user, option B, 2026-11-12)
    memo = _PIECE_CACHE if pkey is not None else {}
    tag = pkey if pkey is not None else id(rows)
    pos = {id(x): i for i, x in enumerate(rows)}
    out = {}

    def fit_a(Bs):
        idx = tuple(i for i, x in enumerate(rows) if x.get("kind") != "uncovered" and id(x) not in out and x["outside"] not in Bs and not x.get("shared"))
        k = ("fitA", tag, idx)
        if k not in memo:
            fa = ("still",) if a_floor else piece_fit([rows[i] for i in idx], centre)
            memo[k] = fa if fa is None or fa[0] == "still" else ("moves", tuple(pos[id(x)] for x in fa[1]), fa[2])
        fa = memo[k]
        return k, (fa if fa is None or fa[0] == "still" else ("moves", [rows[i] for i in fa[1]], fa[2]))

    def plain_rows(C):
        k = ("rowsP", C)
        if k not in memo:
            mC, spC = nbr[C]
            memo[k] = edge_rows(piece_built(mC, sn, st, valid, unit, lab, floor), spC, lab, h, w)
        return memo[k]

    def plain_fit(C, excl):
        """C's motion from its edges not shared with excl, every one taken as C's (no further step)."""
        k = ("fitP", C, tuple(sorted(excl)))
        if k not in memo:
            if is_floor(nbr[C][0], floor):
                memo[k] = (("still",), None)
            else:
                rc = [x for x in plain_rows(C) if x["outside"] not in excl]
                cc = np.concatenate([x["pts"] for x in rc]).mean(0) if rc else None
                memo[k] = (piece_fit(rc, cc) if rc else None, cc)
        return memo[k]

    def floor_or_sky(C):
        if C in nbr:
            mC = nbr[C][0]
            return is_floor(mC, floor) or (above_horizon(mC) and (plain_fit(C, ())[0] or (None,))[0] == "still")
        return is_floor(lab == C, floor)  # not measured: the floor only

    def rows_b(B):
        """B's edges not shared with this piece that are B's own (user, 2026-11-12, one step down): one shared
        with a third region C is B's if beyond it lies the floor (shadows included) or the sky, or if it fits B's
        motion from B's other edges, or if C's motion from C's own edges rules it out; otherwise (C's, or not
        known) it is no evidence of B's motion."""
        k = ("rowsB", B, a_lab)
        if k not in memo:
            allb = [x for x in plain_rows(B) if x["outside"] != a_lab]
            if not OWN_NB:
                memo[k] = allb
                return allb
            own = []
            for x in allb:
                C = x["outside"]
                if C is None or C == B or C <= 0 or floor_or_sky(C):
                    own.append(x)
                    continue
                if C not in nbr:
                    continue  # its motion not measured: whose edge cannot be told
                fbo, cbo = plain_fit(B, (a_lab, C))
                conf_b = None if fbo is None else fit_conflict(x, fbo, cbo)[1]
                if conf_b is False:
                    own.append(x)
                    continue
                fc, ccn = plain_fit(C, (B, a_lab))
                conf_c = None if fc is None else fit_conflict(x, fc, ccn)[1]
                if conf_c is True:
                    own.append(x)
            memo[k] = own
        return memo[k]

    def fit_b(Bs):
        Bs = tuple(sorted(Bs))
        k = ("fitB", Bs, a_lab)
        if k not in memo:
            if all(is_floor(nbr[B][0], floor) for B in Bs):
                memo[k] = (("still",), None)  # the floor is taken as not moving
            else:
                rb = [x for B in Bs for x in rows_b(B)]
                cB = np.concatenate([x["pts"] for x in rb]).mean(0) if rb else None
                memo[k] = (piece_fit(rb, cB) if rb else None, cB)
        return memo[k]

    def background(B):
        k = ("bg", B)
        if k not in memo:
            mB = nbr[B][0]
            memo[k] = is_floor(mB, floor) or (above_horizon(mB) and (fit_b((B,))[0] or (None,))[0] == "still")
        return memo[k]

    def alike(B1, B2):
        k = ("alike", min(B1, B2), max(B1, B2), a_lab)
        if k not in memo:
            f1, c1 = fit_b((B1,))
            f2, c2 = fit_b((B2,))
            if f1 is None or f2 is None:
                memo[k] = False  # unknown: not shown to be one thing
            elif f1[0] == "still" or f2[0] == "still":
                memo[k] = f1[0] == f2[0]
            else:
                cc = np.concatenate([x["pts"] for x in f1[1] + f2[1]]).mean(0)
                mval, _, _ = joint_fit(f1[1] + f2[1], cc)
                memo[k] = (mval - f1[2] - f2[2]) <= CHI(2) * EDGE_TAIL**2
        return memo[k]

    def conflict(rs, fit, c, k):
        kk = ("conf", k, tag, tuple(pos[id(r)] for r in rs))
        if kk not in memo:
            memo[kk] = fit_conflict_list(rs, fit, c)
        return memo[kk]

    # units: rows along one edge, joined across background or regions moving alike
    cand = [r for r in rows if r.get("kind") != "uncovered" and r.get("outside") is not None and r["outside"] in nbr and r["outside"] != a_lab]
    units, own = [], []
    if BG_JOIN:
        byseg = {}
        for r in cand:
            byseg.setdefault(r.get("segk"), []).append(r)
        for sk, rs in byseg.items():
            rs.sort(key=lambda r: r.get("spos", 0))
            cur = [rs[0]]
            for r in rs[1:]:
                B1, B2 = cur[-1]["outside"], r["outside"]
                if sk is not None and B1 != B2 and ((background(B1) and background(B2)) or alike(B1, B2)):
                    cur.append(r)
                else:
                    units.append(cur)
                    cur = [r]
            units.append(cur)
        keep = []
        for u in units:
            if all(background(r["outside"]) for r in u):
                own.append(u)  # the floor or the sky is never in front: this piece's edge
            else:
                keep.append(u)
        units = keep
        if verbose:
            for u in own:
                print(f"   edge at ({u[0]['c'][0]:.0f},{u[0]['c'][1]:.0f}) {sum(r['n'] for r in u)} px beyond floor/sky {sorted({r['outside'] for r in u})}: this piece's")
            for u in units:
                if len({r["outside"] for r in u}) > 1:
                    print(f"   edges at ({u[0]['c'][0]:.0f},{u[0]['c'][1]:.0f}) {sum(r['n'] for r in u)} px beyond {sorted({r['outside'] for r in u})}: those move alike (one surface), judged together")
    else:
        units = [[r] for r in cand]

    def bset(u):
        return frozenset(r["outside"] for r in u)

    while True:
        best = None
        for u in units:
            if id(u[0]) in out:
                continue
            Bs = bset(u)
            ka_key, fa = fit_a(Bs)
            if fa is None:
                continue
            ext_a, conf_a = conflict(u, fa, centre, ka_key)
            if not conf_a:
                continue
            fb, cB = fit_b(Bs)
            if fb is None:
                continue
            ext_b, conf_b = conflict(u, fb, cB, ("fitB", tuple(sorted(Bs)), a_lab))
            if conf_b:
                continue
            if best is None or ext_a > best[0]:
                best = (ext_a, u, Bs, ext_b, fa[0], fb[0])
        if best is None:
            break
        ext_a, u, Bs, ext_b, ka, kb = best
        B = min(Bs)
        for r in u:
            out[id(r)] = r["outside"]
        if verbose:
            print(f"   edge at ({u[0]['c'][0]:.0f},{u[0]['c'][1]:.0f}) {sum(r['n'] for r in u)} px shared with {sorted(Bs)}: against this piece's other edges ({ka}) {ext_a:.1f}, against {sorted(Bs)}'s own edges ({kb}) {ext_b:.1f} -> theirs, this piece hidden behind there")
    if not ONE_PASS:
        return out
    for u in units:
        if id(u[0]) in out:
            continue
        Bs = bset(u)
        ka_key, fa = fit_a(Bs)
        conf_a = None if fa is None else conflict(u, fa, centre, ka_key)[1]
        if conf_a is False:
            continue
        fb, cB = fit_b(Bs)
        conf_b = None if fb is None else conflict(u, fb, cB, ("fitB", tuple(sorted(Bs)), a_lab))[1]
        if conf_b is True:
            continue  # the neighbour's motion rules it out: this piece's
        for r in u:
            out[id(r)] = "?"
        if verbose:
            why = "this piece's other edges cannot tell" if fa is None else f"{sorted(Bs)}'s motion unknown" if fb is None else f"fits {sorted(Bs)}'s motion too"
            print(f"   edge at ({u[0]['c'][0]:.0f},{u[0]['c'][1]:.0f}) {sum(r['n'] for r in u)} px shared with {sorted(Bs)}: whose cannot be told ({why}) -> cannot tell")
    return out


def is_floor(m, floor):
    """The user's rule (2026-11-12, option B): the floor is by default not moving. Its edges are still measured; for
    the occlusion rule its own motion is still, so a moving edge it shares with a piece whose motion fits it is that
    piece's; moving edges no neighbour explains still vote (camo_wood f20: the network calls the box floor). Floor:
    the floor network's chance averaged over the piece above one half (more likely floor than not). Without the
    network's map: not known, so not floor. Checked first on seeds 300-307: no target piece over one half."""
    return floor is not None and os.environ.get("FLOOR_STILL", "1") == "1" and float(floor[m].mean()) > 0.5



# ---------------------------------------------------------------------------------------------------------------
# Whose edge is it, frame-wide, from the surest outward (user, 2026-11-12)
#  0. The floor (shadows and reflections included) and the sky are never in front: an edge beside them is the
#     piece's own. A piece with such an edge that moves is an anchor (moving); with such edges that stay, a still
#     one. The strongest first.
#  1. From an anchor: first take its other edges as its own and see whether they fit its motion. Those that do
#     are its own; one that does not is checked against the piece beyond it: if that one's motion (known) fits it,
#     it is that one's edge (this piece hidden there); not yet known: wait for it.
#  2. Then its neighbours: first whether one moves with it (every edge that can tell fits its motion); if not, it
#     gets its own motion the same way, its edges that do not fit checked against what lies beyond.
#  3. A piece with moving edges and no floor or sky beside it (surrounded): all its edges taken as its own first,
#     those that do not fit checked against what lies beyond.
#  Where a piece known to move was in the earlier frame, a piece behind it was not seen then: those pixels are not
#  compared (they would read as a mismatch). Once decided an edge's owner does not change; what cannot be told
#  stays 'cannot tell'.
# ---------------------------------------------------------------------------------------------------------------
SOLVE = os.environ.get("SOLVE", "1") == "1"
SOLVED = {}   # id(b) -> owner (a piece label, or "?")
SOLVED_MOTION = {}  # piece -> (fit, centre): the solver's motion, the piece's verdict
REMEAS = {}   # id(b) -> (edge, v, misfit) measured again with the hidden pixels left out


def row_state(e, smin, still_pts):
    gap = e.still_gap(*still_pts, smin=smin)
    testable = e.still_cost < 1e8
    moving = testable and gap > CHI(1) * EDGE_TAIL**2
    stays = False
    if not moving and testable:
        vb, qb = e.beyond_still(still_pts)
        stays = vb is not None and (qb - e.still_cost) > CHI(1) * EDGE_TAIL**2
    return gap, moving, "MOVING" if moving else ("STILL" if stays else "cannot tell")


def fit_support(rs):
    """A motion for these edges: the moving ones together (trimmed); if the edges that say it stays, against
    that motion, outnumber (in pixels) those it explains, it stays. None: none can tell."""
    rs = [r for r in rs if r.get("kind") != "uncovered"]
    if not rs:
        return None, None
    c = np.concatenate([r["pts"] for r in rs]).mean(0)
    f = piece_fit(rs, c)
    if f is None or f[0] == "still":
        return f, c
    kept_ids = {id(r) for r in f[1]}
    pro = sum(r["n"] for r in f[1] if r["raw_moving"])
    con = sum(r["n"] for r in rs if r["state"] == "STILL" and id(r) not in kept_ids)
    return (("still",) if con > pro else f), c


def fits(r, F):
    """Does edge r fit motion F = (fit, centre)? True / False / None (unknown)."""
    if F is None or F[0] is None:
        return None
    return not fit_conflict(r, F[0], F[1])[1]


def solve_frame(lab, pieces, nbr, frames, floor, verbose=False):
    sn, st, valid, unit, _ = frames
    h, w = lab.shape
    SOLVED.clear()
    REMEAS.clear()
    SOLVED_MOTION.clear()
    log = print if verbose else (lambda *a, **k: None)
    rows = {}
    for q in pieces:
        mq, spq = nbr[q]
        rows[q] = edge_rows(piece_built(mq, sn, st, valid, unit, lab, floor), spq, lab, h, w)
    motion = {}  # q -> (fit, centre)

    def bg(C):
        if C is None or C <= 0:
            return False
        if C in nbr:
            mC = nbr[C][0]
            if is_floor(mC, floor):
                return True
            rc = rows.get(C, [])
            return above_horizon(mC) and not any(r["raw_moving"] for r in rc) and any(r["state"] == "STILL" for r in rc)
        return is_floor(lab == C, floor)

    owner = {}  # id(row) -> q / B / "?" / ("wait", B)
    for q in pieces:
        if bg(q):
            motion[q] = (("still",), None)
            for r in rows[q]:
                owner[id(r)] = q
            log(f"[solve] {q}: floor/sky, still")

    def movers_in_front(q, exclude=()):
        """Pieces known to move whose shared edges with q fit their motion (so they may be in front of q); not
        one q moves with."""
        out = []
        for C, F in motion.items():
            if C == q or C in exclude or F[0] is None or F[0][0] != "moves":
                continue
            shared = [r for r in rows[q] if r["outside"] == C]
            if shared and any(fits(r, F) for r in shared):
                out.append(C)
        return out

    def hide_map(q, exclude=()):
        Hm = np.zeros((h, w), bool)
        for C in movers_in_front(q, exclude):
            F = motion[C]
            _, v, _ = joint_fit(F[0][1], F[1])  # the piece's own translation (not its edges' own, unfixed along them)
            M = nbr[C][0].astype(np.uint8)
            T = np.float32([[1, 0, -v[0]], [0, 1, -v[1]]])
            Wm = cv2.warpAffine(M, T, (w, h), flags=cv2.INTER_NEAREST)  # where C was then
            Hm |= cv2.dilate(Wm, np.ones((2 * BLEED + 1, 2 * BLEED + 1), np.uint8)) > 0  # and where its colour bled
        return Hm

    def remeasure(q, Hm):
        if not Hm.any():
            return
        for i, r in enumerate(rows[q]):
            if not r["raw_moving"] or id(r) in owner:
                continue
            P = np.round(r["pts"]).astype(int)
            dd = cv2.distanceTransform((~Hm).astype(np.uint8), cv2.DIST_L2, 3)
            if dd[np.clip(P[:, 1], 0, h - 1), np.clip(P[:, 0], 0, w - 1)].min() > U:
                continue
            hide = lambda x, y, Hm=Hm: Hm[np.clip(np.round(y).astype(int), 0, h - 1), np.clip(np.round(x).astype(int), 0, w - 1)]  # noqa: E731
            e2 = r["run"].rehide(hide)
            v2, m2, _ = e2.best()
            gap2, mv2, st2 = row_state(e2, m2, nbr[q][1])
            log(f"[solve]   {q}: edge ({r['c'][0]:.0f},{r['c'][1]:.0f}) {r['n']} px measured again without what a piece in front covered then: {r['state']} {np.round(r['v'], 2)} -> {st2} {np.round(v2, 2)}")
            REMEAS[id(r["b"])] = (e2, v2, m2)
            rows[q][i] = dict(r, run=e2, v=v2, misfit=m2, gap=gap2, raw_moving=mv2, state=st2)

    def resolve(q, seed=None, src=None):
        remeasure(q, hide_map(q, () if src is None else (src,)))
        rs = [r for r in rows[q] if id(r) not in owner]
        sure = [r for r in rs if bg(r["outside"]) or (r["outside"] in motion and fits(r, motion[r["outside"]]) is False)]
        if seed is not None:
            F = seed
        else:
            F = fit_support(sure)
            if F[0] is None:
                F = fit_support(rs)  # surrounded: all its edges taken as its own first
        if F[0] is None:
            return False
        for r in rs:
            B = r["outside"]
            ok = fits(r, F)
            if bg(B) or ok or B == q:
                owner[id(r)] = q
            elif B in motion:
                owner[id(r)] = B if fits(r, motion[B]) else q
            elif B in nbr:
                owner[id(r)] = ("wait", B)
            else:
                owner[id(r)] = "?"
        # the same boundary seen from the other side: this piece's, so not the neighbour's evidence
        for r in rs:
            B = r["outside"]
            if owner.get(id(r)) == q and B in rows and B not in motion and not bg(B):
                for rb in rows[B]:
                    if rb["outside"] == q and id(rb) not in owner and np.min(np.hypot(*(rb["pts"][:, None, :] - r["pts"][None]).transpose(2, 0, 1))) <= R_OUT + 3:
                        owner[id(rb)] = q
        own = [r for r in rows[q] if owner.get(id(r)) == q]
        F2 = fit_support(own) if seed is None else F
        motion[q] = F2 if F2[0] is not None else F
        kind = motion[q][0][0] if motion[q][0] is not None else "unknown"
        log(f"[solve] {q}: {kind}{' (with its neighbour)' if seed is not None else ''}; own edges {sum(r['n'] for r in own)} px, given to others {sum(r['n'] for r in rs if owner.get(id(r)) not in (q, None) and not isinstance(owner.get(id(r)), tuple) and owner.get(id(r)) != '?')} px, waiting {sum(r['n'] for r in rs if isinstance(owner.get(id(r)), tuple))} px")
        return True

    def anchor_strength(q):
        sure = [r for r in rows[q] if bg(r["outside"])]
        mv = sum(r["gap"] for r in sure if r["raw_moving"])
        stl = sum(r["n"] for r in sure if r["state"] == "STILL")
        return (2, mv) if mv > 0 else ((1, stl) if stl > 0 else (0, 0))

    todo = [q for q in pieces if q not in motion]
    while todo:
        todo.sort(key=lambda q: anchor_strength(q), reverse=True)
        q = todo[0]
        if anchor_strength(q)[0] == 0 and not any(r["raw_moving"] for r in rows[q]):
            # no anchor and nothing moving left: what remains, as surrounded pieces
            pass
        if not resolve(q):
            todo.remove(q)
            log(f"[solve] {q}: its edges cannot tell")
            continue
        todo.remove(q)
        # neighbours: first whether one moves with it
        if motion[q][0] is not None and motion[q][0][0] == "moves":
            for B in sorted({r["outside"] for r in rows[q]}):
                if B not in todo:
                    continue
                inf = [r for r in rows[B] if id(r) not in owner and r["outside"] != q and (r["raw_moving"] or r["state"] == "STILL")]
                if inf and all(fits(r, motion[q]) for r in inf) and any(r["raw_moving"] for r in inf):
                    resolve(B, seed=motion[q], src=q)
                    todo.remove(B)
    # waiting edges: decided now that what lies beyond is known (or not)
    for q in pieces:
        for r in rows[q]:
            o = owner.get(id(r))
            if isinstance(o, tuple):
                B = o[1]
                if B in motion and motion[B][0] is not None:
                    owner[id(r)] = B if fits(r, motion[B]) else q
                else:
                    owner[id(r)] = "?"
            SOLVED[id(r["b"])] = owner.get(id(r), "?") if id(r) in owner else None
    if verbose:
        for q in pieces:
            gv = {}
            for r in rows[q]:
                gv.setdefault(str(owner.get(id(r))), 0)
                gv[str(owner.get(id(r)))] += r["n"]
            log(f"[solve] {q} edges by owner (px): {gv}")
    for q in [int(x) for x in os.environ.get("SOLVE_ROWS", "").split(",") if x]:
        if q not in rows:
            continue
        F = motion.get(q)
        if F is not None and F[0] is not None and F[0][0] == "moves":
            _, vq, _ = joint_fit(F[0][1], F[1])
            print(f"[rows] {q}: moves, translation {np.round(vq, 2)}, from {len(F[0][1])} edges")
        else:
            print(f"[rows] {q}: {None if F is None or F[0] is None else F[0][0]}")
        for r in rows[q]:
            print(f"[rows]   ({r['c'][0]:.0f},{r['c'][1]:.0f}) {r['n']:3d} px outside {r['outside']} v {np.round(r['v'], 2)} gap {r['gap']:.1f} {r['state']:11s} owner {owner.get(id(r))} straight {r['b'].get('straight')} nonly {r['b'].get('nonly')} run.nonly {getattr(r['run'], 'nonly', None)} still_cost {r['run'].still_cost:.1f}")
    SOLVED_MOTION.update(motion)
    return motion


def analyse_piece(m, sn, st, valid, unit, still_pts, draw=None, verbose=True, lab=None, moving_nb=(), floor=None, nbr=None, **_):
    """Edges and uncovered side depend only on the piece and the frames, not on which neighbours move: built
    once per piece and frame (not when verbose, so its prints still come). Staying is recomputed every call."""
    h, w = m.shape
    if verbose and is_floor(m, floor):
        print(f"   floor (the floor network's chance {float(floor[m].mean()):.2f} over one half): its own motion taken as still for the occlusion rule")
    use_cache = not verbose and os.environ.get("PCACHE", "1") == "1"
    key = _piece_key(m, sn, st, valid, unit, lab, floor) if use_cache else None
    if key is not None and key in _PIECE_CACHE:
        gain, built, splits, unc = _PIECE_CACHE[key]
        if unc is _LAZY:
            unc = V4.uncovered(m, sn, st, valid, unit, gain)
            _PIECE_CACHE[key] = (gain, built, splits, unc)
    else:
        gain = V4.piece_gain(m, sn, st, valid) if os.environ.get("GAIN", "1") == "1" else np.ones(3)
        if verbose:
            print(f"   light now / then: {np.round(gain, 3)}")
        built, splits = build_edges(m, sn, st, valid, unit, gain, h, w, verbose, lab, floor)
        unc = V4.uncovered(m, sn, st, valid, unit, gain) if os.environ.get("UNCOV", "1") == "1" else None
        if key is not None:
            _PIECE_CACHE[key] = (gain, built, splits, unc)
    a_lab_v = int(lab[m][0]) if lab is not None else None
    rows = []
    for b in built:
        e, v, smin = b["free"] if CORNERS_LATE and "free" in b else (b["edge"], b["v"], b["misfit"])
        if SOLVE and id(b) in REMEAS:
            e, v, smin = REMEAS[id(b)]
        gap = e.still_gap(*still_pts, smin=smin)
        # staying not testable (where it would have been then, the earlier frame did not see): cannot tell,
        # not moving (stop_and_go f5: a floor piece the camera had not yet seen, 'moving' 22 px into the seen part)
        testable = e.still_cost < 1e8
        moving = testable and gap > CHI(1) * EDGE_TAIL**2
        stays = False
        if not moving and testable:
            vb, qb = e.beyond_still(still_pts)
            stays = vb is not None and (qb - e.still_cost) > CHI(1) * EDGE_TAIL**2
        outside = 0
        if lab is not None:
            q = np.round(b["pts"] + (R_OUT + 2) * b["nrm"]).astype(int)
            ol = lab[np.clip(q[:, 1], 0, h - 1), np.clip(q[:, 0], 0, w - 1)]
            vals, cnt = np.unique(ol, return_counts=True)
            outside = int(vals[np.argmax(cnt)])
        shared = outside in set(moving_nb)
        # the bar of a T: perhaps the region beyond's own edge (tbar). Not if the edge itself moves while that
        # region is not judged moving: then it cannot be that region's (walker f17: the front's top and bottom
        # ran on along the side face's past a still box behind, 11 px a frame against the box's 0)
        unowned = False  # v6: the T test is gone; occlusion is read from the edges' motions (occluded_edges)
        state = "MOVING" if moving else ("STILL" if stays else "cannot tell")
        A = e.hessian(v)
        wv, _ = np.linalg.eigh(A)
        rows.append(dict(c=b["c"], n=b["length"], v=v, misfit=smin, gap=gap, moving=moving and not shared, raw_moving=moving, run=e, pts=b["pts"], outside=outside, shared=shared, unowned=unowned, state=state, ends=b.get("ends", []), segk=b.get("segk"), spos=b.get("spos", 0), b=b))
        if verbose:
            sd = np.sqrt(np.diag(np.linalg.pinv(A))) if np.abs(A).max() > 0 else np.array([np.inf, np.inf])
            print(f"   edge at ({b['c'][0]:.0f},{b['c'][1]:.0f}){' SHARED with moving piece %d' % outside if shared else ''} {b['length']} px ({len(b['idx'])} used): v {np.round(v, 2)} sd {np.round(sd, 2)} (weakest {1 / np.sqrt(max(wv[0], 1e-12)):.2f}) | misfit {smin:.1f} gap to still {gap:.1f} -> {state}{'' if e.flat is None else ' | along it unfixed for %.0f..%.0f px' % (e.flat[2], e.flat[3])}{(' | along: bend %.2f texture %.2f' % b['along']) if b.get('along') is not None else (' | straight, across only' if b.get('nonly') else (' | straight, textured' if b.get('straight') else ''))} corners {len(e.Cp)}")
        if draw is not None:
            col = (0, 0, 255) if moving else ((0, 200, 0) if stays else (0, 200, 200))
            for p in b["pts"]:
                draw[int(round(p[1])), int(round(p[0]))] = col
    all_pts = np.concatenate([b["pts"] for b in built]) if built else np.zeros((0, 2))
    # the uncovered side (v4's), a voter on the edges' motion
    unc_still = (still_pts[0][::4], still_pts[1][::4])
    if unc is not None and len(all_pts):
        S, contra_at, exact_fn = unc
        run = V4.Uncovered(S, contra_at, exact_fn)
        v, smin, _ = run.best()
        gap = run.still_gap(*unc_still, smin=smin)
        cm = cv2.dilate(contra_at(run.still_best).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        P_ = np.round(all_pts).astype(int)
        n_unc = int(cm[np.clip(P_[:, 1], 0, h - 1), np.clip(P_[:, 0], 0, w - 1)].sum())
        rows.append(dict(c=all_pts.mean(0), n=n_unc, v=v, misfit=smin, gap=gap, moving=False, run=run, pts=np.zeros((0, 2)), kind="uncovered", state="voter"))
        if draw is not None:
            draw[contra_at(run.still_best)] = (255, 0, 255)
    if nbr is not None and lab is not None and len(all_pts) and os.environ.get("OCCL", "1") == "1":
        a_lab = int(lab[m][0])
        if SOLVE and SOLVED:
            occ = {}
            for r in rows:
                if r.get("kind") == "uncovered" or "b" not in r:
                    continue
                o = SOLVED.get(id(r["b"]))
                if o is not None and o != a_lab:
                    occ[id(r)] = o
                    if verbose:
                        print(f"   edge at ({r['c'][0]:.0f},{r['c'][1]:.0f}) {r['n']} px: {'cannot tell whose' if o == '?' else f'{o}' + chr(39) + 's edge (this piece hidden there)'}")
        else:
            occ = occluded_edges(rows, a_lab, all_pts.mean(0), nbr, (sn, st, valid, unit, floor), lab, verbose, _piece_key(m, sn, st, valid, unit, lab, floor) if os.environ.get("PCACHE", "1") == "1" else None)
        if GEO:
            # the end corners of this piece's own edges join now: a corner where its outline meets an edge that is
            # another piece's (or whose owner cannot be told) is not its own, that piece's edge cuts it there
            drop = [c for r in rows if occ.get(id(r)) is not None for c in r.get("ends", [])]
            for r in rows:
                if r.get("kind") == "uncovered" or occ.get(id(r)) is not None or "b" not in r:
                    continue
                bb = r["b"]
                ef = bb["edge"]
                if not len(ef.Cp) or (SOLVE and id(bb) in REMEAS):
                    continue
                e2 = ef.without(drop)
                if not CORNERS_LATE and e2 is ef:
                    continue  # its row already holds the corners
                if not len(e2.Cp):
                    continue  # no own corner: the corner-free measure stands
                v2, sm2 = (bb["v"], bb["misfit"]) if e2 is ef else e2.best()[:2]
                gap2 = e2.still_gap(*still_pts, smin=sm2)
                testable = e2.still_cost < 1e8
                mv2 = testable and gap2 > CHI(1) * EDGE_TAIL**2
                stays2 = False
                if not mv2 and testable:
                    vb, qb = e2.beyond_still(still_pts)
                    stays2 = vb is not None and (qb - e2.still_cost) > CHI(1) * EDGE_TAIL**2
                if verbose:
                    print(f"   edge at ({r['c'][0]:.0f},{r['c'][1]:.0f}) {r['n']} px: its own end corners join ({len(e2.Cp)} of {len(ef.Cp)}): v {np.round(r['v'], 2)} -> {np.round(v2, 2)}, gap to still {gap2:.1f} -> {'MOVING' if mv2 else ('STILL' if stays2 else 'cannot tell')}")
                r.update(v=v2, misfit=sm2, gap=gap2, moving=mv2 and not r["shared"], raw_moving=mv2, run=e2, state="MOVING" if mv2 else ("STILL" if stays2 else "cannot tell"))
        for r in rows:
            r["occluded"] = occ.get(id(r))
            if r["occluded"] is not None:
                r["moving"] = False
                if draw is not None:
                    col = (160, 160, 160) if r["occluded"] == "?" else (0, 140, 255)  # grey: whose not known; orange: another piece's
                    for p in r["pts"]:
                        draw[int(round(p[1])), int(round(p[0]))] = col
    if SOLVE and a_lab_v in SOLVED_MOTION:
        # the solver's verdict: its motion (its own edges', or its neighbour's it moves with), read at this piece
        F, cF = SOLVED_MOTION[a_lab_v]
        if F is None:
            analyse_piece.verdict = "cannot tell"
            if verbose:
                print("   solver: its edges cannot tell -> STAYS (no evidence either way)")
            return None, rows
        if F[0] == "still":
            analyse_piece.verdict = "stays"
            if verbose:
                print("   solver: still")
            return None, rows
        _, v0, kw = joint_fit(F[1], cF)
        if ALONG_CONT:
            v0 = unfixed_out(F[1], v0, kw, cF, verbose)
        cq = all_pts.mean(0)
        rr = cq - cF
        vq = v0 + kw[0] * rr + kw[1] * np.array([-rr[1], rr[0]])
        dd_ = all_pts[::3] - cq
        disp = vq[None, :] + kw[0] * dd_ + kw[1] * np.stack([-dd_[:, 1], dd_[:, 0]], 1)
        sp0 = still_pts[0]
        far = still_far(all_pts[::3], disp, sp0)
        if far.max() <= STILL_PX:
            analyse_piece.verdict = "stays"
            if verbose:
                print(f"   solver: velocity {np.round(vq, 2)}: every outline point within {STILL_PX} px of a still shift -> STAYS")
            return None, rows
        analyse_piece.verdict = "moves"
        if verbose:
            print(f"   solver: velocity {np.round(vq, 2)}, scale {kw[0]:+.3f}, turn {kw[1]:+.3f}, from {len(F[1])} edges -> MOVES")
        return vq, rows
    mv = sorted([r for r in rows if r["moving"]], key=lambda r: -r["gap"])
    if not mv:
        st_n = sum(r["n"] for r in rows if r.get("state") == "STILL" and r.get("occluded") is None)
        analyse_piece.verdict = "stays" if st_n else "cannot tell"  # abstaining is not staying (user)
        if verbose:
            un_n = sum(r["n"] for r in rows if r.get("state") == "cannot tell" or (r.get("occluded") is not None and r.get("kind") != "uncovered"))
            print(f"   no moving edge: {st_n} px on edges that say it stays, {un_n} px on edges that cannot tell -> {'STAYS' if st_n else 'STAYS (no evidence either way)'}")
        return None, rows
    centre = all_pts.mean(0)
    ks = np.arange(-SCALE_MAX, SCALE_MAX + SCALE_STEP / 2, SCALE_STEP)

    def shifted(r, k):
        d = k * (r["c"] - centre) / GRID
        S = r["run"].S
        mx = (np.arange(S.shape[1])[None, :] + d[0]).astype(np.float32).repeat(S.shape[0], 0)
        my = (np.arange(S.shape[0])[:, None] + d[1]).astype(np.float32).repeat(S.shape[1], 1)
        return cv2.remap(S.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    def joint(members):
        """min over (v0, k, w) about the piece's centre of the members' summed cost, each pixel moved by
        v0 + k (x - c) + w J (x - c); the grid (translation, k shifting edge centres) finds the basin."""
        best = (np.inf, None, 0.0)
        for k in ks:
            tot = sum(shifted(r, k) for r in members) + (k / SIGMA_K) ** 2
            j = np.unravel_index(int(np.argmin(tot)), tot.shape)
            if tot[j] < best[0]:
                best = (float(tot[j]), np.array([members[0]["run"].vx[j], members[0]["run"].vy[j]], float), k)

        def f(X):
            tot = (X[:, 2] / SIGMA_K) ** 2 + (X[:, 3] / SIGMA_W) ** 2
            for r in members:
                tot = tot + (r["run"].exact_sim(X, centre) if r.get("kind") != "uncovered" else r["run"].exact(X[:, :2]))
            return tot

        x, mval = psearch(f, np.r_[best[1], best[2], 0.0], scale=[1, 1, 0.02, 0.02], lo=[-U, -U, -SCALE_MAX, -W_MAX], hi=[U, U, SCALE_MAX, W_MAX])
        return mval - sum(r["misfit"] for r in members), x[:2], (float(x[2]), float(x[3]))

    rest_o = sorted([r for r in rows if not r["moving"] and not r.get("shared") and r.get("occluded") is None and r.get("kind") != "uncovered"], key=lambda r: -r["n"])
    if TRIM:
        if verbose:
            print(f"   all {len(mv)} moving edges together, then the farthest beyond chance dropped:")
        kept, conflicts, cur_min, cur_v, (cur_k, cur_w) = trimmed_fit(mv, rest_o, centre, print if verbose else None)
        rest = []
    else:
        kept = [mv[0]]
        cur_min, cur_v, (cur_k, cur_w) = joint(kept)
        conflicts = []
        rest = mv[1:] + rest_o
    if verbose and not TRIM:
        print(f"   first edge at ({mv[0]['c'][0]:.0f},{mv[0]['c'][1]:.0f}) {mv[0]['n']} px: piece {np.round(cur_v, 2)} scale {cur_k:+.3f} turn {cur_w:+.3f}")
    for r in rest:
        mval, v, kw = joint(kept + [r])
        extra = mval - cur_min
        if extra > CHI(2) * EDGE_TAIL**2:
            conflicts.append((r, extra))
            if verbose:
                print(f"   CONFLICT edge at ({r['c'][0]:.0f},{r['c'][1]:.0f}) {r['n']} px: its own velocity {np.round(r['v'], 2)}, the piece so far {np.round(cur_v, 2)} scale {cur_k:+.3f} (extra misfit {extra:.1f}, allowed {CHI(2) * EDGE_TAIL**2:.1f})")
            continue
        kept.append(r)
        cur_min, cur_v, (cur_k, cur_w) = mval, v, kw
        if verbose:
            print(f"   joined edge at ({r['c'][0]:.0f},{r['c'][1]:.0f}) {r['n']} px: piece now {np.round(cur_v, 2)} scale {cur_k:+.3f} turn {cur_w:+.3f} (extra misfit {extra:.1f})")
    for r in rows:
        if r.get("shared"):
            mval, _, _ = joint(kept + [r])
            r["shared_extra"] = mval - cur_min
            if verbose:
                print(f"   shared edge at ({r['c'][0]:.0f},{r['c'][1]:.0f}) {r['n']} px with moving piece {r['outside']}: own velocity {np.round(r['v'], 2)}, extra misfit joining {r['shared_extra']:.1f} -> {'CONTRADICTS' if r['shared_extra'] > CHI(2) * EDGE_TAIL**2 else 'agrees'}")
    # a direction the kept edges do not fix (sd over a pixel): no motion along it (user)
    h_ = 0.05
    o9 = np.array([[0, 0], [h_, 0], [-h_, 0], [0, h_], [0, -h_], [h_, h_], [h_, -h_], [-h_, h_], [-h_, -h_]])
    X9 = np.c_[cur_v + o9, np.full(9, cur_k), np.full(9, cur_w)]
    cj = sum(r["run"].exact_sim(X9, centre) for r in kept)
    sxy = (cj[5] - cj[6] - cj[7] + cj[8]) / (4 * h_**2)
    Aj = 0.5 * np.array([[(cj[1] - 2 * cj[0] + cj[2]) / h_**2, sxy], [sxy, (cj[3] - 2 * cj[0] + cj[4]) / h_**2]])
    wj, Ej = np.linalg.eigh(Aj)
    for k_ in range(2):
        if wj[k_] <= 1.0:
            e = Ej[:, k_]
            if verbose:
                print(f"   direction {np.round(e, 2)} not fixed by the kept edges (sd {1 / np.sqrt(max(wj[k_], 1e-12)):.1f} px): no motion along it")
            cur_v = cur_v - e * (e @ cur_v)
    # under STILL_PX a frame, every outline point (scale included), is still (user)
    sp0 = still_pts[0]
    dd_ = all_pts[::3] - centre
    disp = cur_v[None, :] + cur_k * dd_ + cur_w * np.stack([-dd_[:, 1], dd_[:, 0]], 1)
    far = still_far(all_pts[::3], disp, sp0)
    if far.max() <= STILL_PX:
        if verbose:
            print(f"   piece velocity {np.round(cur_v, 2)}, scale {cur_k:+.3f}, turn {cur_w:+.3f}: every outline point within {STILL_PX} px of a still shift (largest {far.max():.2f}) -> STAYS")
        analyse_piece.verdict = "stays"
        return None, rows
    pro = con = 0
    for r in rows:
        vp = cur_v + cur_k * (r["c"] - centre)
        if r.get("kind") == "uncovered":
            r["run"].still_gap(*unc_still, smin=0.0, ref=vp)
            sc = r["run"].still_cost
        else:
            r["run"].still_gap(*still_pts, smin=0.0)
            sc = r["run"].still_cost
        X_ = np.array([[cur_v[0], cur_v[1], cur_k, cur_w]])
        d = sc - float((r["run"].exact_sim(X_, centre) if r.get("kind") != "uncovered" else r["run"].exact(vp))[0])
        r["d"] = d
        r["says"] = 0 if abs(d) <= CHI(1) or r.get("shared") or r.get("occluded") is not None else int(np.sign(d))
        pro += r["n"] * (r["says"] > 0)
        con += r["n"] * (r["says"] < 0)
    moves = pro > con
    if verbose:
        for r in rows:
            nm = "uncovered side" if r.get("kind") == "uncovered" else f"edge ({r['c'][0]:.0f},{r['c'][1]:.0f})"
            print(f"     vote {nm:22s} {r['n']:4d} px: staying costs {r['d']:+9.1f} more than the piece's motion -> {['stays', 'abstains', 'moves'][r['says'] + 1]}")
        print(f"   piece velocity {np.round(cur_v, 2)}, scale {cur_k:+.3f}, turn {cur_w:+.3f} rad per frame, from {len(kept)} edges, {len(conflicts)} in conflict, {len(splits)} split")
        print(f"   edges that can tell: {pro} px say it moves, {con} px say it stays ({sum(r['n'] for r in rows if r['says'] == 0)} px abstain) -> {'MOVES' if moves else 'STAYS'}")
    analyse_piece.verdict = "moves" if moves else ("stays" if con else "cannot tell")
    return (cur_v if moves else None), rows


def main():
    path, f = sys.argv[1], int(sys.argv[2])
    min_area = int(sys.argv[3]) if len(sys.argv) > 3 else 300
    out_png = sys.argv[4] if len(sys.argv) > 4 else None
    z = np.load(path)
    K = z["K"]
    R, t = z["flow_R"][f], z["flow_t"][f]
    nrm_g, hh = z["sensor_normal"][f - 1], float(z["sensor_height"][f - 1])
    H = K @ (R + np.outer(t, nrm_g) / hh) @ np.linalg.inv(K)
    now, then = z["noisy"][f], z["noisy"][f - 1]
    cache = {}
    sn, st, valid, _ = ER._frames(H, now, then, cache)
    lab = ER.partition(now, ER.noise_edges(sn), ER.MIN_TEST)
    if os.environ.get("FLAT", "1") == "1":  # join pieces with no colour change between them (on trial)
        lab = ER.merge_flat(lab, sn, cache["unit"])
    tg = z["target_alone"][f].astype(bool)
    fl = z["floor_prob"][f].astype(np.float32) if "floor_prob" in z.files and z["floor_prob"].ndim == 3 else None  # the floor network's map (online)
    cam = (K, (R, t, z["flow_cov"][f], (nrm_g, hh)))
    set_cam(K, z["sensor_normal"][f])
    draw = cv2.cvtColor(now, cv2.COLOR_RGB2BGR).copy()
    sel = [int(q) for q in np.unique(lab) if q > 0 and (lab == q).sum() >= min_area and (tg[lab == q].mean() >= 0.3 or os.environ.get("ALL"))]
    if os.environ.get("PIECES"):  # debug: report only these pieces (their neighbours still enter the passes)
        sel = [int(x) for x in os.environ["PIECES"].split(",")]
    nb = set()
    for q in sel:
        ring = (cv2.dilate((lab == q).astype(np.uint8), np.ones((2 * (R_OUT + 2) + 1,) * 2, np.uint8)) > 0) & (lab != q)
        nb |= {int(x) for x in np.unique(lab[ring]) if x > 0 and (lab == x).sum() >= min_area}

    def still_for(m):
        ys, xs = np.nonzero(m)
        sset = ER.still_set(cam, H, float(xs.mean()), float(ys.mean()), steps=24)
        return densify(*sset) if sset is not None else densify(np.zeros((1, 2)))

    moving = set()
    allq = sorted(set(sel) | nb)
    sts = {q: still_for(lab == q) for q in allq}
    nbr = {q: (lab == q, sts[q]) for q in allq}

    def still_here(u, v):
        s = ER.still_set(cam, H, u, v, steps=24)
        return densify(*s) if s is not None else None

    set_still(still_here, lambda u, v: ER.still_set(cam, H, u, v, steps=24))
    if SOLVE:
        solve_frame(lab, allq, nbr, (sn, st, valid, cache["unit"], fl), fl, verbose=os.environ.get("SOLVE_LOG", "1") == "1")
    if os.environ.get("SHARED", "1") == "1" and not ONE_PASS:
        for it in range(4):
            new = set()
            for q in allq:
                v, _ = analyse_piece(lab == q, sn, st, valid, cache["unit"], sts[q], verbose=False, lab=lab, moving_nb=moving - {q}, floor=fl, nbr=nbr)
                if v is not None:
                    new.add(q)
            print(f"pass {it + 1}: pieces judged moving {sorted(new)} (of {allq})", flush=True)
            if new == moving:
                break
            moving = new
    for q in sel:
        m = lab == q
        ys, xs = np.nonzero(m)
        print(f"piece {q}: {m.sum()} px, target share {tg[m].mean():.2f}")
        v, _ = analyse_piece(m, sn, st, valid, cache["unit"], still_for(m), draw, lab=lab, moving_nb=moving - {q}, floor=fl, nbr=nbr)
        if v is not None:
            c = np.array([xs.mean(), ys.mean()])
            cv2.arrowedLine(draw, tuple(np.round(c).astype(int)), tuple(np.round(c + 3 * v).astype(int)), (255, 255, 0), 1, tipLength=0.2)
    if out_png:
        cv2.imwrite(out_png, cv2.resize(draw, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))


if __name__ == "__main__":
    main()
