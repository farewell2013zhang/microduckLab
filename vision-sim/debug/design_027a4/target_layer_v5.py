"""Design check for 027a v5, sections 9-11: target whereabouts and claiming, as one recursion.

One model for every hidden thing: the target, each known other object that went out of sight, and
the anonymous unseen others. Same motion model (stopped / moving layers, behaviour changes with
Jeffreys hazards, speeds learned from the thing's own track as a Student-t over behaviour segments),
same observation (a footprint that should have been seen on visible background pays eps per sample),
same "outside the picture" state. Perception is ideal (scene ground truth); only the mathematics
is tested. Deterministic: no random numbers.

  python debug/design_027a4/target_layer_v5.py                 # all scenes
  python debug/design_027a4/target_layer_v5.py --sweep         # sensitivity to declared priors
  python debug/design_027a4/target_layer_v5.py --only NAME ... # some scenes, frame by frame
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

CELL = 4  # px, about one independent sample (l = 3.9 px)
W, H = 640 // CELL, 360 // CELL
ALPHA = 1e-3
FPS = 15.0
SIGMA_V = 0.3  # px, per-frame motion measurement error (ideal perception in this toy)
V_MAX = math.hypot(640, 360)  # px/frame: the picture diagonal per frame, the bound that cannot be wrong
# One frame of motion beyond the picture lands in the margin; anything further is "outside".
MARGIN = 0  # set from the largest speed layer in use (see Hidden.__init__): derived, not chosen
Z_ALPHA = 3.29  # two-sided normal quantile at alpha


def obj(i, kind, colour, x0, y0, x1, y1, z):
    return dict(id=i, kind=kind, colour=colour, rect=(x0, y0, x1, y1), z=z)


def label_map(objs):
    lab = np.zeros((H, W), np.int32)
    for o in sorted(objs, key=lambda o: o['z']):
        x0, y0, x1, y1 = [int(round(v / CELL)) for v in o['rect']]
        lab[max(0, y0):max(0, y1), max(0, x0):max(0, x1)] = o['id']
    return lab


def box(a, size):
    size = max(1, int(size))
    return cv2.boxFilter(a.astype(np.float32), -1, (size, size), normalize=False, borderType=cv2.BORDER_CONSTANT)


def student_t2(v, nu, scale):
    """Radial 2-D Student-t density (unnormalised over a grid of velocities is fine: we normalise)."""
    r2 = (np.asarray(v) ** 2).sum(-1) / (scale ** 2)
    return (1 + r2 / nu) ** (-(nu + 2) / 2)


# ----------------------------------------------------------------------------- behaviour learning

class Behaviour:
    """How a thing moves, learned from its own track. Velocity history is cut into behaviour
    segments where the velocity changes by more than measurement noise allows (Z(alpha) on the
    difference of two measurements); nu = number of segments, so a long steady walk counts once."""

    def __init__(self, prior_speed):
        self.segments = []  # mean velocity per segment
        self.current = []
        self.prior_speed = prior_speed
        # How often behaviour changes, learned (Jeffreys pseudo-counts): frames seen still / moving,
        # and how many of them ended in a change
        self.still_frames = self.moving_frames = 0
        self.starts = self.changes = 0

    def observe(self, v):
        v = np.asarray(v, float)
        if self.current and np.hypot(*(v - np.mean(self.current, 0))) > Z_ALPHA * math.sqrt(2) * SIGMA_V:
            was = np.mean(self.current, 0)
            if np.hypot(*was) <= Z_ALPHA * SIGMA_V:
                self.starts += 1
            else:
                self.changes += 1
            self.segments.append(was)
            self.current = []
        self.current.append(v)
        if np.hypot(*v) <= Z_ALPHA * SIGMA_V:
            self.still_frames += 1
        else:
            self.moving_frames += 1

    def merge(self, other):
        """Pool another track's counts into this one (anonymous others learn from all other tracks)."""
        self.still_frames += other.still_frames
        self.moving_frames += other.moving_frames
        self.starts += other.starts
        self.changes += other.changes

    parent = None  # population this thing belongs to: its counts fill in where the thing has none

    def _rate(self, events, frames, pe, pf):
        # own counts plus the population's, the population weighted down to one pseudo-observation
        # per own observation missing: with no own data the population decides; with much own data
        # the thing's own behaviour does (empirical-Bayes shrinkage, no extra constant)
        w = 1.0 / (1.0 + frames) if pf > 0 else 0.0
        return (events + w * pe + 0.5) / (frames + w * pf + 1)

    @property
    def h_start(self):
        p = self.parent
        return self._rate(self.starts, self.still_frames, p.starts if p else 0, p.still_frames if p else 0)

    @property
    def h_change(self):
        p = self.parent
        return self._rate(self.changes, self.moving_frames, p.changes if p else 0, p.moving_frames if p else 0)

    def all_segments(self):
        return self.segments + ([np.mean(self.current, 0)] if self.current else [])

    @property
    def nu(self):
        return max(1, len(self.all_segments()))

    @property
    def speed(self):
        segs = [np.hypot(*s) for s in self.all_segments() if np.hypot(*s) > Z_ALPHA * SIGMA_V]
        return max(segs) if segs else self.prior_speed

    @property
    def w_stop(self):
        segs = self.all_segments()
        n_stop = sum(1 for s in segs if np.hypot(*s) <= Z_ALPHA * SIGMA_V)
        return (n_stop + 0.5) / (len(segs) + 1)  # Jeffreys

    @property
    def last(self):
        return np.mean(self.current, 0) if self.current else np.zeros(2)

    @property
    def run_length(self):
        return len(self.current)


# ----------------------------------------------------------------------------- one hidden thing

class Hidden:
    """Belief over where one hidden thing is: S (stopped), V[b] (moving with velocity vb[b]), and
    `out` (outside the picture). Grids cover the picture plus a margin of one frame of the fastest
    layer. Mass is a probability (target, known others) or an expected count (anonymous others)."""

    def __init__(self, size_cells, behaviour: Behaviour, eps, pi_else, cell=CELL):
        self.s = size_cells
        self.b = behaviour
        self.eps = eps
        self.pi = pi_else
        self.cell = cell
        self.w, self.h = 640 // cell, 360 // cell
        self.make_layers()
        self.S = np.zeros((self.gh, self.gw), np.float32)
        self.V = np.zeros((len(self.vb), self.gh, self.gw), np.float32)
        self.out = 0.0
        self.absent = 0.0  # probability that this identity does not exist (known others only)

    returns, outside_frames = 0, 0  # pooled over every hidden thing: how often things come back in

    def h_return(self):
        return (Hidden.returns + 0.5) / (Hidden.outside_frames + 1)

    def make_layers(self):
        # log-spaced per axis from about the measurement noise up to V_MAX: fine where the thing
        # usually moves, still covering every possible speed (nothing truncated)
        lo = max(Z_ALPHA * SIGMA_V, self.b.speed / 4)
        n = 6
        ratio = (V_MAX / lo) ** (1 / (n - 1))
        axis = np.concatenate([-lo * ratio ** np.arange(n)[::-1], [0.0], lo * ratio ** np.arange(n)])
        vx, vy = np.meshgrid(axis, axis)
        self.vb = np.stack([vx.ravel(), vy.ravel()], 1)
        self.axis = axis
        # Margin: the shortest one-frame step that matters for re-entry is the thing's own usual
        # speed plus its footprint; faster layers leave to "outside" and come back from there.
        self.m = int(math.ceil((3 * self.b.speed + self.s * self.cell) / self.cell))
        self.gw, self.gh = self.w + 2 * self.m, self.h + 2 * self.m

    def total(self):
        return float(self.S.sum()) + float(self.V.sum()) + self.out

    def scale(self, f):
        self.S *= f
        self.V *= f
        self.out *= f

    def to_grid(self, a):
        """Picture-size array (at this grid's cell size) to grid."""
        g = np.zeros((self.gh, self.gw), a.dtype)
        g[self.m:self.m + self.h, self.m:self.m + self.w] = a
        return g

    def place(self, rect, vel, mass):
        cx = int(np.clip(round((rect[0] + rect[2]) / 2 / self.cell) + self.m, 0, self.gw - 1))
        cy = int(np.clip(round((rect[1] + rect[3]) / 2 / self.cell) + self.m, 0, self.gh - 1))
        if np.hypot(*vel) > Z_ALPHA * SIGMA_V:
            j = int(np.argmin(((self.vb - np.asarray(vel)) ** 2).sum(1)))
            self.V[j, cy, cx] += mass
        else:
            self.S[cy, cx] += mass

    def new_velocity_weights(self):
        w = student_t2(self.vb, self.b.nu, self.b.speed)
        w[np.argmin((self.vb ** 2).sum(1))] = 0  # "moving" layers only; stopping is S
        return (w / w.sum()).astype(np.float32)

    def predict(self, cam_shift_px=(0.0, 0.0)):
        if self.total() <= 0:
            return
        # camera: the whole picture moved; everything hidden in it moves the same way
        if cam_shift_px[0] or cam_shift_px[1]:
            M = np.float32([[1, 0, cam_shift_px[0] / self.cell], [0, 1, cam_shift_px[1] / self.cell]])
            before = float(self.S.sum()) + float(self.V.sum())
            self.S = cv2.warpAffine(self.S, M, (self.gw, self.gh), flags=cv2.INTER_LINEAR, borderValue=0)
            for b in range(len(self.vb)):
                if self.V[b].any():
                    self.V[b] = cv2.warpAffine(self.V[b], M, (self.gw, self.gh), flags=cv2.INTER_LINEAR, borderValue=0)
            self.out += max(0.0, before - float(self.S.sum()) - float(self.V.sum()))
        # behaviour changes at the rates learned from the thing's own track (Jeffreys pseudo-counts);
        # coming back from outside at the rate learned for leaving and returning (pooled)
        h_m = self.b.h_change
        h_s = self.b.h_start
        h_o = self.h_return()
        wn = self.new_velocity_weights()
        moving = self.V.sum(0)
        changed = moving * h_m  # a moving thing changes behaviour: stops, or takes a new velocity
        started = self.S * h_s
        S = self.S * (1 - h_s) + changed * self.b.w_stop
        V = self.V * (1 - h_m) + (started + changed * (1 - self.b.w_stop))[None] * wn[:, None, None]
        # outside: comes back in anywhere along the picture border (the world beyond is unknown)
        back = self.out * h_o
        self.out -= back
        if back > 0:
            ring = np.zeros((self.gh, self.gw), np.float32)
            ring[self.m - 1:self.m + self.h + 1, self.m - 1:self.m + self.w + 1] = 1
            ring[self.m:self.m + self.h, self.m:self.m + self.w] = 0
            V += (back * ring / ring.sum())[None] * wn[:, None, None]
        # move each layer one frame; whatever leaves the grid is outside
        before = float(V.sum())
        for b, v in enumerate(self.vb):
            if (v[0] or v[1]) and V[b].any():
                V[b] = cv2.warpAffine(V[b], np.float32([[1, 0, v[0] / self.cell], [0, 1, v[1] / self.cell]]), (self.gw, self.gh), flags=cv2.INTER_LINEAR, borderValue=0)
        left = max(0.0, before - float(V.sum()))
        # unexplained relocation: from mass not seen, to "somewhere unknown" = outside
        lost = self.pi * (float(S.sum()) + float(V.sum()))
        S *= (1 - self.pi)
        V *= (1 - self.pi)
        self.out += left + lost
        self.S, self.V = S, V

    def visible_penalty(self, bg_pic):
        """eps per footprint sample where the thing would be on visible background."""
        n_bg = box(self.to_grid(bg_pic.astype(np.uint8)), max(1, self.s - 2))
        return np.exp(n_bg * math.log(self.eps)).astype(np.float32), n_bg

    def observe(self, lam):
        self.S *= lam
        self.V *= lam[None]

    def explain(self, region_pic, n_bg):
        """Mass of this thing that would appear exactly as the new track `region`, and its motion
        composition (weights over S and the velocity layers) for the first-motion factor."""
        r = self.to_grid(region_pic.astype(np.uint8))
        n_out = float(region_pic.sum()) - box(r, self.s + 2)
        lam_k = (np.exp((n_bg + np.maximum(n_out, 0)) * math.log(self.eps)) * (box(r, self.s) > 0)).astype(np.float32)
        cS = float((self.S * lam_k).sum())
        cV = (self.V * lam_k[None]).sum((1, 2))
        return cS + float(cV.sum()), cS, cV

    def remove_explained(self, region_pic, n_bg, p):
        """Thing became visible as the new track with probability p: remove that share where it fits."""
        if p <= 0:
            return
        r = self.to_grid(region_pic.astype(np.uint8))
        n_out = float(region_pic.sum()) - box(r, self.s + 2)
        lam_k = (np.exp((n_bg + np.maximum(n_out, 0)) * math.log(self.eps)) * (box(r, self.s) > 0)).astype(np.float32)
        tot = float((self.S * lam_k).sum() + (self.V * lam_k[None]).sum())
        if tot <= 0:
            return
        f = min(1.0, p * (float(self.S.sum()) + float(self.V.sum()) + self.out) / tot)
        self.S -= self.S * lam_k * f
        self.V -= self.V * lam_k[None] * f

    def motion_density(self, v, cS, cV, tot):
        """p(first measured velocity | this thing), from its composition at birth."""
        if tot <= 0:
            return 0.0
        var_m = 2 * SIGMA_V ** 2
        def n2(mu, var):
            d = np.subtract(v, mu)
            return math.exp(-0.5 * float(d @ d) / var) / (2 * math.pi * var)
        p = cS / tot * n2((0, 0), var_m)
        widths = np.gradient(self.axis)
        for b, w in enumerate(cV):
            if w > 0:
                ix, iy = b % len(self.axis), b // len(self.axis)
                var = var_m + (widths[ix] ** 2 + widths[iy] ** 2) / 12
                p += w / tot * n2(self.vb[b], var)
        return p


# ----------------------------------------------------------------------------- the target layer

class TargetLayer:
    def __init__(self, target_size_px, eps_out=0.05, pi_else=1e-3, pseudo=0.5, prior_density=0.5):
        self.s = max(3, int(round(target_size_px / CELL)))
        self.eps = eps_out
        self.pi = pi_else
        self.pseudo = pseudo
        self.prior_density = prior_density  # unseen others per picture area before any is seen (Jeffreys 1/2)
        self.T = {}  # track id -> P(it is the target), read from W
        self.W = {}  # track id -> {identity: probability}
        self.W_prior = {}
        self.target_beh = Behaviour(prior_speed=3 * SIGMA_V)
        self.population = Behaviour(prior_speed=V_MAX / 2)  # every track pooled
        self.hidden = Hidden(self.s, self.target_beh, eps_out, pi_else)
        self.known = {}  # track id of an ended other track -> (Hidden, colour)
        self.other_beh = Behaviour(prior_speed=V_MAX / 2)  # pooled over other tracks
        self.target_beh.parent = self.population
        self.anon = None  # Hidden for anonymous unseen others (coarse), made at start
        self.track_of, self.next_track, self.frames = {}, 1, 0
        Hidden.returns, Hidden.outside_frames = 0, 0
        self.beh = {}  # track id -> Behaviour of that track
        self.colour, self.size_seen = {}, []
        self.target_colour = None
        self.claimed = None
        self.origin = {}
        self.n_others, self.n_look = 0, 0
        self.last = {}

    def n_seen_others(self):
        return sum(1 for t in self.colour if t not in self.T or self.T.get(t, 0) < 0.5) - 1 + (0 if self.T else 1)

    def rho(self):
        return (self.n_look + self.pseudo) / (self.n_others + 2 * self.pseudo)

    def appearance(self, colour):
        """p(appearance | target) and p(appearance | some other thing), as a pair. Other things:
        a lookalike with probability rho, else one of the colours seen in the scene (Laplace)."""
        p_t = 1.0 if colour == self.target_colour else 0.0
        seen = list(self.colour.values()) + [colour]
        n_colours = len(set(seen)) + 1  # +1: a colour not seen yet
        p_g = 1.0 / n_colours
        r = self.rho()
        return p_t, r * p_t + (1 - r) * p_g

    def start(self, target_obj, objs, cam=(0.0, 0.0)):
        tid = self.new_track(target_obj['id'])
        self.T[tid] = 1.0
        self.W[tid] = {'t': 1.0}
        self.target_colour = target_obj['colour']
        self.colour[tid] = target_obj['colour']
        # anonymous others: coarse (2 cells), expected count; a priori half an object per picture
        # area wherever nothing is seen (covered, or outside)
        size = self.s // 2 or 1
        self.anon = Hidden(max(2, size), self.other_beh, self.eps, self.pi, cell=CELL * 2)
        lab = label_map(objs)
        covered = cv2.resize((lab != 0).astype(np.uint8), (self.anon.w, self.anon.h), interpolation=cv2.INTER_NEAREST) > 0
        own = cv2.resize((lab == target_obj['id']).astype(np.uint8), (self.anon.w, self.anon.h), interpolation=cv2.INTER_NEAREST) > 0
        dens = self.prior_density / (self.anon.w * self.anon.h)
        self.anon.S += self.anon.to_grid((covered & ~own).astype(np.float32)) * dens
        self.anon.out = self.prior_density  # as many again outside the picture

    def new_track(self, oid):
        tid = self.next_track
        self.next_track += 1
        self.track_of[oid] = tid
        self.beh[tid] = Behaviour(prior_speed=V_MAX / 2)
        self.beh[tid].parent = self.population
        return tid

    # ---- identities: every visible track k has a distribution W[k] over who it is: the target
    # ('t'), a known other thing that went out of sight (('k', j)), or an anonymous other ('a').
    # Each identity is one thing: it is one track or still hidden. The anonymous one has no limit.

    def identities(self):
        return ['t'] + [('k', j) for j in self.known]

    def hidden_of(self, e):
        return self.hidden if e == 't' else self.known[e[1]][0]

    def joint(self, births=(), free=None):
        """Exact marginals over who is who, this frame. A hypothesis assigns every visible track one
        identity, each identity (the target, each known other) to at most one track; its weight is
        the product of the tracks' evidence for their identities times, for every identity left
        unassigned, the mass it still has hidden. The anonymous identity can be used any number of
        times. Between frames the marginals are carried (assumed-density filtering): an existing
        track's row is last frame's marginals times this frame's new evidence; an identity left
        unassigned and a new track's entry are weighted so that the identity's prior of being hidden
        is counted exactly once (see D_e below)."""
        cols = self.identities()
        free = free or {}
        births = set(births)
        # D_e: the probability, from the carried rows, that no existing track is e. Where existing
        # rows already carry e's prior of being hidden, a new track's entry is divided by it and an
        # unassigned e contributes only this frame's evidence; where no row mentions e, its prior
        # comes in directly (D_e = 1). In general: new entry = m / D_e, unassigned = h_after / D_e
        # (checked against the exact posterior for no row and for one row mentioning e).
        # D_e from last frame's marginals (the prior), not from rows already multiplied by this
        # frame's new evidence
        D = {e: 1.0 for e in cols}
        for k, row in (self.W_prior or {}).items():
            if k in births or k not in self.W:
                continue
            for e in cols:
                if e in row:
                    D[e] *= max(0.0, 1.0 - row[e])
        # unassigned: the identity is hidden, or (a known other) does not exist at all
        hid = {e: ((self.hidden_of(e).total() + self.hidden_of(e).absent) / D[e] if D[e] > 0 else 0.0) for e in cols}
        for k in births:
            for e in cols:
                if e in self.W[k]:
                    self.W[k][e] = self.W[k][e] / D[e] if D[e] > 0 else 0.0
        tracks = list(self.W)
        # Scaling a track's row by a constant changes nothing (every hypothesis takes exactly one
        # entry from it): rows are scaled to a maximum of 1, which keeps the numbers representable.
        # A row that nothing explains (all weights underflowed, e.g. a cover dropped in) is "other".
        for k in tracks:
            m = max(self.W[k].values(), default=0.0)
            self.W[k] = {e: w / m for e, w in self.W[k].items()} if m > 0 else {'a': 1.0}
        cand = {k: [e for e, w in self.W[k].items() if w > 0] or ['a'] for k in tracks}
        marg = {k: {e: 0.0 for e in cand[k]} for k in tracks}
        unused = {e: 0.0 for e in cols}
        total = [0.0]
        order = sorted(tracks, key=lambda k: len(cand[k]))

        def walk(i, used, weight, picks):
            if weight <= 0:
                return
            if i == len(order):
                w = weight
                for e in cols:
                    if e not in used:
                        w *= hid[e]
                if w <= 0:
                    return
                total[0] += w
                for k, e in picks:
                    marg[k][e] += w
                for e in cols:
                    if e not in used:
                        unused[e] += w
                return
            k = order[i]
            for e in cand[k]:
                if e != 'a' and e in used:
                    continue
                walk(i + 1, used | ({e} if e != 'a' else set()), weight * self.W[k][e], picks + [(k, e)])

        walk(0, frozenset(), 1.0, [])
        if total[0] <= 0:
            return
        for k in tracks:
            self.W[k] = {e: w / total[0] for e, w in marg[k].items() if w > 0} or {'a': 1.0}
        for e in cols:
            h = self.hidden_of(e)
            # unassigned mass splits between hidden and absent in proportion to their weights
            u = unused[e] / total[0]
            denom = h.total() + h.absent
            if denom > 0:
                f_h = h.total() / denom
                if h.total() > 0:
                    h.scale(u * f_h / h.total())
                h.absent = u * (1 - f_h)
        self.T = {k: row.get('t', 0.0) for k, row in self.W.items()}

    def update(self, objs, prev_objs, cam=(0.0, 0.0)):
        self.frames += 1
        # last frame's marginals: the prior for this frame (before any of this frame's evidence)
        self.W_prior = {k: dict(r) for k, r in self.W.items()}
        lab, prev_lab = label_map(objs), label_map(prev_objs)
        visible = {o['id']: o for o in objs if (lab == o['id']).any()}
        prev_visible = {o['id']: o for o in prev_objs if (prev_lab == o['id']).any()}
        # 1. tracks that ended: each identity's share goes back to that identity's hidden belief;
        #    the anonymous share becomes a new known other (it has been seen now)
        for oid, o in prev_visible.items():
            if oid not in visible and oid in self.track_of:
                tid = self.track_of.pop(oid)
                rect, vel = self.last.get(tid, (o['rect'], (0.0, 0.0)))
                row = self.W.pop(tid, {'a': 1.0})
                self.T.pop(tid, None)
                for e, w in row.items():
                    if w <= 0:
                        continue
                    if e == 'a':
                        # a new identity: it exists only in the worlds where this track was something
                        # else (mass w); in the others it does not exist at all (mass 1 - w)
                        hk = Hidden(max(3, int(round((rect[2] - rect[0]) / CELL))), self.beh[tid], self.eps, self.pi)
                        hk.place(rect, vel, w)
                        hk.absent = 1.0 - w
                        self.known[tid] = (hk, self.colour.get(tid))
                    else:
                        self.hidden_of(e).place(rect, vel, w)
        # 2. predict every hidden thing (camera compensated)
        for hk in [self.hidden, self.anon] + [k for k, _ in self.known.values()]:
            hk.predict(cam)
        self.anon.out = max(self.anon.out, self.prior_density)
        # 3. observe: where background is seen, nothing hidden is there
        bg = lab == 0
        bg_coarse = cv2.resize(bg.astype(np.uint8), (self.anon.w, self.anon.h), interpolation=cv2.INTER_AREA) > 0.5
        pen = {e: self.hidden_of(e).visible_penalty(bg) for e in self.identities()}
        lam_a, nbg_a = self.anon.visible_penalty(bg_coarse)
        # 4. new tracks: how much of each identity would appear exactly as it
        new = [(self.new_track(oid), oid, o) for oid, o in visible.items() if oid not in self.track_of]
        Hidden.outside_frames += 1
        births = []
        for tid, oid, o in new:
            region = lab == oid
            if region[0, :].any() or region[-1, :].any() or region[:, 0].any() or region[:, -1].any():
                Hidden.returns += 1  # something came in through the picture border
            self.colour[tid] = o['colour']
            p_t_app, p_o_app = self.appearance(o['colour'])
            row, comp = {}, {}
            for e in self.identities():
                h = self.hidden_of(e)
                col = self.target_colour if e == 't' else self.known[e[1]][1]
                app = p_t_app if e == 't' else (1.0 if col == o['colour'] else 0.0)
                m, cS, cV = h.explain(region, pen[e][1])
                row[e] = m * app
                comp[e] = (cS, cV)
            region_c = cv2.resize(region.astype(np.uint8), (self.anon.w, self.anon.h), interpolation=cv2.INTER_NEAREST) > 0
            if not region_c.any():
                region_c = cv2.resize(region.astype(np.uint8), (self.anon.w, self.anon.h), interpolation=cv2.INTER_AREA) > 0
            m_a, cS_a, cV_a = self.anon.explain(region_c, nbg_a)
            m_a *= p_o_app * (self.n_seen_others() + 0.5) / self.prior_density
            missed = self.eps ** float(region.sum()) * p_o_app  # there all along, never detected
            row['a'] = m_a + missed
            comp['a'] = (cS_a, cV_a, m_a, missed)
            self.W[tid] = row
            self.origin[tid] = dict(comp=comp, region=region, region_c=region_c)
            births.append(tid)
        free = {e: self.hidden_of(e).total() for e in self.identities()}  # before this frame's look
        for e in self.identities():
            self.hidden_of(e).observe(pen[e][0])
        self.anon.observe(lam_a)
        # 5. first motion of a new track, for every identity it might be
        for tid in list(self.W):
            oid = next((x for x, t in self.track_of.items() if t == tid), None)
            org = self.origin.get(tid)
            if oid is None or org is None or org.get('done') or oid not in visible or oid not in prev_visible:
                continue
            v = np.subtract(visible[oid]['rect'][:2], prev_visible[oid]['rect'][:2]).astype(float) - np.asarray(cam)
            row = self.W[tid]
            for e in list(row):
                if e == 'a':
                    cS_a, cV_a, m_a, missed = org['comp']['a']
                    d = 0.0
                    tot = m_a + missed
                    if m_a > 0:
                        d += m_a / tot * self.anon.motion_density(v, cS_a, cV_a, cS_a + float(np.sum(cV_a)))
                    if missed > 0:  # missed thing: it was standing there unseen
                        d += missed / tot * math.exp(-0.5 * float(v @ v) / (2 * SIGMA_V ** 2)) / (2 * math.pi * 2 * SIGMA_V ** 2)
                    row[e] *= d
                elif e in org['comp']:
                    cS, cV = org['comp'][e]
                    row[e] *= self.hidden_of(e).motion_density(v, cS, cV, cS + float(np.sum(cV)))
            org['done'] = True
        # 6. who is who: one joint solution over all visible tracks and identities
        # No mass is taken out of an identity's hidden belief before solving: in the hypotheses where
        # the new track is something else, the identity may well be hidden right behind it. The joint
        # solution weighs "assigned" against "still hidden" itself.
        self.joint(births, free)
        for tid in births:
            p_t = self.T.get(tid, 0.0)
            o = visible[next(x for x, t in self.track_of.items() if t == tid)]
            if self.W[tid].get('a', 0) > 0:
                self.anon.remove_explained(self.origin[tid]['region_c'], nbg_a, self.W[tid]['a'])
            self.n_others += 1 if p_t < 0.5 else 0
            self.n_look += 1 if (p_t < 0.5 and o['colour'] == self.target_colour) else 0
        # 7. learning: each track's own behaviour; the target's from tracks that are likely it
        for oid, o in visible.items():
            tid = self.track_of[oid]
            if oid in prev_visible:
                v = np.subtract(o['rect'][:2], prev_visible[oid]['rect'][:2]).astype(float) - np.asarray(cam)
                self.beh[tid].observe(v)
                self.population.observe(v)
                if self.T.get(tid, 0) >= 0.5:
                    self.target_beh.observe(v)
                else:
                    self.other_beh.observe(v)
            else:
                v = np.zeros(2)
            self.last[tid] = (o['rect'], tuple(v))
        self.claim()
        return visible

    def claim(self):
        best = max(self.T.items(), key=lambda kv: kv[1], default=(None, 0.0))
        if self.claimed is not None:
            p = self.T.get(self.claimed, 0.0)
            if p < 0.5 or p < self.hidden.total() or (best[0] != self.claimed and best[1] > p):
                self.claimed = None
        if best[0] is not None and best[1] >= 1 - ALPHA:
            self.claimed = best[0]

    def outside_picture(self):
        """Target mass not inside the picture: the outside state plus the grid margin."""
        h = self.hidden
        inside = float(h.S[h.m:h.m + h.h, h.m:h.m + h.w].sum()) + float(h.V[:, h.m:h.m + h.h, h.m:h.m + h.w].sum())
        return h.total() - inside

    @property
    def lost(self):
        """Target out of the picture (or unexplained, which is folded into outside), with confidence:
        the outer tracker may take a new target."""
        return self.outside_picture() >= 1 - ALPHA


# ----------------------------------------------------------------------------- scenes

def video1(k):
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
    out = []
    tx = 100 + 4 * (k + 1)
    if k < 25:
        out.append(obj(1, 'target', 'green', tx, 150, tx + 40, 190, 1))
    if k >= 27:
        out.append(obj(2, 'cube', 'green', 224, 150, 264, 190, 1))
        out.append(obj(3, 'cube', 'green', 274, 125, 314, 165, 1))
    return out


def video3_phys(gap):
    def scene(k):
        out = []
        tx = min(100 + 4 * (k + 1), 240)
        out.append(obj(1, 'target', 'green', tx, 150, tx + 40, 190, 1))
        out.append(obj(3, 'cover', 'blue', 220, 120, 300, 220, 2))
        x2 = 300 + gap
        out.append(obj(2, 'cube', 'green', x2 + 20, 150, x2 + 60, 190, 1))
        if k < 60:
            out.append(obj(4, 'cover', 'blue', x2, 120, x2 + 80, 220, 2))
        return out
    return scene


def video5(k):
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
    out = []
    tx = min(150 + 6 * (k + 1), 264)
    out.append(obj(1, 'target', 'green', tx, 150, tx + 40, 190, 1))
    if k >= 19:
        cy = 130 if k < 29 else 130 - 20 * (k - 28)
        if cy > -80:
            out.append(obj(3, 'cover', 'blue', 240, cy, 320, cy + 80, 2))
    return out


def load_review_scenes():
    """The fourth reviewer's scenes (review4/scenes.py), run against this model."""
    sys.path.insert(0, str(Path(__file__).parent / 'review4'))
    sys.modules['toy'] = sys.modules[__name__]  # their scenes import obj / t_stop / video5 from 'toy'
    import scenes as rs
    out = {}
    for name, (fn, n, expect) in rs.NEW.items():
        if name == 'pan_tstop':
            # give the layer the camera motion (the real system has it from the gyro / head pose)
            out[name] = ((lambda f: (lambda k: (f(k), (-3.0, 0.0))))(fn), n, expect + ' (camera motion given)')
        else:
            out[name] = (fn, n, expect)
    return out


SCENES = {
    'video1': (video1, 45, 'cube never claimed'),
    'video2_deleted': (video2_deleted, 70, 'cube never claimed'),
    'video3_deleted': (video3_deleted, 60, 'cubes never claimed'),
    "video3' gap 30": (video3_phys(30), 90, 'cube never claimed'),
    "video3' gap 0": (video3_phys(0), 90, 'ambiguous (A): no claim'),
    'video5 teleport': (video5, 60, 'C never; target re-claimed (reviewer: a human would)'),
    "video5' physical": (video5_phys, 45, 'C never; target re-claimed'),
    't_stop': (t_stop, 60, 'target re-claimed'),
}


def run(name, scene, frames, expect, priors, verbose):
    def at(k):
        r = scene(k)
        return r if isinstance(r, tuple) else (r, (0.0, 0.0))
    objs0, _ = at(-1)
    target = next(o for o in objs0 if o['kind'] == 'target')
    tl = TargetLayer(target['rect'][2] - target['rect'][0], **priors)
    tl.start(target, objs0)
    prev, kinds, ms = objs0, {}, []
    worst, other_claims, tgt_claim, tgt_vis, lost_frames = 0.0, 0, 0, 0, 0
    rows = []
    for k in range(frames):
        objs, cam = at(k)
        t0 = time.perf_counter()
        visible = tl.update(objs, prev, cam)
        ms.append((time.perf_counter() - t0) * 1000)
        for oid, o in visible.items():
            kinds[tl.track_of[oid]] = o['kind']
        p_t = max([m for t, m in tl.T.items() if kinds.get(t) == 'target'], default=0.0)
        p_o = max([m for t, m in tl.T.items() if kinds.get(t) != 'target'], default=0.0)
        worst = max(worst, p_o)
        ck = kinds.get(tl.claimed) if tl.claimed else None
        tv = any(o['kind'] == 'target' for o in visible.values())
        tgt_vis += tv
        tgt_claim += ck == 'target'
        other_claims += ck not in (None, 'target')
        lost_frames += tl.lost
        rows.append((k, p_t, p_o, tl.hidden.total(), tl.outside_picture(), ck))
        prev = objs
    if verbose:
        print(f'== {name}: {expect}')
        for k, p_t, p_o, hid, out, ck in rows:
            if k % 5 == 0 or (k and rows[k - 1][5] != ck):
                print(f'   f{k:4d}  P(target track) {p_t:.4f}  max P(other track) {p_o:.2e}  hidden {hid:.3f} (outside {out:.3f})  claimed: {ck}')
    return dict(worst=worst, other=other_claims, tgt=tgt_claim, vis=tgt_vis, ms=float(np.median(ms)), ms_max=float(max(ms)), lost=lost_frames)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sweep', action='store_true')
    ap.add_argument('--only', nargs='*')
    args = ap.parse_args()
    scenes = dict(SCENES)
    scenes.update(load_review_scenes())
    if args.only:
        scenes = {k: v for k, v in scenes.items() if k in args.only}
    base = dict(eps_out=0.05, pi_else=1e-3, pseudo=0.5, prior_density=0.5)
    if not args.sweep:
        for name, (fn, n, expect) in scenes.items():
            r = run(name, fn, n, expect, base, verbose=bool(args.only))
            print(f'{name:24s} | {expect}\n{"":24s} | claims of a non-target: {r["other"]} frames (max P {r["worst"]:.2e}); '
                  f'target claimed {r["tgt"]}/{r["vis"]} frames it is visible; "lost" {r["lost"]} frames; {r["ms"]:.0f} ms/frame median, {r["ms_max"]:.0f} max', flush=True)
        return
    print('sensitivity: each declared prior 10x down and up, the others at their default')
    for key, values in [('eps_out', [0.005, 0.3]), ('pi_else', [1e-4, 1e-2]), ('pseudo', [0.05, 5.0]), ('prior_density', [0.05, 5.0])]:
        for v in values:
            pr = dict(base, **{key: v})
            cells = []
            for name, (fn, n, expect) in scenes.items():
                if name == 'long_hide_1500':
                    continue  # too long for a sweep; run once on its own
                r = run(name, fn, n, expect, pr, verbose=False)
                cells.append(f'{name}: other {r["other"]} tgt {r["tgt"]}/{r["vis"]}')
            print(f'{key}={v}: ' + ' | '.join(cells), flush=True)


if __name__ == '__main__':
    main()
