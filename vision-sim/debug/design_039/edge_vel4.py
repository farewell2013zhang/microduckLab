"""Moving edges along each piece's outline, straight or curved (user, 2026-11-10). Fourth version.

New in v4:
- Each point's normal carries its own angle error sigma_theta (structure tensor: lam1 lam2 / ((lam1-lam2)^2 Neff)).
  A velocity v predicts the normal shift n.v + delta (t.v) for a normal off by delta, so a point's cost at v is
  min over delta of chi(n.v + delta t.v) + delta^2 / sigma_theta^2. Noise-level wobble of a straight edge's
  normals then fixes nothing along it, and a corner's or T-junction's points (lam2 ~ lam1) fix little at all.
- The trailing side is read in 2-D for the whole piece (user, 2026-11-10: the corners of the top and bottom
  edges next to the trailing edge, uncovered this frame, are motion evidence too): every pixel just outside
  the piece now whose earlier-frame pixel, under shift d, was the piece's colour while it is not the piece now
  contradicts d. Its sum over a velocity grid is one more voter, beside the edges.

An outline point gives a cost curve over its motion along its own normal (the aperture problem hides the
motion along the outline). An edge is a run of outline points, at least 8 px long, that one velocity explains:
the run's cost over velocities is the sum of its points' curves read at n_i . v. That sum is not reduced to
one number per point, so a curved run, whose normals turn, fixes both directions, and a straight one fixes
one. (v2 pooled neighbours before fitting, which a curve's turning normals break: a ball moving 38 px a frame.)

Corners: the outline smoothed over 7 points cuts a corner by about a pixel; on a smooth curve it stays within
a fraction of a pixel. A point whose support (smoothing half-width each side) holds such a cut reads two faces
and is left out.

An edge moves if no still shift (still_set: any depth, a still thing's reflection beyond the floor included)
explains its points as well as its own velocity does, by more than the calibrated tail (edge_calib3.py).
Then one by one: the surest moving edge first, the next ones added if they agree, conflicts recorded.
Analysis only; truth only labels the printout.

  python debug/design_039/edge_vel3.py file.npz frame [min_area] [drawing.png]   (ALL=1: every piece)
"""

import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import edge_regions as ER  # noqa: E402
import motion_evidence as ME  # noqa: E402

R_IN, R_OUT = 3, 2  # profile: inside the piece to just beyond its outline
U, STEP = 40.0, 0.25  # normal shifts searched per point (a ball crosses 38 px a frame: tile_fast)
GRID = 1.0  # velocity grid (px) for a run's summed cost, refined by a parabola
SMOOTH = 3  # outline smoothing half-width (points)
MIN_EDGE = 8  # px (user)
SCALE_MAX, SCALE_STEP = 0.15, 0.005  # growth per frame searched (a ball nearing fast grows a few % a frame)
CORNER_CUT = 1.0  # px: the smoothed outline leaves the raw one by a pixel or more only at a corner
POINT_CORR = ME.CORR_LEN / np.sqrt(np.pi)  # outline points sharing one blurred pixel's evidence (1-D)
EDGE_TAIL = float(os.environ.get("EDGE_TAIL", "1.0"))  # per edge at the noise model; false matches are outvoted by the piece's other edges  # calibrated by edge_calib3.py (99.9 % / normal's 3.29)
_CHI_CACHE = {}


def CHI(k):
    """ME.chi2_level at ALPHA, k degrees of freedom (cached: an 80-step bisection each call)."""
    k = max(int(round(k)), 1)
    if k not in _CHI_CACHE:
        _CHI_CACHE[k] = ME.chi2_level(ME.ALPHA, k)
    return _CHI_CACHE[k]
US = np.arange(-U, U + STEP / 2, STEP)
D2 = (US[:, None] - US[None, :]) ** 2
BS = np.r_[0.0, np.geomspace(STEP / 4, 2 * U, 40)]  # widths of a point's curve the normal's error may cause (px)
LOG_BS = np.log(BS[1:])
S_MIN_M = float(os.environ.get("S_MIN_M", "0.05"))  # smallest thing to track (m): beyond f S / MIN_EDGE it spans no edge
STILL_PX = float(os.environ.get("STILL_PX", "1.0"))  # under a pixel a frame counts as still (user; layered model's STILL_PX)
SIGMA_K = float(os.environ.get("SIGMA_K", "0.05"))  # growth per frame (prior; a ball nearing fast grows a few %)
SIGMA_OMEGA = float(os.environ.get("SIGMA_OMEGA", "0.05"))  # rad per frame an edge may turn by itself (prior; to be measured)


def bil(img, xs, ys):
    xs, ys = np.asarray(xs, np.float32).ravel(), np.asarray(ys, np.float32).ravel()
    out = [cv2.remap(img, xs[None, i : i + 30000], ys[None, i : i + 30000], cv2.INTER_LINEAR)[0] for i in range(0, len(xs), 30000)]
    return np.concatenate(out) if out else np.zeros((0,) + img.shape[2:], np.float32)


def tensor(img):
    """The image's structure tensor (gradient outer products summed over channels, smoothed over the blur's
    width): at an edge its main axis is the edge's normal, measured on the picture's sub-pixel shading
    rather than on the outline's pixel staircase (walker f17: a slightly sloping top edge, its staircase
    normals wobbling by up to 12 deg, read as fixing the motion along the edge)."""
    f = img.astype(np.float32)
    gx = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3)
    J = [cv2.GaussianBlur(x.sum(-1) if x.ndim == 3 else x, (0, 0), TENSOR_SIGMA) for x in (gx * gx, gx * gy, gy * gy)]
    return np.stack(J, -1)


TENSOR_SIGMA = 1.5


def _tensor_neff():
    """How many independent gradient samples the tensor's window holds (Sobel's own overlap, the Gaussian's
    weights, three channels): for pure noise, a gradient product's sum is chi^2-like, so Neff = 2 mean^2 / var.
    Measured once on white noise rather than assumed."""
    rng = np.random.default_rng(0)
    J = tensor(rng.normal(0, 1, (256, 256, 3)).astype(np.float32))[20:-20, 20:-20, 0]
    return float(2 * J.mean() ** 2 / J.var())


NEFF = _tensor_neff()


def normal_sigma(J):
    """The normal angle's error (rad) from the tensor (l1 >= l2), r = l2 / l1:
    - random: the main axis of Neff noisy gradients varies by l1 l2 / ((l1 - l2)^2 Neff);
    - bias: l2 may instead be a second structure in the window (a T-junction, a corner's other side blurred
      in), which turns the axis rather than shaking it: by about r cot(D) for one at angle D, at worst
      sqrt(r) over D (walker f17: a bottom edge's normal 8 deg off at a T-junction, the random part 2 deg).
    Which of the two l2 is cannot be told from one window, so both: variance r / (1 - r)^2 (1 + 1 / Neff).
    A clean edge about 2 deg; where two directions meet, nothing is known of the angle."""
    tr = J[:, 0] + J[:, 2]
    disc = np.sqrt(np.maximum((J[:, 0] - J[:, 2]) ** 2 / 4 + J[:, 1] ** 2, 0))
    l1, l2 = tr / 2 + disc, np.maximum(tr / 2 - disc, 0)
    var = l1 * l2 / np.maximum((l1 - l2) ** 2, 1e-12) * (1 + 1 / NEFF)
    return np.minimum(np.sqrt(var), np.pi / 2)


def outline(mask, J=None):
    """Each outer contour: smoothed points, outward normals, which points are clear of corners, and each
    normal's angle error (rad; the tensor's, or a quarter turn without one)."""
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = []
    k = 2 * SMOOTH + 1
    for c in cs:
        p = c[:, 0, :].astype(float)
        if len(p) < 2 * MIN_EDGE:
            continue
        sm = np.stack([np.convolve(np.r_[p[-SMOOTH:, j], p[:, j], p[:SMOOTH, j]], np.ones(k) / k, "valid") for j in range(2)], 1)
        tang = np.roll(sm, -2, 0) - np.roll(sm, 2, 0)
        tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-9)
        nrm = np.stack([tang[:, 1], -tang[:, 0]], 1)
        probe = np.round(sm + 2.5 * nrm).astype(int)
        h, w = mask.shape
        inside = mask[np.clip(probe[:, 1], 0, h - 1), np.clip(probe[:, 0], 0, w - 1)] > 0
        nrm[inside] *= -1  # outward
        sig_t = np.full(len(p), np.pi / 2)
        if J is not None:
            j = bil(J, sm[:, 0], sm[:, 1]).reshape(-1, 3)
            sig_t = normal_sigma(j)
            ang = 0.5 * np.arctan2(2 * j[:, 1], j[:, 0] - j[:, 2])
            g = np.stack([np.cos(ang), np.sin(ang)], 1)
            strong = (j[:, 0] + j[:, 2]) > 0
            g *= np.sign((g * nrm).sum(1))[:, None]  # outward, as the outline says
            nrm = np.where(strong[:, None], g, nrm)
        cut = np.linalg.norm(sm - p, axis=1)
        # A corner's neighbours take no part in the velocity (user, 2026-11-10: their profiles read two faces;
        # with them, walker f21's side-face bottom edge said v_y 7); but an edge's length is counted with them,
        # corner to corner (edges())
        span = int(os.environ.get("CORNER_SPAN", str(SMOOTH)))
        near_cut = np.zeros(len(p), bool)
        for s in range(-span, span + 1):
            near_cut |= np.roll(cut >= CORNER_CUT, s)
        # how far the outline runs on from each point, each way, before a corner: the 1-D test holds only
        # while the edge continues as far as the motion along it (reach_along)
        corner = cut >= CORNER_CUT
        step_len = np.linalg.norm(np.roll(sm, -1, 0) - sm, axis=1)
        L = len(p)
        fwd = np.full(L, np.inf)  # arc length to the next corner, forward along the contour
        back = np.full(L, np.inf)  # and backward
        if corner.any():
            acc = np.inf
            for i in list(range(L - 1, -1, -1)) * 2:  # twice round: the wrap settles
                acc = 0.0 if corner[i] else acc + step_len[i]
                fwd[i] = min(fwd[i], acc)
            acc = np.inf
            for i in list(range(L)) * 2:
                acc = 0.0 if corner[i] else acc + step_len[i - 1]
                back[i] = min(back[i], acc)
        tng = np.stack([-nrm[:, 1], nrm[:, 0]], 1)
        fdir = np.roll(sm, -1, 0) - np.roll(sm, 1, 0)
        sgn = np.sign((tng * fdir).sum(1))
        sgn[sgn == 0] = 1
        out.append((sm, nrm, ~near_cut, sig_t, np.stack([fwd, back, sgn, cut, near_cut.astype(float)], 1)))
    return out


def point_costs(pts, nrm, now, then, valid, unit, gain=None):
    """Each point's cost curve over its normal shift, in units of its noise, less its minimum: chi_i(u).

    Only the piece's own side is matched (user, 2026-11-10: beyond the outline lies the background, which
    should match nothing and take no part in the velocity check). Its pixels, from the outline R_IN inward,
    are compared with the earlier frame where the shift says they were: this sees a leading edge (staying put,
    they would have been the background). A trailing edge shows on the other side: under shift u, an outside
    pixel now came from where the earlier frame shows ... if that was the piece itself (its colour as now just
    inside the outline, within chance), the piece was there and should still be, unless it moved away. Such an
    outside pixel that is not the piece now contradicts u: one failed test (CHI(1)) each. The background's own
    colours are never compared with anything."""
    n_pt = len(pts)
    offs_in = np.arange(-R_IN, 1, 1.0)
    offs_out = np.arange(1, R_OUT + 1, 1.0)
    P = pts[:, None, :] + offs_in[None, :, None] * nrm[:, None, :]
    Q = pts[:, None, :] + offs_out[None, :, None] * nrm[:, None, :]
    pn = bil(now, P[..., 0], P[..., 1]).reshape(n_pt, len(offs_in), 3)
    qn = bil(now, Q[..., 0], Q[..., 1]).reshape(n_pt, len(offs_out), 3)
    level = max(unit, 0.1) * ME.chi2_level(ME.ALPHA, 3)
    a = pn[:, -3:-1].mean(1)  # the piece's colour just inside its outline (the outline pixel itself is mixed)
    out_not_piece = ((qn - a[:, None]) ** 2).sum(-1) > level  # (n, R_OUT): now, not the piece
    g = np.ones(3, np.float32) if gain is None else np.asarray(gain, np.float32)
    us = np.arange(-U, U + STEP / 2, STEP)
    C = np.full((n_pt, len(us)), np.nan)
    X = np.zeros((n_pt, len(us)))
    for j, u in enumerate(us):
        qx, qy = P[..., 0] - u * nrm[:, None, 0], P[..., 1] - u * nrm[:, None, 1]
        pt = bil(then, qx, qy).reshape(n_pt, len(offs_in), 3) * g
        ok = (bil(valid.astype(np.float32), qx, qy).reshape(n_pt, len(offs_in)) > 0.5).all(1)
        r = ((pn - pt) ** 2).sum(-1).sum(1)
        C[ok, j] = r[ok]
        ox, oy = Q[..., 0] - u * nrm[:, None, 0], Q[..., 1] - u * nrm[:, None, 1]
        qt = bil(then, ox, oy).reshape(n_pt, len(offs_out), 3) * g
        was_piece = ((qt - a[:, None]) ** 2).sum(-1) <= level
        X[:, j] = (was_piece & out_not_piece).sum(1)
    cmin = np.nanmin(np.where(np.isfinite(C), C, np.inf), 1)
    sig2 = np.maximum(unit, cmin / len(offs_in) / 3.0)  # the noise, or the misfit if larger
    # (v4: the outside contradiction is read in 2-D for the whole piece, uncovered(); OUT1D=1 keeps v3's 1-D one)
    chi = C / (sig2[:, None] * ME.CORR_LEN) + (CHI(1) * X if os.environ.get("OUT1D") == "1" else 0)
    chi = chi - np.nanmin(np.where(np.isfinite(chi), chi, np.inf), 1)[:, None]
    # usable: the earlier frame saw all it might have come from (a point entering the view, or at the edge of
    # what the camera's turn uncovered, has shifts nothing can test: stop_and_go f5), and it rules something out
    informative = np.isfinite(C).all(1) & (np.nanmax(np.where(np.isfinite(chi), chi, 0), 1) > CHI(1))
    return us, chi, informative


def psearch(f, x0, step=0.5, scale=None, tol=0.01, lo=None, hi=None):
    """Pattern search: try the 3^d neighbours at the current step, move to the best, halve the step down to
    tol. f takes an (M, d) array. scale stretches each coordinate's step."""
    x0 = np.asarray(x0, float)
    d = len(x0)
    sc = np.ones(d) if scale is None else np.asarray(scale, float)
    nb = np.stack(np.meshgrid(*[np.arange(-1, 2)] * d, indexing="ij"), -1).reshape(-1, d).astype(float)
    lo = -np.full(d, U) if lo is None else np.asarray(lo, float)
    hi = np.full(d, U) if hi is None else np.asarray(hi, float)
    x0 = np.clip(x0, lo, hi)
    x, fx = x0, float(f(x0[None])[0])
    while step >= tol:
        X = x + nb * step * sc
        c = np.where(((X >= lo) & (X <= hi)).all(1), f(np.clip(X, lo, hi)), np.inf)  # within the searched box
        k = int(np.argmin(c))
        if c[k] < fx - 1e-9:
            x, fx = x + nb[k] * step * sc, float(c[k])
        else:
            step /= 2
    return x, fx


class Run:
    """A run's summed cost over a velocity grid."""

    def __init__(self, us, chi, nrm, sig_t=None, bank=None, pts=None, reach=None):
        self.us, self.chi, self.nrm = us, chi, nrm
        self.reach = np.tile([np.inf, np.inf, 1.0], (len(nrm), 1)) if reach is None else reach
        self.pts = np.zeros((len(nrm), 2)) if pts is None else pts
        # each point's best normal shift and its curve's curvature there (chi ~ c (u - u*)^2), for the rotation
        cc = np.nan_to_num(chi, nan=1e6)
        k = np.clip(np.argmin(cc, 1), 1, cc.shape[1] - 2)
        r = np.arange(len(cc))
        self.ustar = us[k]
        self.curv = np.maximum((cc[r, k - 1] - 2 * cc[r, k] + cc[r, k + 1]) / (2 * STEP**2), 1e-3)
        self.sig_t = np.zeros(len(nrm)) if sig_t is None else sig_t
        self.bank = {} if bank is None else bank  # eroded curves per point, shared by all runs of one outline
        g = np.arange(-U, U + GRID / 2, GRID)
        self.vx, self.vy = np.meshgrid(g, g)
        self.S = np.zeros_like(self.vx)
        self.n = 0

    def eroded(self, i):
        """The point's curve for each width b in BS: E_b(u) = min over u' of chi(u') + (u' - u)^2 / b^2. A normal
        off by delta moves the predicted shift by delta (t.v); with delta ~ N(0, sigma^2) that is the curve
        widened by b = sigma |t.v| (profile over delta, small angles)."""
        if i not in self.bank:
            c = np.nan_to_num(self.chi[i], nan=1e6)
            E = np.empty((len(BS), len(c)))
            E[0] = c
            for k in range(1, len(BS)):
                E[k] = (c[None, :] + D2 / BS[k] ** 2).min(1)
            self.bank[i] = E
        return self.bank[i]

    def point_cost(self, i, vx, vy):
        """Point i's cost (chi units, shared evidence divided out) at velocities (vx, vy), any shape."""
        n = self.nrm[i]
        u = n[0] * vx + n[1] * vy
        b = self.sig_t[i] * np.abs(-n[1] * vx + n[0] * vy)
        E = self.eroded(i)
        # linear in u, linear in log b between bank widths
        fu = np.clip((u + U) / STEP, 0, len(self.us) - 1.000001)
        u0 = fu.astype(int)
        au = fu - u0
        lb = np.log(np.maximum(b, BS[1]))
        fb = np.clip(np.interp(lb, LOG_BS, np.arange(1, len(BS))), 1, len(BS) - 1.000001)
        fb = np.where(b < BS[1], b / BS[1], fb)  # below the bank's first width: towards the unwidened curve
        b0 = fb.astype(int)
        ab = fb - b0

        def read(bi):
            return (1 - au) * E[bi, u0] + au * E[bi, u0 + 1]

        c = (1 - ab) * read(b0) + ab * read(np.minimum(b0 + 1, len(BS) - 1))
        c = np.where(np.abs(u) > U, 1e6, c)
        return c / POINT_CORR

    def point_grid(self, i):
        return self.point_cost(i, self.vx, self.vy)

    def add(self, i, grid=None):
        self.S = self.S + (self.point_grid(i) if grid is None else grid)
        self.n += 1
        self.members = getattr(self, "members", []) + [i]
        self._stack = None

    def stack(self, extra=()):
        idx = list(getattr(self, "members", [])) + list(extra)
        if not extra and getattr(self, "_stack", None) is not None:
            return self._stack
        p = self.pts[idx]
        d = p - p.mean(0)
        lever = self.nrm[idx, 0] * (-d[:, 1]) + self.nrm[idx, 1] * d[:, 0]  # n . J (p - c): a turn's normal shift per rad
        st = (np.array([self.eroded(i) for i in idx]), self.nrm[idx], self.sig_t[idx], lever, self.ustar[idx], self.curv[idx], self.reach[idx])
        if not extra:
            self._stack = st
        return st

    def exact(self, V, extra=(), ref=None, wref=None):
        """The run's cost at velocities V (M, 2), read from its points' curves, not from the 1 px grid (an
        edge fixes its normal motion to about 0.1 px: half a grid step off costs some 25 chi units).
        extra: points counted as if added."""
        V = np.atleast_2d(V).astype(float)
        E, n, sg, lev, ust, cv, rc = self.stack(extra)
        u = V @ n.T  # (M, Nm)
        tau = V @ np.stack([-n[:, 1], n[:, 0]], 1).T
        b = sg[None, :] * np.abs(tau)
        # the 1-D test reads the earlier frame |t.v| along the edge from where the point came from: valid only
        # while the edge runs on that far (the leading end of an edge sliding along itself: walker f17)
        # The set of points is fixed by a reference motion (ref: the piece's), never by the velocity tried, so
        # hypotheses are compared on the same points (a set chosen per velocity favours one that leaves out many).
        # The widening, too, is the reference motion's: tried velocities then differ only in the normal shifts
        # they predict (with each its own widening, a larger motion along the edge always fits a little better).
        if ref is None:
            ok = np.ones((1, len(n)), bool)
        else:
            tr = np.asarray(ref, float) @ np.stack([-n[:, 1], n[:, 0]], 1).T
            ok = (np.abs(tr) <= np.where(tr * rc[:, 2] > 0, rc[:, 0], rc[:, 1]))[None, :]
            b = np.broadcast_to(sg[None, :] * np.abs(tr)[None, :], u.shape)
        if wref is not None:  # widening alone fixed by a reference (an edge's own best), every point kept
            tw = np.asarray(wref, float) @ np.stack([-n[:, 1], n[:, 0]], 1).T
            b = np.broadcast_to(sg[None, :] * np.abs(tw)[None, :], u.shape)
        cv = np.where(ok, cv[None, :], 0.0)
        # the edge's own turn, a nuisance (deformation, perspective, the object turning): profiled out with
        # its prior, from each point's quadratic about its best shift, then read on the exact curves
        w = cv / (1 + cv * b**2)
        om = (w * lev * (ust[None, :] - u)).sum(1) / ((w * lev**2).sum(1) + POINT_CORR / SIGMA_OMEGA**2)
        tot = None
        for o in (om, np.zeros_like(om)):
            c = np.where(ok, self._read(E, u + o[:, None] * lev[None, :], b), 0.0).sum(1) / POINT_CORR + o**2 / SIGMA_OMEGA**2
            tot = c if tot is None else np.minimum(tot, c)
        return tot

    def _read(self, E, u, b):
        n_m = E.shape[0]
        fu = np.clip((u + U) / STEP, 0, len(self.us) - 1.000001)
        u0 = fu.astype(int)
        au = fu - u0
        lb = np.log(np.maximum(b, BS[1]))
        fb = np.clip(np.interp(lb, LOG_BS, np.arange(1, len(BS))), 1, len(BS) - 1.000001)
        fb = np.where(b < BS[1], b / BS[1], fb)
        b0 = fb.astype(int)
        ab = fb - b0
        b1 = np.minimum(b0 + 1, len(BS) - 1)
        mi = np.arange(n_m)[None, :]
        c = (1 - ab) * ((1 - au) * E[mi, b0, u0] + au * E[mi, b0, u0 + 1]) + ab * ((1 - au) * E[mi, b1, u0] + au * E[mi, b1, u0 + 1])
        return np.where(np.abs(u) > U, 1e6, c)

    def best_with(self, i, g):
        """The least cost were point i added (its grid g): grid basin, exact minimum."""
        S = self.S + g
        j = np.unravel_index(int(np.argmin(S)), S.shape)
        return psearch(lambda X: self.exact(X, extra=(i,)), np.array([self.vx[j], self.vy[j]], float))

    def best(self, S=None):
        """The least cost: on the grid, then refined on the exact cost. Also the information (1 / var) along
        x and y, as before."""
        S = self.S if S is None else S
        j = np.unravel_index(int(np.argmin(S)), S.shape)
        v = np.array([self.vx[j], self.vy[j]], float)
        v, c = psearch(lambda X: self.exact(X[:, :2]), v)
        A = self.hessian(v)
        return v, c, np.diag(A).copy()

    def hessian(self, v=None):
        """The exact cost's 2x2 curvature at v (central differences over 0.05 px), halved: near the minimum
        chi is (v - v*)^T A (v - v*)."""
        if v is None:
            v = self.best()[0]
        h = 0.05
        o = np.array([[0, 0], [h, 0], [-h, 0], [0, h], [0, -h], [h, h], [h, -h], [-h, h], [-h, -h]])
        c = self.exact(v + o)
        sxx = (c[1] - 2 * c[0] + c[2]) / h**2
        syy = (c[3] - 2 * c[0] + c[4]) / h**2
        sxy = (c[5] - c[6] - c[7] + c[8]) / (4 * h**2)
        A = 0.5 * np.array([[sxx, sxy], [sxy, syy]])
        w_, V = np.linalg.eigh(A)
        return (V * np.maximum(w_, 0)) @ V.T

    def still_gap(self, still_pts, still_covs, smin=None, ref=None, wref=None):
        """How much worse the best still shift explains the run than its own best velocity. A still shift s is
        known only to the camera step's error o ~ N(0, cov) (still_set's, common to the whole frame), so
        staying costs min over s and o of cost(s + o) + o^T cov^-1 o: the camera error profiled out, read
        on the exact cost (v3 used a quadratic about the run's own best, which a direction the run does not fix
        breaks: the best runs off along it, and the curvature there says nothing of the still shift)."""
        if smin is None:
            smin = self.best()[1]
        self.still_best = None
        # Staying is any motion within STILL_PX of a still shift (user, 2026-11-10: under a pixel a frame counts as
        # still, as in the layered model's still1px), the camera step's error on top: an offset w from s costs
        # w'^T cov^-1 w', w' = w shrunk by STILL_PX towards 0 (exact for a round cov).
        V, P, SI = [], [], []
        step = 0.5 if isinstance(self, Uncovered) else 0.25
        sp, sc = still_pts[::2], still_covs[::2]
        for si, (s, c) in enumerate(zip(sp, sc)):
            w_, E = np.linalg.eigh(c)
            sd = np.sqrt(np.maximum(w_, 0))
            r = STILL_PX + 3 * sd.max()
            g = np.arange(-r, r + step / 2, step)
            o = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
            o = o[np.hypot(o[:, 0], o[:, 1]) <= r + 1e-9]
            nrm_o = np.hypot(o[:, 0], o[:, 1])
            sh = o * (np.maximum(nrm_o - STILL_PX, 0) / np.maximum(nrm_o, 1e-9))[:, None]
            Ci = np.linalg.pinv(c) if sd.max() > 1e-6 else np.zeros((2, 2))
            pen = np.einsum("mi,ij,mj->m", sh, Ci, sh) if sd.max() > 1e-6 else np.where(nrm_o <= STILL_PX + 1e-9, 0.0, np.inf)
            V.append(s + o)
            P.append(pen)
            SI.append(np.full(len(o), si))
        V, P, SI = np.concatenate(V), np.concatenate(P), np.concatenate(SI)
        keep = np.isfinite(P)
        V, P, SI = V[keep], P[keep], SI[keep]
        q = self.exact(V, ref=ref, wref=wref) + P
        k = int(np.argmin(q))
        best_v, best_q = V[k], float(q[k])
        if not isinstance(self, Uncovered):
            # the sample grid is coarser than a sharp edge's error (0.03 px): refine on the exact cost
            s0, c0 = sp[SI[k]], sc[SI[k]]
            Ci = np.linalg.pinv(c0) if np.abs(c0).max() > 1e-12 else None

            def f(W):
                nw = np.hypot(W[:, 0], W[:, 1])
                sh = W * (np.maximum(nw - STILL_PX, 0) / np.maximum(nw, 1e-9))[:, None]
                pen = np.einsum("mi,ij,mj->m", sh, Ci, sh) if Ci is not None else np.where(nw <= STILL_PX + 1e-9, 0.0, 1e9)
                return self.exact(s0 + W, ref=ref, wref=wref) + pen

            w, fq = psearch(f, best_v - s0, step=step / 2, tol=0.005, lo=[-2 * U, -2 * U], hi=[2 * U, 2 * U])
            if fq < best_q:
                best_v, best_q = s0 + w, fq
        self.still_best = best_v
        self.still_cost = best_q
        return float(best_q - smin)

    def beyond_still(self, still_pts, smin=None, wref=None):
        """The least cost of a motion more than STILL_PX from every still shift (grid basin, then exact with
        the still disk barred): if even that explains the run worse than staying, the run says it stays; if it
        explains it as well, the run cannot tell (an edge along the motion)."""
        sp = still_pts[0]
        d = np.min(np.hypot(self.vx[..., None] - sp[:, 0], self.vy[..., None] - sp[:, 1]), -1)
        S = np.where(d > STILL_PX + GRID, self.S, np.inf)
        if not np.isfinite(S).any():
            return None, np.inf
        j = np.unravel_index(int(np.argmin(S)), S.shape)

        def f(X):
            dd = np.min(np.hypot(X[:, None, 0] - sp[None, :, 0], X[:, None, 1] - sp[None, :, 1]), 1)
            return np.where(dd > STILL_PX, self.exact(X, wref=wref), np.inf)

        vb, q = psearch(f, np.array([self.vx[j], self.vy[j]], float))
        return vb, q

    def at(self, v, S=None):
        S = self.S if S is None else S
        # bilinear read of the grid at v
        fx, fy = (v[0] + U) / GRID, (v[1] + U) / GRID
        x0, y0 = int(np.clip(np.floor(fx), 0, S.shape[1] - 2)), int(np.clip(np.floor(fy), 0, S.shape[0] - 2))
        ax, ay = np.clip(fx - x0, 0, 1), np.clip(fy - y0, 0, 1)
        return float((1 - ay) * ((1 - ax) * S[y0, x0] + ax * S[y0, x0 + 1]) + ay * ((1 - ax) * S[y0 + 1, x0] + ax * S[y0 + 1, x0 + 1]))


def eff(n):
    return max(n / POINT_CORR, 1.0)


def edges(us, chi, nrm, usable, sig_t=None, pts=None, reach=None):
    """Runs of usable points one velocity explains. Grow from the point that rules out most, both ways; a point
    that disagrees is left out (recorded), as many in a row as one blurred stretch end the run, and so does a
    point that cannot be used (a corner, unseen)."""
    n = len(nrm)
    used = np.zeros(n, bool)
    left_out = np.zeros(n, bool)
    strength = np.where(usable, np.nanmax(np.where(np.isfinite(chi), chi, 0), 1), -1)
    runs = []
    bank = {}
    for s in np.argsort(-strength):
        if used[s] or not usable[s]:
            continue
        run = Run(us, chi, nrm, sig_t, bank, pts, reach)
        run.add(s)
        members = [s]
        used[s] = True
        ends = {1: s, -1: s}
        for d in (1, -1):
            i = s
            misses = []
            while True:
                i = (i + d) % n
                if used[i] or not usable[i] or i == s:
                    break
                g = run.point_grid(i)
                _, m = run.best_with(i, g)
                # (growth at the noise model's own level: on still floor runs 99 % of misfits stay within it)
                if m > CHI(eff(run.n + 1)):
                    misses.append(i)
                    if len(misses) > int(np.ceil(POINT_CORR)):
                        break
                    continue
                run.add(i, g)
                members.append(i)
                used[i] = True
                ends[d] = i
                for mm in misses:
                    left_out[mm] = True
                    used[mm] = True
                misses = []
        # its length, corner to corner (user, 2026-11-10): where the run stops at a corner's neighbours, they
        # count up to the corner's apex (the point the smoothed outline cuts most), though they give no velocity
        span = len(members)
        if reach is not None:
            cutv, zone = reach[:, 3], reach[:, 4] > 0
            for d in (1, -1):
                j = (ends[d] + d) % n
                prev = -1.0
                while zone[j] and not used[j] and j != s:
                    if cutv[j] < prev:  # past the apex: the next side's
                        break
                    prev = cutv[j]
                    span += 1
                    j = (j + d) % n
        if span >= MIN_EDGE:
            runs.append((np.array(members), run))
    return runs, left_out


def densify(pts, covs=None):
    """The still segment at 0.25 px, with its covariances interpolated alongside."""
    covs = np.zeros((len(pts), 2, 2)) if covs is None else covs
    out, oc = [pts[0]], [covs[0]]
    for k in range(1, len(pts)):
        a, b = pts[k - 1], pts[k]
        m = max(1, int(np.ceil(np.hypot(*(b - a)) / 0.25)))
        for s in np.arange(1, m + 1) / m:
            out.append((1 - s) * a + s * b)
            oc.append((1 - s) * covs[k - 1] + s * covs[k])
    return np.array(out), np.array(oc)


def far_floor(K, n, h, shape):
    """Floor too far to tell anything on (user, 2026-11-10: near the horizon it is far and blurred; take it as
    unknown background, out of every judgement): where the ray meets the floor beyond d_max = f S_MIN / MIN_EDGE,
    the distance at which the smallest thing to track spans no edge. Above the horizon nothing is set aside:
    a near body taller than the camera reaches up there, and one frame does not tell how far it is."""
    hh, ww = shape
    ys, xs = np.mgrid[0:hh, 0:ww]
    r = np.linalg.inv(K) @ np.stack([xs.ravel(), ys.ravel(), np.ones(xs.size)])
    s = n @ r
    dist = np.where(s > 1e-9, h / np.maximum(s, 1e-9) * np.linalg.norm(r, axis=0), np.inf)
    d_max = K[0, 0] * S_MIN_M / MIN_EDGE
    return ((s > 1e-9) & (dist > d_max)).reshape(hh, ww)


def piece_gain(m, sn, st, valid):
    """How much brighter the light has made this part of the picture since the earlier frame, per channel
    (a pulsing light): the median ratio now / then over the piece and 15 px round it, where the earlier
    frame saw. The still majority there sets it; 1 with no change of light."""
    ring = (cv2.dilate(m.astype(np.uint8), np.ones((31, 31), np.uint8)) > 0) & (valid > 0)
    a, b = sn[ring].astype(np.float64), st[ring].astype(np.float64)
    ok = (a.min(1) > 8) & (b.min(1) > 8)
    if ok.sum() < 50:
        return np.ones(3)
    return np.median(a[ok] / b[ok], axis=0)


class Uncovered(Run):
    """The trailing side as one voter over the velocity grid (see uncovered())."""

    def __init__(self, S, contra_at, exact_fn=None):
        g = np.arange(-U, U + GRID / 2, GRID)
        self.vx, self.vy = np.meshgrid(g, g)
        self.S, self.n, self.contra_at, self.exact_fn = S, 0, contra_at, exact_fn

    def exact(self, V, extra=(), ref=None, wref=None):
        """The count at any shift, the earlier frame sampled there (a 1 px grid read between nodes mixes in the
        next node's count: a still floor piece's shift of 0.15 px read 15 % of a whole pixel's contradictions)."""
        V = np.atleast_2d(V)
        if self.exact_fn is not None:
            return self.exact_fn(V)
        S = self.S
        fx, fy = np.clip((V[:, 0] + U) / GRID, 0, S.shape[1] - 1.000001), np.clip((V[:, 1] + U) / GRID, 0, S.shape[0] - 1.000001)
        x0, y0 = fx.astype(int), fy.astype(int)
        ax, ay = fx - x0, fy - y0
        return (1 - ay) * ((1 - ax) * S[y0, x0] + ax * S[y0, x0 + 1]) + ay * ((1 - ax) * S[y0 + 1, x0] + ax * S[y0 + 1, x0 + 1])

    def best(self, S=None):
        S = self.S if S is None else S
        j = np.unravel_index(int(np.argmin(S)), S.shape)
        return np.array([self.vx[j], self.vy[j]], float), float(S[j]), np.zeros(2)


def uncovered(m, sn, st, valid, unit, gain):
    """Pixels just outside the piece now (beyond its mixed outline pixels, within the search reach) that,
    under a shift d of the piece, were the piece's colour in the earlier frame while they are not now: the
    piece was there and, moving by d, would not have left. Each is one failed test at chance (CHI(1)); blurred
    pixels share evidence over POINT_CORR^2. Only the piece's colour is compared, never the background's
    own colours with each other (user, 2026-11-10). The piece's colour at a pixel: its nearest pixel two in
    from the outline, now. Returns the grid (chi units) and a function giving the contradicting pixels at d."""
    h, w = m.shape
    ys, xs = np.nonzero(m)
    R = int(U) + 2
    y0, y1, x0, x1 = max(ys.min() - R, 0), min(ys.max() + R + 1, h), max(xs.min() - R, 0), min(xs.max() + R + 1, w)
    mc = m[y0:y1, x0:x1].astype(np.uint8)
    inner = cv2.erode(mc, np.ones((3, 3), np.uint8), iterations=2)
    if inner.sum() == 0:
        return None
    snc = sn[y0:y1, x0:x1].astype(np.float32)
    g = np.ones(3, np.float32) if gain is None else np.asarray(gain, np.float32)
    stp = np.pad(st.astype(np.float32) * g, ((R, R), (R, R), (0, 0)), constant_values=np.nan)
    vp = np.pad((valid > 0).astype(np.uint8), ((R, R), (R, R)))
    dm = cv2.distanceTransform((1 - mc).astype(np.uint8), cv2.DIST_L2, 5)
    _, lab = cv2.distanceTransformWithLabels((1 - inner).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    iy, ix = np.nonzero(inner)
    a = snc[iy[lab - 1], ix[lab - 1]]
    level = max(unit, 0.1) * ME.chi2_level(ME.ALPHA, 3)
    band = (cv2.dilate(mc, np.ones((3, 3), np.uint8)) == 0) & (dm <= U) & (valid[y0:y1, x0:x1] > 0)
    not_now = band & (((snc - a) ** 2).sum(-1) > level)
    cy, cx = np.nonzero(not_now)
    ac = a[cy, cx]
    gy, gx = cy + y0 + R, cx + x0 + R  # padded full-image coordinates
    grid = np.arange(-U, U + GRID / 2, GRID).astype(int)
    X = np.zeros((len(grid), len(grid)))

    def contra(dx, dy):
        q = stp[gy - dy, gx - dx]
        return (((q - ac) ** 2).sum(-1) <= level) & (vp[gy - dy, gx - dx] > 0)

    for a_, dy in enumerate(grid):  # all dx at once (same counts as contra(dx, dy) one by one)
        xx = gx[:, None] - grid[None, :]
        q = stp[(gy - dy)[:, None], xx]
        X[a_] = ((((q - ac[:, None]) ** 2).sum(-1) <= level) & (vp[(gy - dy)[:, None], xx] > 0)).sum(0)

    stf = (st.astype(np.float32) * g)
    vf = (valid > 0).astype(np.float32)
    px, py = (cx + x0).astype(np.float32), (cy + y0).astype(np.float32)

    def exact_fn(V):
        out = np.empty(len(V))
        for j, (dx, dy) in enumerate(V):
            q = bil(stf, px - dx, py - dy).reshape(-1, 3)
            ok = bil(vf, px - dx, py - dy) > 0.999  # outside the picture reads 0: not seen
            out[j] = ((((q - ac) ** 2).sum(-1) <= level) & ok).sum()
        return CHI(1) * out / POINT_CORR**2

    def contra_at(d):
        dx, dy = int(round(d[0])), int(round(d[1]))
        k = contra(dx, dy)
        out = np.zeros((h, w), bool)
        out[cy[k] + y0, cx[k] + x0] = True
        return out

    return CHI(1) * X / POINT_CORR**2, contra_at, exact_fn


def analyse_piece(m, sn, st, valid, unit, still_pts, draw=None, verbose=True, label="", lab=None, moving_nb=(), far=None):
    """Edges of one piece, each with its velocity and whether it moves; then the piece's velocity.

    lab, moving_nb: the frame's pieces and those judged moving. An edge whose outside is one of them is shared
    with a moving neighbour (user, 2026-11-10: the front face's leading edge lies in the side face's wake): it
    neither sets the velocity nor votes, it only must not contradict (recorded if it does)."""
    h, w = m.shape
    rows = []
    gain = piece_gain(m, sn, st, valid) if os.environ.get("GAIN", "1") == "1" else None
    if verbose and gain is not None:
        print(f"   light now / then: {np.round(gain, 3)}")
    all_pts = []
    for pts, nr, clear, sig_t, reach in outline(m, tensor(sn)):
        all_pts.append(pts)
        inb = (pts[:, 0] > U + R_IN + 2) & (pts[:, 0] < w - U - R_IN - 3) & (pts[:, 1] > U + R_IN + 2) & (pts[:, 1] < h - U - R_IN - 3)
        us, chi, informative = point_costs(pts, nr, sn, st, valid, unit, gain)
        usable = inb & clear & informative
        if far is not None:  # far floor: unknown background, no evidence either way
            pi_ = np.clip(np.round(pts).astype(int), 0, [w - 1, h - 1])
            usable &= ~far[pi_[:, 1], pi_[:, 0]]
        runs, left_out = edges(us, chi, nr, usable, sig_t, pts, reach)
        for mem, run in runs:
            v, smin, info = run.best()
            # staying and the edge's own best compared at one widening, its best's (each its own: a larger motion
            # along a straight edge always fits a little better, and its best runs off to the search's end:
            # plain_crossing f95, a still edge 'moving' by 38 with its normal shift -0.17 px)
            # The widening at which staying and moving are compared: the edge's best with no motion along the
            # direction it does not fix (its own best runs off along that direction,
            # and there the widening swallows a whole trailing edge's shift: walker f17, 9 px against still's 7).
            A = run.hessian(v)
            wv, E = np.linalg.eigh(A)
            vn = v.copy()
            for k in range(2):
                if wv[k] <= 1.0:  # sd >= 1 px along it: not fixed, so no motion along it
                    e = E[:, k]
                    vn = vn - e * (e @ vn)
            smin_w = psearch(lambda X: run.exact(X, wref=vn), vn)[1]
            gap = run.still_gap(*still_pts, smin=smin_w, wref=vn)
            moving = gap > CHI(1) * EDGE_TAIL**2
            stays = False
            if not moving:
                # the most forgiving motion beyond a pixel (each tried at its own widening), then it and staying
                # compared at its widening: a straight edge's normals, wobbling at their error, then cannot tell
                # a slide along it from staying
                vb, qb = run.beyond_still(still_pts)
                if vb is not None:
                    qb_w = float(run.exact(vb, wref=vb)[0])
                    run.still_gap(*still_pts, smin=0.0, wref=vb)
                    stays = (qb_w - run.still_cost) > CHI(1) * EDGE_TAIL**2
            state = "MOVING" if moving else ("STILL" if stays else "cannot tell")
            turn = np.degrees(np.ptp(np.unwrap(np.arctan2(nr[mem, 1], nr[mem, 0]))))
            c = pts[mem].mean(0)
            outside = 0
            if lab is not None:
                q = np.round(pts[mem] + (R_OUT + 2) * nr[mem]).astype(int)
                ol = lab[np.clip(q[:, 1], 0, h - 1), np.clip(q[:, 0], 0, w - 1)]
                vals, cnt = np.unique(ol, return_counts=True)
                outside = int(vals[np.argmax(cnt)])
            shared = outside in set(moving_nb)
            rows.append(dict(c=c, n=len(mem), v=v, info=info, misfit=smin, gap=gap, moving=moving and not shared, turn=turn, run=run, pts=pts[mem], outside=outside, shared=shared, state=state))
            if verbose:
                A = run.hessian()
                cov = np.linalg.pinv(A) if np.abs(A).max() > 0 else np.full((2, 2), np.inf)
                w_, V_ = np.linalg.eigh(A)
                sd = np.sqrt(np.maximum(np.diag(cov), 0))
                weak = np.inf if w_[0] <= 1e-9 else 1 / np.sqrt(w_[0])
                print(f"   edge at ({c[0]:.0f},{c[1]:.0f}){' SHARED with moving piece %d' % outside if shared else ''} {len(mem)} pts, normals turn {turn:.0f} deg, normal err median {np.degrees(np.median(sig_t[mem])):.1f} deg: v {np.round(v, 2)} sd {np.round(sd, 2)} (weakest dir sd {weak:.2f}) | misfit {smin:.1f} (allowed {CHI(eff(len(mem))):.1f}) gap to still {gap:.1f} -> {state}")
            if draw is not None:
                col = (0, 0, 255) if moving else (0, 200, 0)
                for p in pts[mem]:
                    draw[int(round(p[1])), int(round(p[0]))] = col
    # the trailing side, uncovered this frame, as one more voter (user, 2026-11-10)
    unc = uncovered(m, sn, st, valid if far is None else (valid > 0) & ~far, unit, gain) if os.environ.get("UNCOV", "1") == "1" else None
    unc_still = still_pts
    if unc is not None:
        S, contra_at, exact_fn = unc
        run = Uncovered(S, contra_at, exact_fn)
        v, smin, _ = run.best()
        unc_still = (still_pts[0][::4], still_pts[1][::4])  # each read samples every outside pixel: every 4th still shift (1 px)
        gap = run.still_gap(*unc_still, smin=smin)
        # its weight: the outline points beside the pixels that contradict staying (the trailing edge's and the
        # corners' length), as an edge's weight is its points
        cm = cv2.dilate(contra_at(run.still_best).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        P = np.round(np.concatenate(all_pts)).astype(int)
        n_unc = int(cm[np.clip(P[:, 1], 0, h - 1), np.clip(P[:, 0], 0, w - 1)].sum())
        moving = gap > CHI(1) * EDGE_TAIL**2 and n_unc >= MIN_EDGE
        rows.append(dict(c=np.mean(np.concatenate(all_pts), 0), n=n_unc, v=v, info=np.zeros(2), misfit=smin, gap=gap, moving=moving, turn=np.nan, run=run, pts=np.zeros((0, 2)), kind="uncovered"))
        if verbose:
            print(f"   uncovered side: {n_unc} outline pts beside pixels that contradict staying ({int(contra_at(run.still_best).sum())} px at still {np.round(run.still_best, 2)}); gap to still {gap:.1f} -> {state}")
        if draw is not None:
            draw[contra_at(run.still_best)] = (255, 0, 255)
    # Only edges set the piece's motion. The uncovered side tests the motion they propose and votes on it: its
    # own least count over some 6500 shifts is a minimum over noise (a shift that carries the reference out of
    # the earlier frame's view counts nothing), and alone made still floor pieces move (edge_calib4: 19.5 %).
    mv = sorted([r for r in rows if r["moving"] and r.get("kind") != "uncovered"], key=lambda r: -r["gap"])
    if not mv:
        if verbose:
            st_n = sum(r["n"] for r in rows if r.get("state") == "STILL")
            un_n = sum(r["n"] for r in rows if r.get("state") == "cannot tell")
            print(f"   no moving edge: {st_n} pts on edges that say it stays, {un_n} pts on edges that cannot tell -> {'STAYS' if st_n else 'STAYS (no evidence either way)'}")
        return None, rows
    # translation and scale about the piece's centre: an edge at c_e moves by v0 + k (c_e - c) (a body coming
    # nearer grows; a part may also deform: what scale does not explain is recorded as a conflict)
    centre = np.mean(np.concatenate(all_pts), 0)
    ks = np.arange(-SCALE_MAX, SCALE_MAX + SCALE_STEP / 2, SCALE_STEP)

    def shifted(r, k):
        d = k * (r["c"] - centre) / GRID
        run = r["run"]
        mx = (np.arange(run.S.shape[1])[None, :] + d[0]).astype(np.float32).repeat(run.S.shape[0], 0)
        my = (np.arange(run.S.shape[0])[:, None] + d[1]).astype(np.float32).repeat(run.S.shape[1], 1)
        return cv2.remap(run.S.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    def joint(members):
        """min over k and v0 of the members' summed cost: the grid finds the basin, the exact costs the
        minimum. The best (v0, k) and the minimum."""
        best = (np.inf, None, 0.0)
        for k in ks:
            tot = sum(shifted(r, k) for r in members) + (k / SIGMA_K) ** 2  # scale's prior: what edges do not fix stays near none
            j = np.unravel_index(int(np.argmin(tot)), tot.shape)
            if tot[j] < best[0]:
                best = (float(tot[j]), np.array([members[0]["run"].vx[j], members[0]["run"].vy[j]], float), k)

        x = np.r_[best[1], best[2]]
        for _ in range(3):  # the points each edge may use are those its motion under the estimate leaves valid
            refs = [x[:2] + x[2] * (r["c"] - centre) for r in members]

            def f(X, refs=refs):
                return sum(r["run"].exact(X[:, :2] + X[:, 2:3] * (r["c"] - centre), ref=rf) for r, rf in zip(members, refs)) + (X[:, 2] / SIGMA_K) ** 2

            x_new, m = psearch(f, x, scale=[1, 1, SCALE_STEP / 0.5 * 4], lo=[-U, -U, -SCALE_MAX], hi=[U, U, SCALE_MAX])
            done = np.allclose(x_new, x, atol=0.02)
            x = x_new
            if done:
                break
        # each member's own least cost on the same points, for the misfit the joining adds
        own = sum(psearch(lambda X, r=r, rf=rf: r["run"].exact(X, ref=rf), r["v"])[1] for r, rf in zip(members, refs))
        return m - own, x[:2], float(x[2])

    kept = [mv[0]]
    cur_min, cur_v, cur_k = joint(kept)
    conflicts = []
    # then every other edge, the moving ones first: an edge along the motion fixes the other direction
    # (the user's order: one direction from the first, the next from another edge)
    rest = [r for r in mv[1:]] + sorted([r for r in rows if not r["moving"] and not r.get("shared") and r.get("kind") != "uncovered"], key=lambda r: -r["n"])
    for r in rest:
        own_v = r["v"]
        m, v, k = joint(kept + [r])
        extra = m - cur_min
        # an edge joining adds its own two velocity components and nothing else: chi2 with 2 dof at chance
        if extra > CHI(2) * EDGE_TAIL**2:
            conflicts.append((r, cur_v, own_v, extra))
            if verbose:
                print(f"   CONFLICT edge at ({r['c'][0]:.0f},{r['c'][1]:.0f}) {r['n']} pts: its own velocity {np.round(own_v, 2)}, the piece so far v0 {np.round(cur_v, 2)} scale {cur_k:+.3f} (extra misfit {extra:.1f}, allowed {CHI(2) * EDGE_TAIL**2:.1f})")
            continue
        kept.append(r)
        cur_min, cur_v, cur_k = m, v, k
    # The piece's motion along a direction its kept edges do not fix (sd over a pixel) is not known: set to none
    # (in the floor-carried frame: moving like the floor), not left where the search ran off to (walker f21 side face: one upright edge,
    # v (7, -40), whose widening at 40 px along it swallowed the edge's own 980 against staying).
    def jf(X):
        return sum(r["run"].exact(X[:, :2] + cur_k * (r["c"] - centre), wref=cur_v + cur_k * (r["c"] - centre)) for r in kept)
    hstep = 0.05
    o9 = np.array([[0, 0], [hstep, 0], [-hstep, 0], [0, hstep], [0, -hstep], [hstep, hstep], [hstep, -hstep], [-hstep, hstep], [-hstep, -hstep]])
    cj = jf(cur_v + o9)
    Aj = 0.5 * np.array([[(cj[1] - 2 * cj[0] + cj[2]) / hstep**2, (cj[5] - cj[6] - cj[7] + cj[8]) / (4 * hstep**2)],
                         [(cj[5] - cj[6] - cj[7] + cj[8]) / (4 * hstep**2), (cj[3] - 2 * cj[0] + cj[4]) / hstep**2]])
    wj, Ej = np.linalg.eigh(Aj)
    for k_ in range(2):
        if wj[k_] <= 1.0:
            e = Ej[:, k_]
            if verbose:
                print(f"   direction {np.round(e, 2)} not fixed by the kept edges (sd {1 / np.sqrt(max(wj[k_], 1e-12)):.1f} px): no motion along it (user, 2026-11-10: no evidence of motion, none assumed)")
            cur_v = cur_v - e * (e @ cur_v)
    # A piece moving less than STILL_PX from every still shift is still (user, 2026-11-10), whatever the votes
    # (wood_fast f125: a wood-grain piece fitted to (0, 0), its uncovered side voting on interpolation noise).
    # Each outline point's own displacement counts, the scale's share included: a body coming straight at the
    # camera keeps its centre while its outline moves out (growing counts as motion: stopped-target rule).
    sp0 = still_pts[0]
    P_ = np.concatenate(all_pts)[::3]
    disp = cur_v[None, :] + cur_k * (P_ - centre)
    far = np.min(np.hypot(disp[:, None, 0] - sp0[None, :, 0], disp[:, None, 1] - sp0[None, :, 1]), 1)
    if far.max() <= STILL_PX:
        if verbose:
            print(f"   piece velocity {np.round(cur_v, 2)}, scale {cur_k:+.3f}: every outline point moves within {STILL_PX} px of a still shift (largest {far.max():.2f}) -> STAYS (under a pixel a frame counts as still)")
        for r in rows:
            r["says"] = 0
        return None, rows
    # The piece moves if, of its edges that can tell staying from this motion, most (by points) say it moves
    # (user, 2026-11-10). Each edge: how much worse staying explains it than the piece's motion does. An edge
    # along the motion explains both alike and abstains (a face's top and bottom moving sideways); a still
    # floor piece's other edges outvote one false match.
    for r in rows:
        if r.get("shared"):
            own_v = r["v"]
            m_, v_, k_ = joint(kept + [r])
            r["shared_extra"] = m_ - cur_min
            if verbose:
                print(f"   shared edge at ({r['c'][0]:.0f},{r['c'][1]:.0f}) {r['n']} pts with moving piece {r['outside']}: own velocity {np.round(own_v, 2)}, extra misfit joining {r['shared_extra']:.1f} (allowed {CHI(2) * EDGE_TAIL**2:.1f}) -> {'CONTRADICTS' if r['shared_extra'] > CHI(2) * EDGE_TAIL**2 else 'agrees'}")
    pro = con = 0
    for r in rows:
        vp = cur_v + cur_k * (r["c"] - centre)
        r["run"].still_gap(*(unc_still if r.get("kind") == "uncovered" else still_pts), smin=0.0, ref=vp)
        r["against"] = float(r["run"].exact(vp, ref=vp)[0])
        d = r["run"].still_cost - r["against"]  # staying's cost less the piece motion's, on the same points
        r["d"] = d
        r["says"] = 0 if abs(d) <= CHI(1) or r.get("shared") else int(np.sign(d))
        pro += r["n"] * (r["says"] > 0)
        con += r["n"] * (r["says"] < 0)
    moves = pro > con
    if verbose:
        for r in rows:
            nm = "uncovered side" if r.get("kind") == "uncovered" else f"edge ({r['c'][0]:.0f},{r['c'][1]:.0f})"
            print(f"     vote {nm:22s} {r['n']:4d} pts: staying costs {r['d']:+9.1f} more than the piece's motion -> {['stays', 'abstains', 'moves'][r['says'] + 1]}")
        print(f"   piece velocity {np.round(cur_v, 2)}, scale {cur_k:+.3f} per frame, from {len(kept)} edges, {len(conflicts)} in conflict")
        print(f"   edges that can tell: {pro} pts say it moves, {con} pts say it stays ({sum(r['n'] for r in rows if r['says'] == 0)} pts abstain) -> {'MOVES' if moves else 'STAYS'}")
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
    tg = z["target_alone"][f].astype(bool)
    cam = (K, (R, t, z["flow_cov"][f], (nrm_g, hh)))
    far = far_floor(K, z["sensor_normal"][f], float(z["sensor_height"][f]), lab.shape) if os.environ.get("FAR", "0") == "1" else None  # off: it cut a target's own edge (walker f17); see the plan for per-edge resolvability
    draw = cv2.cvtColor(now, cv2.COLOR_RGB2BGR).copy()
    if far is not None:
        draw[far] = (draw[far] * 0.6).astype(np.uint8)  # the far floor, unknown, drawn darker
    sel = [q for q in np.unique(lab) if q > 0 and (lab == q).sum() >= min_area and (tg[lab == q].mean() >= 0.3 or os.environ.get("ALL"))]
    # their neighbours too, for the shared-edge rule: pieces touching a selected one
    nb = set()
    for q in sel:
        ring = (cv2.dilate((lab == q).astype(np.uint8), np.ones((2 * (R_OUT + 2) + 1,) * 2, np.uint8)) > 0) & (lab != q)
        nb |= {int(x) for x in np.unique(lab[ring]) if x > 0 and (lab == x).sum() >= min_area}

    def still_for(m):
        ys, xs = np.nonzero(m)
        sset = ER.still_set(cam, H, float(xs.mean()), float(ys.mean()), steps=24)
        return densify(*sset) if sset is not None else densify(np.zeros((1, 2)))

    # quiet passes: each piece judged with the edges it shares with pieces the last pass found moving set
    # aside, until the moving set settles (pass 1: none set aside)
    moving = set()
    if os.environ.get("SHARED", "1") == "1":
        allq = sorted(int(x) for x in set(sel) | nb)
        sts = {q: still_for(lab == q) for q in allq}
        for it in range(4):
            new = set()
            for q in allq:
                v, _ = analyse_piece(lab == q, sn, st, valid, cache["unit"], sts[q], verbose=False, lab=lab, moving_nb=moving - {q}, far=far)
                if v is not None:
                    new.add(q)
            print(f"pass {it + 1}: pieces judged moving {sorted(new)} (of {allq})", flush=True)
            if new == moving:
                break
            moving = new
    # pass 2: the selected pieces, edges shared with a moving neighbour set aside
    for q in sel:
        m = lab == q
        ys, xs = np.nonzero(m)
        print(f"piece {q}: {m.sum()} px, target share {tg[m].mean():.2f}")
        v, _ = analyse_piece(m, sn, st, valid, cache["unit"], still_for(m), draw, lab=lab, moving_nb=moving - {int(q)}, far=far)
        if v is not None:
            c = np.array([xs.mean(), ys.mean()])
            cv2.arrowedLine(draw, tuple(np.round(c).astype(int)), tuple(np.round(c + 3 * v).astype(int)), (255, 255, 0), 1, tipLength=0.2)
    if out_png:
        cv2.imwrite(out_png, cv2.resize(draw, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))


if __name__ == "__main__":
    main()
