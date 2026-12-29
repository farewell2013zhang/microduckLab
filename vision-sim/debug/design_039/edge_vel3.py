"""Moving edges along each piece's outline, straight or curved (user, 2026-11-10). Third version.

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
CHI = lambda k: ME.chi2_level(ME.ALPHA, max(int(round(k)), 1))  # noqa: E731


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
    J = [cv2.GaussianBlur(x.sum(-1) if x.ndim == 3 else x, (0, 0), 1.5) for x in (gx * gx, gx * gy, gy * gy)]
    return np.stack(J, -1)


def outline(mask, J=None):
    """Each outer contour: smoothed points, outward normals, and which points are clear of corners."""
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
        if J is not None:
            j = bil(J, sm[:, 0], sm[:, 1]).reshape(-1, 3)
            ang = 0.5 * np.arctan2(2 * j[:, 1], j[:, 0] - j[:, 2])
            g = np.stack([np.cos(ang), np.sin(ang)], 1)
            strong = (j[:, 0] + j[:, 2]) > 0
            g *= np.sign((g * nrm).sum(1))[:, None]  # outward, as the outline says
            nrm = np.where(strong[:, None], g, nrm)
        cut = np.linalg.norm(sm - p, axis=1)
        near_cut = np.zeros(len(p), bool)
        for s in range(-SMOOTH, SMOOTH + 1):
            near_cut |= np.roll(cut >= CORNER_CUT, s)
        out.append((sm, nrm, ~near_cut))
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
    chi = C / (sig2[:, None] * ME.CORR_LEN) + CHI(1) * X
    chi = chi - np.nanmin(np.where(np.isfinite(chi), chi, np.inf), 1)[:, None]
    # usable: the earlier frame saw all it might have come from (a point entering the view, or at the edge of
    # what the camera's turn uncovered, has shifts nothing can test: stop_and_go f5), and it rules something out
    informative = np.isfinite(C).all(1) & (np.nanmax(np.where(np.isfinite(chi), chi, 0), 1) > CHI(1))
    return us, chi, informative


class Run:
    """A run's summed cost over a velocity grid."""

    def __init__(self, us, chi, nrm):
        self.us, self.chi, self.nrm = us, chi, nrm
        g = np.arange(-U, U + GRID / 2, GRID)
        self.vx, self.vy = np.meshgrid(g, g)
        self.S = np.zeros_like(self.vx)
        self.n = 0

    def point_grid(self, i):
        u = self.nrm[i, 0] * self.vx + self.nrm[i, 1] * self.vy
        c = np.interp(u, self.us, np.nan_to_num(self.chi[i], nan=1e6), left=1e6, right=1e6)
        return c / POINT_CORR

    def add(self, i, grid=None):
        self.S = self.S + (self.point_grid(i) if grid is None else grid)
        self.n += 1

    def best(self, S=None):
        S = self.S if S is None else S
        j = np.unravel_index(int(np.argmin(S)), S.shape)
        v = np.array([self.vx[j], self.vy[j]], float)
        # parabola each way, and the curvature (information) each way
        info = np.zeros(2)
        for ax in (0, 1):
            jj = list(j)
            idx = j[1 - ax] if False else None
            lo, hi = list(j), list(j)
            k = 1 - ax  # axis 1 of the grid is x, axis 0 is y
            lo[k] -= 1
            hi[k] += 1
            if 0 <= lo[k] and hi[k] < S.shape[k]:
                a, b, c = S[tuple(lo)], S[j], S[tuple(hi)]
                den = a - 2 * b + c
                if den > 0:
                    v[ax] += 0.5 * (a - c) / den * GRID
                    info[ax] = den / GRID**2 / 2  # chi = (v - v0)^2 / var: 1/var = curvature / 2
        return v, float(S[j]), info

    def hessian(self, S=None):
        """The summed cost's 2x2 curvature at its grid minimum (central differences), halved: chi near the
        minimum is (v - v*)^T A (v - v*)."""
        S = self.S if S is None else S
        j = np.unravel_index(int(np.argmin(S)), S.shape)
        y, x = j
        if not (0 < y < S.shape[0] - 1 and 0 < x < S.shape[1] - 1):
            return np.zeros((2, 2))
        sxx = (S[y, x + 1] - 2 * S[y, x] + S[y, x - 1]) / GRID**2
        syy = (S[y + 1, x] - 2 * S[y, x] + S[y - 1, x]) / GRID**2
        sxy = (S[y + 1, x + 1] - S[y + 1, x - 1] - S[y - 1, x + 1] + S[y - 1, x - 1]) / (4 * GRID**2)
        A = 0.5 * np.array([[sxx, sxy], [sxy, syy]])
        w_, V = np.linalg.eigh(A)
        return (V * np.maximum(w_, 0)) @ V.T

    def still_gap(self, still_pts, still_covs):
        """How much worse the best still shift explains the run than its own best velocity. A still shift is
        known only to the camera step's error (still_set's covariance at that depth), common to the whole
        frame: near the minimum, the gap to s is (v* - s)^T (A^-1 + cov)^-1 (v* - s). Far from it the
        quadratic says nothing of a second dip (a tile's period): there the grid is read directly. The smaller
        of the two."""
        v, smin, _ = self.best()
        A = self.hessian()
        Ainv = np.linalg.inv(A + 1e-9 * np.eye(2))
        best = np.inf
        for s, c in zip(still_pts, still_covs):
            d = v - s
            q = float(d @ np.linalg.solve(Ainv + c, d))
            best = min(best, q, self.at(s) - smin)
        return best

    def at(self, v, S=None):
        S = self.S if S is None else S
        # bilinear read of the grid at v
        fx, fy = (v[0] + U) / GRID, (v[1] + U) / GRID
        x0, y0 = int(np.clip(np.floor(fx), 0, S.shape[1] - 2)), int(np.clip(np.floor(fy), 0, S.shape[0] - 2))
        ax, ay = np.clip(fx - x0, 0, 1), np.clip(fy - y0, 0, 1)
        return float((1 - ay) * ((1 - ax) * S[y0, x0] + ax * S[y0, x0 + 1]) + ay * ((1 - ax) * S[y0 + 1, x0] + ax * S[y0 + 1, x0 + 1]))


def eff(n):
    return max(n / POINT_CORR, 1.0)


def edges(us, chi, nrm, usable):
    """Runs of usable points one velocity explains. Grow from the point that rules out most, both ways; a point
    that disagrees is left out (recorded), as many in a row as one blurred stretch end the run, and so does a
    point that cannot be used (a corner, unseen)."""
    n = len(nrm)
    used = np.zeros(n, bool)
    left_out = np.zeros(n, bool)
    strength = np.where(usable, np.nanmax(np.where(np.isfinite(chi), chi, 0), 1), -1)
    runs = []
    for s in np.argsort(-strength):
        if used[s] or not usable[s]:
            continue
        run = Run(us, chi, nrm)
        run.add(s)
        members = [s]
        used[s] = True
        for d in (1, -1):
            i = s
            misses = []
            while True:
                i = (i + d) % n
                if used[i] or not usable[i] or i == s:
                    break
                g = run.point_grid(i)
                _, m, _ = run.best(run.S + g)
                # (growth at the noise model's own level: on still floor runs 99 % of misfits stay within it)
                if m > CHI(eff(run.n + 1)):
                    misses.append(i)
                    if len(misses) > int(np.ceil(POINT_CORR)):
                        break
                    continue
                run.add(i, g)
                members.append(i)
                used[i] = True
                for mm in misses:
                    left_out[mm] = True
                    used[mm] = True
                misses = []
        span = len(members) + int(left_out[members].sum()) if False else len(members)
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


def analyse_piece(m, sn, st, valid, unit, still_pts, draw=None, verbose=True, label=""):
    """Edges of one piece, each with its velocity and whether it moves; then the piece's velocity."""
    h, w = m.shape
    rows = []
    gain = piece_gain(m, sn, st, valid) if os.environ.get("GAIN", "1") == "1" else None
    if verbose and gain is not None:
        print(f"   light now / then: {np.round(gain, 3)}")
    for pts, nr, clear in outline(m, tensor(sn)):
        inb = (pts[:, 0] > U + R_IN + 2) & (pts[:, 0] < w - U - R_IN - 3) & (pts[:, 1] > U + R_IN + 2) & (pts[:, 1] < h - U - R_IN - 3)
        us, chi, informative = point_costs(pts, nr, sn, st, valid, unit, gain)
        usable = inb & clear & informative
        runs, left_out = edges(us, chi, nr, usable)
        for mem, run in runs:
            v, smin, info = run.best()
            gap = run.still_gap(*still_pts)
            moving = gap > CHI(1) * EDGE_TAIL**2
            turn = np.degrees(np.ptp(np.unwrap(np.arctan2(nr[mem, 1], nr[mem, 0]))))
            c = pts[mem].mean(0)
            rows.append(dict(c=c, n=len(mem), v=v, info=info, misfit=smin, gap=gap, moving=moving, turn=turn, run=run, pts=pts[mem]))
            if verbose:
                sd = np.where(info > 0, 1 / np.sqrt(np.maximum(info, 1e-12)), np.inf)
                print(f"   edge at ({c[0]:.0f},{c[1]:.0f}) {len(mem)} pts, normals turn {turn:.0f} deg: v {np.round(v, 2)} sd {np.round(sd, 2)} | misfit {smin:.1f} (allowed {CHI(eff(len(mem))):.1f}) gap to still {gap:.1f} -> {'MOVING' if moving else 'still/unsure'}")
            if draw is not None:
                col = (0, 0, 255) if moving else (0, 200, 0)
                for p in pts[mem]:
                    draw[int(round(p[1])), int(round(p[0]))] = col
    mv = sorted([r for r in rows if r["moving"]], key=lambda r: -r["gap"])
    if not mv:
        if verbose:
            print("   no moving edge")
        return None, rows
    # translation and scale about the piece's centre: an edge at c_e moves by v0 + k (c_e - c) (a body coming
    # nearer grows; a part may also deform: what scale does not explain is recorded as a conflict)
    centre = np.mean(np.concatenate([r["pts"] for r in rows]), 0)
    ks = np.arange(-SCALE_MAX, SCALE_MAX + SCALE_STEP / 2, SCALE_STEP)

    def shifted(r, k):
        d = k * (r["c"] - centre) / GRID
        run = r["run"]
        mx = (np.arange(run.S.shape[1])[None, :] + d[0]).astype(np.float32).repeat(run.S.shape[0], 0)
        my = (np.arange(run.S.shape[0])[:, None] + d[1]).astype(np.float32).repeat(run.S.shape[1], 1)
        return cv2.remap(run.S.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    def joint(members):
        """min over k and v0 of the members' summed cost; the best (v0, k) and the minimum."""
        best = (np.inf, None, 0.0)
        for k in ks:
            tot = sum(shifted(r, k) for r in members) + 1e-6 * abs(k)  # ties (one edge says nothing of k): no scale
            v, m, _ = members[0]["run"].best(tot)
            if m < best[0]:
                best = (m, v, k)
        return best

    kept = [mv[0]]
    cur_min, cur_v, cur_k = joint(kept)
    conflicts = []
    # then every other edge, the moving ones first: an edge along the motion fixes the other direction
    # (the user's order: one direction from the first, the next from another edge)
    rest = [r for r in mv[1:]] + sorted([r for r in rows if not r["moving"]], key=lambda r: -r["n"])
    for r in rest:
        own_v, own_min, _ = r["run"].best()
        m, v, k = joint(kept + [r])
        extra = m - cur_min - own_min
        # an edge joining adds its own two velocity components and nothing else: chi2 with 2 dof at chance
        if extra > CHI(2) * EDGE_TAIL**2:
            conflicts.append((r, cur_v, own_v, extra))
            if verbose:
                print(f"   CONFLICT edge at ({r['c'][0]:.0f},{r['c'][1]:.0f}) {r['n']} pts: its own velocity {np.round(own_v, 2)}, the piece so far v0 {np.round(cur_v, 2)} scale {cur_k:+.3f} (extra misfit {extra:.1f}, allowed {CHI(2) * EDGE_TAIL**2:.1f})")
            continue
        kept.append(r)
        cur_min, cur_v, cur_k = m, v, k
    # The piece moves if, of its edges that can tell staying from this motion, most (by points) say it moves
    # (user, 2026-11-10). Each edge: how much worse staying explains it than the piece's motion does. An edge
    # along the motion explains both alike and abstains (a face's top and bottom moving sideways); a still
    # floor piece's other edges outvote one false match.
    pro = con = 0
    for r in rows:
        against_move = r["run"].at(cur_v + cur_k * (r["c"] - centre)) - r["misfit"]
        d = r["gap"] - against_move
        r["says"] = 0 if abs(d) <= CHI(1) else int(np.sign(d))
        pro += r["n"] * (r["says"] > 0)
        con += r["n"] * (r["says"] < 0)
    moves = pro > con
    if verbose:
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
    draw = cv2.cvtColor(now, cv2.COLOR_RGB2BGR).copy()
    for q in np.unique(lab):
        m = lab == q
        if q <= 0 or m.sum() < min_area or (tg[m].mean() < 0.3 and not os.environ.get("ALL")):
            continue
        ys, xs = np.nonzero(m)
        sset = ER.still_set(cam, H, float(xs.mean()), float(ys.mean()), steps=24)
        still_pts = densify(*sset) if sset is not None else densify(np.zeros((1, 2)))
        print(f"piece {q}: {m.sum()} px, target share {tg[m].mean():.2f}")
        v, _ = analyse_piece(m, sn, st, valid, cache["unit"], still_pts, draw)
        if v is not None:
            c = np.array([xs.mean(), ys.mean()])
            cv2.arrowedLine(draw, tuple(np.round(c).astype(int)), tuple(np.round(c + 3 * v).astype(int)), (255, 255, 0), 1, tipLength=0.2)
    if out_png:
        cv2.imwrite(out_png, cv2.resize(draw, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))


if __name__ == "__main__":
    main()
