"""Whole-outline matching (user, 2026-11-13): the piece's whole outline is matched at once, at its colour
boundaries only, under one motion (shift, growth, turn); then each point's residual says what does not fit
(noise, parallax, deformation, an occluder's edge, a wrong crossing). Development file; edge_vel7 untouched.

Outline vs boundary: the outline is the piece's outermost pixel chain (where the partition put it); the
boundary is where the colour actually changes, measured sub-pixel along each outline point's normal.

The object's colour at each outline point (step 1, user 2026-11-13): taken from the piece's own pixels away from
both its sides, not at a fixed depth. Going inward along the normal, the piece's distance-to-outline rises to a
ridge (its middle) and falls again; the reference is read about min(ridge, BLEED + 1) deep, never nearer than
one pixel to either side's outline pixel (the outline pixel itself straddles the boundary). A thick piece reads
it at BLEED..BLEED+2 as before; a thin face reads its middle rows, not the blur toward its other side. No pixel at
least one pixel from both sides: unknown. The boundary is then the crossing (object -> not object, going
outward) nearest the outline, searched no deeper than the reference.
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import edge_vel4 as V4  # noqa: E402
import edge_vel7 as V7  # noqa: E402
import motion_evidence as ME  # noqa: E402

bil, psearch = V4.bil, V4.psearch
BLEED, U = V7.BLEED, V7.U
CHI1 = ME.chi2_level(ME.ALPHA, 1)
B_CORR = V7.B_CORR
STEP = 0.25
BSPAN, BSTEP, KMAX = U + 8.0, 0.5, 6


def _crossings(img, starts, N, a, level, s_lo, s_hi, step, Hinv=None):
    """Along starts + s N (s in [s_lo, s_hi]): where, going outward, the colour stops being a (distance above
    sqrt(level)), sub-pixel, with variance unit-noise / steepness^2 (unit folded into level by the caller).
    starts (L, n, 2), N (n, 2), a (n, 3) -> pos, var (L, n, KMAX), nearest-first is NOT implied (sorted by s)."""
    L, n = starts.shape[:2]
    ss = np.arange(s_lo, s_hi + step / 2, step)
    X = starts[:, :, None, :] + ss[None, None, :, None] * N[None, :, None, :]
    xs, ys = X[..., 0].ravel(), X[..., 1].ravel()
    if Hinv is not None:  # read the earlier frame where it saw these points, not a resampled copy of it
        xs, ys = _map(Hinv, xs, ys)
    c = bil(img, xs, ys).reshape(L, n, len(ss), 3)
    d = np.sqrt(((c - a[None, :, None, :]) ** 2).sum(-1))
    lvl = np.sqrt(level)
    inside = d <= lvl
    cross = inside[..., :-1] & ~inside[..., 1:]
    pos = np.full((L, n, KMAX), np.nan)
    var = np.full((L, n, KMAX), np.nan)
    li, ni, si = np.nonzero(cross)
    if len(li):
        d0, d1 = d[li, ni, si], d[li, ni, si + 1]
        sp = ss[si] + (lvl - d0) / np.maximum(d1 - d0, 1e-9) * step
        slope = np.maximum((d1 - d0) / step, 1e-6)
        key = li * n + ni
        order = np.lexsort((sp, key))
        key, sp, slope = key[order], sp[order], slope[order]
        first = np.r_[True, key[1:] != key[:-1]]
        rank = np.arange(len(key)) - np.maximum.accumulate(np.where(first, np.arange(len(key)), 0))
        ok = rank < KMAX
        pos.reshape(-1, KMAX)[key[ok], rank[ok]] = sp[ok]
        var.reshape(-1, KMAX)[key[ok], rank[ok]] = slope[ok] ** -2  # times unit by the caller
    return pos, var


MIDPOINT = os.environ.get("C8_MID", "0") == "1"  # off: the midpoint leans on the outside colour, which is the background (2026-11-13: pulls fits towards the background's motion)
SYS = float(os.environ.get("C8_SYS", "0"))  # systematic position error per boundary (px), measured (c8_sys)
# a dead zone (user, 2026-11-13): a boundary within DEAD px of where it should be is a match, its small wiggle an
# error of the measurement, not evidence of motion; only the offset beyond DEAD is tested against the noise
DEAD = float(os.environ.get("C8_DEAD", "0.25"))  # p80 top edge wiggle +-0.25 px; 75 % of calibration offsets (s300/s303) within 0.248 px


def _midpoints(img, starts, N, a, pos, unit, level):
    """Each detected crossing (where the colour first leaves the object's, ~2.5 % of the edge) moved to the edge's
    midpoint: halfway, along the colour difference, between the object's colour a and the outside colour read in
    the same image just beyond the blur (BLEED..BLEED+2 past the detection). A symmetric blur leaves the midpoint
    where it is (it moves the 2.5 % point inward; user 2026-11-13, p80). Variance: the colour noise along that
    difference over the profile's steepness there. No midpoint within BLEED, or no contrast beyond noise: dropped.
    starts (L, n, 2), pos (L, n, K) -> pos, var (L, n, K)."""
    out_p = np.full(pos.shape, np.nan)
    out_v = np.full(pos.shape, np.nan)
    li, ni, ki = np.nonzero(np.isfinite(pos))
    if not len(li):
        return out_p, out_v
    s0 = pos[li, ni, ki]
    Nn = N[ni]
    X0 = starts[li, ni] + s0[:, None] * Nn
    bo = np.arange(BLEED, BLEED + 2.5, 1.0)
    Xb = X0[:, None, :] + bo[None, :, None] * Nn[:, None, :]
    b = bil(img, Xb[..., 0].ravel(), Xb[..., 1].ravel()).reshape(len(li), len(bo), 3).mean(1)
    aa = a[ni]
    dv = b - aa
    c2 = (dv**2).sum(-1)
    tt = np.arange(0, BLEED + 1e-6, 0.125)
    Xt = X0[:, None, :] + tt[None, :, None] * Nn[:, None, :]
    ct = bil(img, Xt[..., 0].ravel(), Xt[..., 1].ravel()).reshape(len(li), len(tt), 3)
    fr = ((ct - aa[:, None, :]) * dv[:, None, :]).sum(-1) / np.maximum(c2, 1e-9)[:, None]
    up = (fr[:, :-1] < 0.5) & (fr[:, 1:] >= 0.5)
    has = up.any(1) & (c2 > level)
    j = np.argmax(up, 1)
    r = np.arange(len(li))
    f0, f1 = fr[r, j], fr[r, j + 1]
    step = tt[1] - tt[0]
    sl = np.maximum((f1 - f0) / step, 1e-6)
    sm = s0 + tt[j] + (0.5 - f0) / np.maximum(f1 - f0, 1e-9) * step
    vm = (unit / 3.0) / np.maximum(c2, 1e-9) / sl**2
    out_p[li[has], ni[has], ki[has]] = sm[has]
    out_v[li[has], ni[has], ki[has]] = vm[has]
    return out_p, out_v


def _map(Hm, xs, ys):
    w = Hm[2, 0] * xs + Hm[2, 1] * ys + Hm[2, 2]
    return (Hm[0, 0] * xs + Hm[0, 1] * ys + Hm[0, 2]) / w, (Hm[1, 0] * xs + Hm[1, 1] * ys + Hm[1, 2]) / w


NOWARP = os.environ.get("C8_NOWARP", "1") == "1"
HERE = os.environ.get("C8_HERE", "1") == "1"
AFFINE = os.environ.get("C8_AFFINE", "1") == "1"
# the turn (user, 2026-11-14, choice A): no prior, only a search limit. The figure's limbs turn up to 0.39 rad a
# frame (15 fps); edge_vel7's prior (SIGMA_W 0.05, never measured) charged 0.19 rad 14 and its limit W_MAX 0.2
# could not reach 0.29, so a turning limb's fit slid along its length instead (f100: 36 px). The extra freedom is
# paid for by the split test as any other motion number. The limit: a search bound over the fastest turn seen.
TURN_PRIOR = os.environ.get("C8_TURNPRIOR", "0") == "1"
W_MAX = float(os.environ.get("C8_WMAX", "0.5"))
SIGMA_W = V7.SIGMA_W if TURN_PRIOR else np.inf
# a turn as a turn (cos, sin), not its small-angle form: at 0.39 rad the small form is off by 0.08 r (1.5 px at
# 20 px from the middle)
EXACT_TURN = os.environ.get("C8_EXACTTURN", "1") == "1"
TURN_GRID = os.environ.get("C8_TURNGRID", "1") == "1"
KPX = os.environ.get("C8_KPX", "1") == "1"
KCAP = 0.9
EDGEMOT = os.environ.get("C8_EDGEMOT", "0") == "1"  # motion computed from edge correspondences (solve_edges)
ECFAST = os.environ.get("C8_ECFAST", "1") == "1"
SURE = os.environ.get("C8_SURE", "0") == "1"
BATCH = os.environ.get("C8_BATCH", "1") == "1"  # (2026-11-15, speed) the edges' candidate refinements at once  # (user, 2026-11-15) second start from the surest edges (outside unchanged)


def chi_z(c, k):
    """How unlikely a cost c is for chi2(k) by chance, as a normal z (Wilson-Hilferty; no underflow): lower = surer."""
    k = max(float(k), 1.0)
    return ((max(c, 0.0) / k) ** (1 / 3) - (1 - 2 / (9 * k))) / np.sqrt(2 / (9 * k))  # then-outline crossings found exactly (speed)
# the growth prior (user, 2026-11-14): none, only the displacement bound above, as for the turn; edge_vel4's
# SIGMA_K 0.05 (a share, set for a nearing ball) charged a box side seen edge-on 30 for its true thinning
KPRIOR = os.environ.get("C8_KPRIOR", "0") == "1"
SIGMA_K = V7.SIGMA_K if KPRIOR else np.inf
# the refinement from each start (2026-11-14, speed): "pattern" = edge_vel4's pattern search (3^6 = 729 trials a
# step); "lm" = damped Gauss-Newton on the picked crossings' offsets (one 6x6 solve a step; the cost itself the same)
OPT = os.environ.get("C8_OPT", "pattern")  # the whole fit's third start: translation grid at every turn


def frames(z, f):
    """This frame and the earlier one as the matching reads them: now blurred (5x5, as edge_regions._frames);
    then blurred the same way and NOT resampled (2026-11-13: the resampling blurs it more than now, which moves
    the boundary where the colour first leaves the object's inward by ~0.1 px); the camera's motion H (then ->
    now) is applied to the coordinates instead. Returns sn, st (resampled, for the gain and the old path),
    valid, unit, raw then, H."""
    import edge_regions as ER

    K = z["K"]
    R, t = z["flow_R"][f], z["flow_t"][f]
    ng, hh = z["sensor_normal"][f - 1], float(z["sensor_height"][f - 1])
    H = K @ (R + np.outer(t, ng) / hh) @ np.linalg.inv(K)
    cache = {}
    sn, st, valid, _ = ER._frames(H, z["noisy"][f], z["noisy"][f - 1], cache)
    raw = cv2.GaussianBlur(z["noisy"][f - 1], (5, 5), 0).astype(np.float32)
    return sn, st, valid, cache["unit"], raw, H


HP_WIN = 15  # px: the local mean removed (three times the 5x5 blur's width)


def noise_unit(sn, st, valid, win=HP_WIN):
    """(user, 2026-11-14) the noise unit as edge_regions._frames (a blurred pixel's two-frame squared colour
    difference, the median over the still majority / 2.366, chi2(3)'s median), on the difference with its local
    mean (win x win, where seen) removed: a smooth change of brightness over a whole surface (s308: the reflective
    floor seen from a camera turning 8.5 deg a frame, ~19 everywhere on it, unit 154 for 1.7) is not pixel noise.
    The removal also takes a little of the noise itself; that share is put back exactly: for white noise through
    the 5x5 blur G, the variance kept is ||(delta - box) * G||^2 / ||G||^2."""
    d = (sn - st).astype(np.float32)
    v = (valid > 0).astype(np.float32)
    cnt = cv2.boxFilter(v, -1, (win, win), normalize=False)
    mean = np.stack([cv2.boxFilter(d[..., c] * v, -1, (win, win), normalize=False) for c in range(d.shape[-1])], -1) / np.maximum(cnt, 1)[..., None]
    hp = d - mean
    ok = (v > 0) & (cnt >= win * win)  # a whole window seen
    ys, xs = np.nonzero(ok[::4, ::4])
    r = (hp[ys * 4, xs * 4] ** 2).sum(-1)
    if len(r) <= 50:
        return 4.0
    g1 = cv2.getGaussianKernel(5, 0)
    G = (g1 @ g1.T).astype(np.float64)
    K_ = np.zeros((win + 4, win + 4))
    K_[win // 2: win // 2 + 5, win // 2: win // 2 + 5] = G  # delta * G, centred
    B = cv2.boxFilter(K_, -1, (win, win), normalize=True, borderType=cv2.BORDER_CONSTANT)  # box * G
    keep = ((K_ - B) ** 2).sum() / (G ** 2).sum()
    return max(float(np.median(r)) / 2.366 / keep, 0.1)


def ridge_depth(din, P, N, smax=40.0):
    """Depth along the inward normal where the piece's distance-to-outline stops rising (its middle)."""
    s = np.arange(0, smax + 0.25, 0.5)
    X = P[:, None, :] - s[None, :, None] * N[:, None, :]
    v = bil(din, X[..., 0].ravel(), X[..., 1].ravel()).reshape(len(P), len(s))
    out = np.zeros(len(P))
    for i in range(len(P)):
        dv = np.diff(v[i])
        j = np.nonzero(dv < -1e-6)[0]
        j = j[0] if len(j) else len(s) - 1
        mx = v[i, : j + 1].max()
        out[i] = s[: j + 1][v[i, : j + 1] >= mx - 0.25].mean()
    return out


def frame_edges(noisy, soft, unit, box, H, min_area=30):
    """The frame before's own edges (user, 2026-11-14: an edge now must match an edge then, not any place where the
    colour leaves the object's colour now): that frame cut into pieces as the frame now, each piece's boundary
    measured as now (measure_boundary on that frame, in its own pixels), carried into this frame's camera by H.
    Pieces reaching into box (x0, y0, x1, y1, this frame's pixels) only.
    -> segments between neighbouring measured boundary points of one outline: A, B (k, 2), their variances vA, vB,
    the inside colour ca (k, 3) and the outward normal nr (k, 2), all in this frame's pixels."""
    import regions8
    lab = regions8.pieces(noisy, soft, unit)
    Hi = np.linalg.inv(H)
    cx, cy = _map(Hi, np.array([box[0], box[2], box[0], box[2]], float), np.array([box[1], box[1], box[3], box[3]], float))
    bx0, bx1, by0, by1 = cx.min(), cx.max(), cy.min(), cy.max()
    A, B, vA, vB, CA, NR = [], [], [], [], [], []
    for qq in np.unique(lab):
        if qq <= 0:
            continue
        mq = lab == qq
        ys, xs = np.nonzero(mq)
        if len(xs) < min_area or xs.max() < bx0 or xs.min() > bx1 or ys.max() < by0 or ys.min() > by1:
            continue
        for pts, nr, *_ in V4.outline(mq, V4.tensor(soft)):
            mb = measure_boundary_chain(mq, soft, unit, pts, nr)
            if mb is None:
                continue
            E, v, a, ok = mb
            L = len(E)
            if L < 2:
                continue
            i0 = np.arange(L)
            i1 = (i0 + 1) % L
            good = ok[i0] & ok[i1] & (np.linalg.norm(pts[i1] - pts[i0], axis=1) < 1.5)
            # carried into this frame: the points by H, the normal by H's local map
            Ex, Ey = _map(H, E[:, 0], E[:, 1])
            Fx, Fy = _map(H, E[:, 0] + nr[:, 0], E[:, 1] + nr[:, 1])
            Et = np.stack([Ex, Ey], 1)
            Nt = np.stack([Fx - Ex, Fy - Ey], 1)
            Nt /= np.maximum(np.linalg.norm(Nt, axis=1, keepdims=True), 1e-9)
            A.append(Et[i0[good]]); B.append(Et[i1[good]]); vA.append(v[i0[good]]); vB.append(v[i1[good]])
            CA.append((a[i0[good]] + a[i1[good]]) / 2)
            nn = Nt[i0[good]] + Nt[i1[good]]
            NR.append(nn / np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-9))
    if not A:
        z2 = np.zeros((0, 2))
        return dict(A=z2, B=z2, vA=np.zeros(0), vB=np.zeros(0), ca=np.zeros((0, 3)), nr=z2)
    return dict(A=np.concatenate(A), B=np.concatenate(B), vA=np.concatenate(vA), vB=np.concatenate(vB),
                ca=np.concatenate(CA), nr=np.concatenate(NR))


def frame_edge_mask(soft, unit, min_run=8):
    """(user, 2026-11-14) all the frame's edges, not only its pieces' outlines: edge pixels (edge_regions'
    noise_edges) where the colour across (normal from the structure tensor) shows a step or a thin line beyond
    noise, regions8.line_test's test (1 and 2 px each side, chi2(6) at ALPHA), in 8-connected runs of at least
    min_run px (an edge's least length, as regions8.MIN_RUN). Open ones too: a dark crease between two legs of
    one colour that ends where they join closes no piece but is an edge. -> bool mask, the frame's own pixels."""
    import edge_regions as ER
    e = ER.noise_edges(soft)
    ys, xs = np.nonzero(e)
    J = V4.tensor(soft)
    jxx, jxy, jyy = J[ys, xs, 0], J[ys, xs, 1], J[ys, xs, 2]
    th = 0.5 * np.arctan2(2 * jxy, jxx - jyy)  # main axis: the normal
    nx, ny = np.cos(th), np.sin(th)
    side = np.array([1.0, 2.0])
    pa = bil(soft, (xs[:, None] - side[None] * nx[:, None]).ravel(), (ys[:, None] - side[None] * ny[:, None]).ravel()).reshape(len(xs), 2, -1).mean(1)
    pb = bil(soft, (xs[:, None] + side[None] * nx[:, None]).ravel(), (ys[:, None] + side[None] * ny[:, None]).ravel()).reshape(len(xs), 2, -1).mean(1)
    c0 = soft[ys, xs].astype(np.float64)
    chi = ((pa - pb) ** 2).sum(-1) / unit + ((c0 - (pa + pb) / 2) ** 2).sum(-1) / (0.75 * unit)
    keep = chi > ME.chi2_level(ME.ALPHA, 6)
    m = np.zeros(e.shape, np.uint8)
    m[ys[keep], xs[keep]] = 1
    cnt, cc, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    big = np.r_[False, stats[1:, cv2.CC_STAT_AREA] >= min_run]
    return big[cc]


def measure_boundary_chain(m, img, unit, P, N):
    """One outline chain (P, N) of piece m: its colour boundary measured exactly as Outline measures the frame now
    (the same steps, kept in step with it; checked equal 2026-11-14): object colour at about min(ridge, BLEED+1)
    deep, the crossing nearest the outline no deeper than that, the colour 1-2 px beyond leaving the object's
    (HERE). -> boundary points E = P + s N, their variance, the object colour, ok (a boundary measured)."""
    level = max(unit, 0.1) * ME.chi2_level(ME.ALPHA, 3)
    din = cv2.distanceTransform(np.pad(m.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1].astype(np.float32)
    ridge = ridge_depth(din, P, N)
    r = np.minimum(ridge, BLEED + 1.0)
    dd = r[:, None] + np.array([-1.0, 0.0, 1.0])[None]
    okd = (dd >= 1.0 - 1e-6) & (dd <= (2 * ridge - 1.0)[:, None] + 1e-6)
    X = P[:, None, :] - dd[..., None] * N[:, None, :]
    c = bil(img, X[..., 0].ravel(), X[..., 1].ravel()).reshape(len(P), 3, 3)
    cnt = okd.sum(1)
    a = (c * okd[..., None]).sum(1) / np.maximum(cnt, 1)[:, None]
    pos, var = _crossings(img, P[None], N, a, level, -BLEED - 1.0, BLEED, STEP)
    pos, var = pos[0], var[0] * unit
    pos = np.where(pos >= -r[:, None], pos, np.nan)
    k = np.nanargmin(np.where(np.isfinite(pos), np.abs(pos), np.inf), 1)
    sb, vb = pos[np.arange(len(P)), k], var[np.arange(len(P)), k]
    ok = (cnt > 0) & np.isfinite(sb)
    if HERE:
        Xo = P[:, None, :] + np.array([1.0, 2.0])[None, :, None] * N[:, None, :]
        co = bil(img, Xo[..., 0].ravel(), Xo[..., 1].ravel()).reshape(len(P), 2, 3)
        ok &= (((co - a[:, None, :]) ** 2).sum(-1) > level).any(1)
    return P + np.nan_to_num(sb)[:, None] * N, vb, a, ok


class Outline:
    """A piece's whole outline, measured now; matched against then under one motion."""

    def __init__(self, m, sn, st, valid, unit, gain=None, raw_then=None, H=None, then_edges=None, then_edge_mask=None):
        self.unit = unit
        self.level = max(unit, 0.1) * ME.chi2_level(ME.ALPHA, 3)
        din = cv2.distanceTransform(np.pad(m.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1].astype(np.float32)
        P, N = [], []
        for pts, nr, *_ in V4.outline(m, V4.tensor(sn)):
            P.append(pts)
            N.append(nr)
        P, N = np.concatenate(P), np.concatenate(N)
        self.P, self.N = P, N
        self.ridge = ridge_depth(din, P, N)
        # reference depths: about min(ridge, BLEED+1), within [1, 2*ridge - 1] (a pixel clear of both outlines)
        r = np.minimum(self.ridge, BLEED + 1.0)
        lo_d, hi_d = 1.0, 2 * self.ridge - 1.0
        dd = r[:, None] + np.array([-1.0, 0.0, 1.0])[None]
        okd = (dd >= lo_d - 1e-6) & (dd <= hi_d[:, None] + 1e-6)
        X = P[:, None, :] - dd[..., None] * N[:, None, :]
        c = bil(sn, X[..., 0].ravel(), X[..., 1].ravel()).reshape(len(P), 3, 3)
        cnt = okd.sum(1)
        self.a = (c * okd[..., None]).sum(1) / np.maximum(cnt, 1)[:, None]
        self.a_ok = cnt > 0
        self.ref_depth = r
        # boundary now: crossing nearest the outline, no deeper than the reference
        pos, var = _crossings(sn, P[None], N, self.a, self.level, -BLEED - 1.0, BLEED, STEP)
        pos, var = pos[0], var[0] * unit
        lim = -r[:, None]
        pos = np.where(pos >= lim, pos, np.nan)
        k = np.nanargmin(np.where(np.isfinite(pos), np.abs(pos), np.inf), 1)
        self.s_now = pos[np.arange(len(P)), k]
        self.v_now = var[np.arange(len(P)), k]
        self.s_det = self.s_now.copy()  # the detection (where the colour first leaves the object's)
        if MIDPOINT:
            mp, mv = _midpoints(sn, P[None], N, self.a, self.s_now[None, :, None], unit, self.level)
            self.s_now, self.v_now = mp[0, :, 0], mv[0, :, 0]
        self.ok = self.a_ok & np.isfinite(self.s_now)
        # a colour change here (2026-11-13, figure f80: the partition closes regions with cuts through one even
        # colour; their points then picked up another boundary's crossing 3-4 px away): the colour 1 or 2 px
        # beyond the outline point must leave the object's colour beyond noise, else the point is unknown
        if HERE:
            dd2 = np.array([1.0, 2.0])
            Xo = P[:, None, :] + dd2[None, :, None] * N[:, None, :]
            co = bil(sn, Xo[..., 0].ravel(), Xo[..., 1].ravel()).reshape(len(P), 2, 3)
            self.here = (((co - self.a[:, None, :]) ** 2).sum(-1) > self.level).any(1)
            self.ok &= self.here
        # then: crossings along each point's normal line, for every whole-pixel slide along the outline
        self.st = st.astype(np.float32) * (np.ones(3, np.float32) if gain is None else np.asarray(gain, np.float32))
        self.vf = (valid > 0).astype(np.float32)
        Tg = np.stack([-N[:, 1], N[:, 0]], 1)
        self.Tg = Tg
        # every slide a searched motion can give: the shift's two parts together, growth and turn at the far point
        # search bounds of the motion (vx, vy, kx, ky, w, sh). Growth (user, 2026-11-14, KPX): a face seen at a
        # changing angle thins by tan(angle) * turn a frame, without limit near edge-on (s303 f130: a box side 7.1 ->
        # 5.4 px, kx -0.31), so the growths are bounded by the displacement they give, |k| * extent <= U as the shift
        # is, not by a share (SCALE_MAX, set for a nearing ball); kx, ky < KCAP keeps the size then above zero
        rr = np.abs(P - P.mean(0))
        if KPX:
            Rx, Ry = max(rr[:, 0].max(), 1.0), max(rr[:, 1].max(), 1.0)
            kx, ky, ks = U / Rx, U / Ry, U / max(Rx, Ry)
            self.lo = np.array([-U, -U, -kx, -ky, -W_MAX, -ks])
            self.hi = np.array([U, U, min(kx, KCAP), min(ky, KCAP), W_MAX, ks])
        else:
            K_ = V7.SCALE_MAX
            self.lo = np.array([-U, -U, -K_, -K_, -W_MAX, -K_])
            self.hi = np.array([U, U, K_, K_, W_MAX, K_])
        Kx, Ky, Ks = (np.maximum(-self.lo, self.hi)[i] for i in (2, 3, 5))
        gx, gy = Kx * rr[:, 0] + Ks * rr[:, 1], Ks * rr[:, 0] + Ky * rr[:, 1]
        self.TMAX = float(np.ceil(np.sqrt(2) * U + (np.hypot(gx, gy) + W_MAX * np.hypot(rr[:, 0], rr[:, 1])).max()))
        self.taus = np.arange(-self.TMAX, self.TMAX + 0.5, 1.0)
        starts = P[None] - self.taus[:, None, None] * Tg[None]
        if NOWARP and raw_then is not None:
            g = np.ones(3, np.float32) if gain is None else np.asarray(gain, np.float32)
            tp, tv = _crossings(raw_then * g, starts, N, self.a, self.level, -BSPAN, BSPAN, BSTEP, Hinv=np.linalg.inv(H))
        else:
            tp, tv = _crossings(self.st, starts, N, self.a, self.level, -BSPAN, BSPAN, BSTEP)
        if MIDPOINT:
            tp, tv = _midpoints(self.st, starts, N, self.a, tp, unit, self.level)
            self.then_pos, self.then_var = tp, tv
        else:
            self.then_pos, self.then_var = tp, tv * unit
        self.c0 = P.mean(0)
        # the outside colour now (2 px beyond the outline point), for the nearest-side colour tests
        self.b = bil(sn, *(P + 2 * N).T).reshape(-1, 3)
        # (user, 2026-11-15, SURE) the outside colour now, 3..5 px beyond the boundary (clear of the 5x5 blur), for
        # testing a correspondence's outside side (outside_r2); the frame before as the matching reads it (st, gain)
        self._dd3 = np.arange(3.0, 8.01, 0.5)  # (user, 2026-11-15) "nearby": 3..8 px beyond the boundary
        self.lab_now = self.lab_then = None
        self._stg = st.astype(np.float32) * (np.ones(3, np.float32) if gain is None else np.asarray(gain, np.float32))
        self._sn = sn
        sb = np.nan_to_num(self.s_now)[:, None] + self._dd3[None]
        Xb = P[:, None, :] + sb[..., None] * N[:, None, :]
        self.out_now = bil(sn, Xb[..., 0].ravel(), Xb[..., 1].ravel()).reshape(len(P), len(self._dd3), 3).mean(1)
        self._Xb_now = Xb
        # (user, 2026-11-14) widening step by step: the frame before's outlines first (then_edges), then any of
        # its edges (then_edge_mask): the crossings where the colour leaves the object's, kept only within 2 px
        # (the blur's reach) of an edge pixel then. use_all(points) switches points to the wider set.
        self.pos_col, self.var_col = self.then_pos, self.then_var
        if then_edge_mask is not None and NOWARP and raw_then is not None:
            dist = cv2.distanceTransform((~then_edge_mask).astype(np.uint8), cv2.DIST_L2, 5).astype(np.float32)
            Xc = starts[:, :, None, :] + np.nan_to_num(self.then_pos)[..., None] * N[None, :, None, :]
            xr, yr = _map(np.linalg.inv(H), Xc[..., 0].ravel(), Xc[..., 1].ravel())
            near = (bil(dist, xr, yr) <= 2.0).reshape(self.then_pos.shape)
            self.pos_all = np.where(near, self.then_pos, np.nan)
            self.var_all = np.where(near, self.then_var, np.nan)
            o = np.argsort(np.where(np.isfinite(self.pos_all), self.pos_all, np.inf), -1)
            self.pos_all = np.take_along_axis(self.pos_all, o, -1)
            self.var_all = np.take_along_axis(self.var_all, o, -1)
        else:
            self.pos_all, self.var_all = self.pos_col, self.var_col
        if then_edges is not None:
            self.then_pos, self.then_var = self._edge_crossings_fast(then_edges, gain) if ECFAST else self._edge_crossings(then_edges, starts, gain)
        self.pos_outl, self.var_outl = self.then_pos, self.then_var
        # occlusion (user, 2026-11-14): set by the caller from parts already confirmed; (qx, qy) then -> hidden
        self.hide_fn = None

    def use_all(self, pts):
        """Points pts (bool or index) take their crossings then from any edge then; the rest from outlines."""
        w = np.zeros(len(self.P), bool)
        w[pts] = True
        self.then_pos = np.where(w[None, :, None], self.pos_all, self.pos_outl)
        self.then_var = np.where(w[None, :, None], self.var_all, self.var_outl)

    def _edge_crossings(self, E, starts, gain):
        """(user, 2026-11-14) the crossings then: where each normal line (every slide) crosses an edge of the frame
        before (frame_edges), not any place where the colour leaves the object's colour now. A crossing counts
        when that edge faces the same way (its outward normal . this point's > 0: object on the same side) and its
        inside colour is nearer this point's inside colour now than its outside colour now (as the matching's
        colour test: shading may change, the side may not). Position: the exact crossing of the line with the
        segment; variance: interpolated between the segment's ends. -> pos, var (L, n, KMAX), sorted by s."""
        L, n = starts.shape[:2]
        pos = np.full((L, n, KMAX), np.nan)
        var = np.full((L, n, KMAX), np.nan)
        A, B = E["A"], E["B"]
        if not len(A):
            return pos, var
        g = np.ones(3) if gain is None else np.asarray(gain, float)
        ca = E["ca"] * g[None]
        # segments into a pixel grid (sampled at 0.25 px, so the drawn path has no diagonal gaps), up to KL a pixel
        KL = 6
        h, w = self.vf.shape
        tt = np.arange(0, 1.0001, 0.25)
        Sx = A[:, None, 0] + tt[None] * (B - A)[:, None, 0]
        Sy = A[:, None, 1] + tt[None] * (B - A)[:, None, 1]
        px, py = np.round(Sx).astype(int).ravel(), np.round(Sy).astype(int).ravel()
        sid = np.repeat(np.arange(len(A)), len(tt))
        inb = (px >= 0) & (px < w) & (py >= 0) & (py < h)
        cell = (py * w + px)[inb]
        sid = sid[inb]
        u = np.unique(cell * len(A) + sid)
        cell, sid = u // len(A), u % len(A)
        first = np.r_[True, cell[1:] != cell[:-1]]
        rank = np.arange(len(cell)) - np.maximum.accumulate(np.where(first, np.arange(len(cell)), 0))
        grid = np.full((h * w, KL), -1, np.int64)
        keep = rank < KL
        grid[cell[keep], rank[keep]] = sid[keep]
        # each normal line, sampled at 0.5 px over [-BSPAN, BSPAN]: the segments in the pixels it passes
        ss = np.arange(-BSPAN, BSPAN + 0.25, 0.5)
        out_k, out_s, out_v = [], [], []
        for l0 in range(0, L, 8):
            st_ = starts[l0:l0 + 8]
            Lc = len(st_)
            X = st_[:, :, None, :] + ss[None, None, :, None] * self.N[None, :, None, :]
            qx, qy = np.round(X[..., 0]).astype(int), np.round(X[..., 1]).astype(int)
            ok = (qx >= 0) & (qx < w) & (qy >= 0) & (qy < h)
            c = np.where(ok, qy * w + qx, 0)
            ids = np.where(ok[..., None], grid[c], -1)  # (Lc, n, S, KL)
            li, ni, _, _ = np.nonzero(ids >= 0)
            sg = ids[ids >= 0]
            key = (li + l0) * n + ni
            u2 = np.unique(key * len(A) + sg)
            key, sg = u2 // len(A), u2 % len(A)
            ll, ii = key // n, key % n
            base = starts[ll, ii]
            Nn = self.N[ii]
            a_, d_ = A[sg], B[sg] - A[sg]
            # base + s N = A + t D
            den = Nn[:, 0] * (-d_[:, 1]) - Nn[:, 1] * (-d_[:, 0])
            rx, ry = a_[:, 0] - base[:, 0], a_[:, 1] - base[:, 1]
            sv = (rx * (-d_[:, 1]) - ry * (-d_[:, 0])) / np.where(np.abs(den) > 1e-9, den, np.nan)
            tv = (Nn[:, 0] * ry - Nn[:, 1] * rx) / np.where(np.abs(den) > 1e-9, den, np.nan)
            good = np.isfinite(sv) & (tv >= -1e-9) & (tv <= 1 + 1e-9) & (np.abs(sv) <= BSPAN)
            good &= (E["nr"][sg] * Nn).sum(1) > 0
            good &= ((ca[sg] - self.a[ii]) ** 2).sum(1) < ((ca[sg] - self.b[ii]) ** 2).sum(1)
            vv = (1 - tv) * E["vA"][sg] + tv * E["vB"][sg]
            out_k.append(key[good]); out_s.append(sv[good]); out_v.append(vv[good])
        key, sp, vp = np.concatenate(out_k), np.concatenate(out_s), np.concatenate(out_v)
        if not len(key):
            return pos, var
        order = np.lexsort((sp, key))
        key, sp, vp = key[order], sp[order], vp[order]
        # one crossing of an edge: two segments meeting at a point both cross there; keep one
        dup = np.r_[False, (key[1:] == key[:-1]) & (np.abs(sp[1:] - sp[:-1]) < 0.1)]
        key, sp, vp = key[~dup], sp[~dup], vp[~dup]
        first = np.r_[True, key[1:] != key[:-1]]
        rank = np.arange(len(key)) - np.maximum.accumulate(np.where(first, np.arange(len(key)), 0))
        ok = rank < KMAX
        pos.reshape(-1, KMAX)[key[ok], rank[ok]] = sp[ok]
        var.reshape(-1, KMAX)[key[ok], rank[ok]] = vp[ok]
        return pos, var

    def _edge_crossings_fast(self, E, gain):
        """The same crossings as _edge_crossings, found exactly instead of by sampling the lines (2026-11-14, speed,
        with KPX's wider slides): in point i's own frame (along Tg, along N) the normal line of slide tau is t = -tau,
        so a segment crosses the lines of the whole slides between its ends' t; the crossing's s by interpolation.
        Work grows with the segments near each point, not with the slides searched. -> pos, var (L, n, KMAX)."""
        L, n = len(self.taus), len(self.P)
        pos = np.full((L, n, KMAX), np.nan)
        var = np.full((L, n, KMAX), np.nan)
        A, B = E["A"], E["B"]
        if not len(A):
            return pos, var
        g = np.ones(3) if gain is None else np.asarray(gain, float)
        ca = E["ca"] * g[None]
        P, N, Tg = self.P, self.N, self.Tg
        t0 = self.taus[0]
        out_k, out_s, out_v = [], [], []
        for i0 in range(0, n, 64):
            ii = np.arange(i0, min(i0 + 64, n))
            ra, rb = A[None] - P[ii, None], B[None] - P[ii, None]  # (m, nA, 2)
            ta, na = (ra * Tg[ii, None]).sum(-1), (ra * N[ii, None]).sum(-1)
            tb, nb = (rb * Tg[ii, None]).sum(-1), (rb * N[ii, None]).sum(-1)
            lo_t, hi_t = np.minimum(-ta, -tb), np.maximum(-ta, -tb)
            near = (np.minimum(na, nb) <= BSPAN) & (np.maximum(na, nb) >= -BSPAN) & (hi_t >= -self.TMAX) & (lo_t <= self.TMAX)
            near &= (E["nr"][None] * N[ii, None]).sum(-1) > 0
            near &= ((ca[None] - self.a[ii, None]) ** 2).sum(-1) < ((ca[None] - self.b[ii, None]) ** 2).sum(-1)
            pi, sg = np.nonzero(near)
            k0 = np.ceil(lo_t[pi, sg] - 1e-9).astype(int); k1 = np.floor(hi_t[pi, sg] + 1e-9).astype(int)
            cnt = np.maximum(k1 - k0 + 1, 0)
            if not cnt.sum():
                continue
            rep = np.repeat(np.arange(len(pi)), cnt)
            tau = k0[rep] + (np.arange(len(rep)) - np.repeat(np.cumsum(cnt) - cnt, cnt))
            p_, s_ = pi[rep], sg[rep]
            a_t, b_t = ta[p_, s_], tb[p_, s_]
            den = b_t - a_t
            tv = (-tau - a_t) / np.where(np.abs(den) > 1e-9, den, np.nan)
            sv = na[p_, s_] + tv * (nb[p_, s_] - na[p_, s_])
            good = np.isfinite(tv) & (tv >= -1e-9) & (tv <= 1 + 1e-9) & (np.abs(sv) <= BSPAN) & (np.abs(tau) <= self.TMAX)
            li = np.round(tau - t0).astype(int)
            vv = (1 - tv) * E["vA"][s_] + tv * E["vB"][s_]
            key = li * n + ii[p_]
            out_k.append(key[good]); out_s.append(sv[good]); out_v.append(vv[good])
        if not out_k:
            return pos, var
        key, sp, vp = np.concatenate(out_k), np.concatenate(out_s), np.concatenate(out_v)
        if not len(key):
            return pos, var
        order = np.lexsort((sp, key))
        key, sp, vp = key[order], sp[order], vp[order]
        dup = np.r_[False, (key[1:] == key[:-1]) & (np.abs(sp[1:] - sp[:-1]) < 0.1)]
        key, sp, vp = key[~dup], sp[~dup], vp[~dup]
        first = np.r_[True, key[1:] != key[:-1]]
        rank = np.arange(len(key)) - np.maximum.accumulate(np.where(first, np.arange(len(key)), 0))
        ok = rank < KMAX
        pos.reshape(-1, KMAX)[key[ok], rank[ok]] = sp[ok]
        var.reshape(-1, KMAX)[key[ok], rank[ok]] = vp[ok]
        return pos, var

    def disp(self, X):
        """Motions about c0 -> displacements (M, n, 2). (M, 4): (vx, vy, k, w), growth and turn; (M, 6): affine
        (vx, vy, kx, ky, w, sh): x grows by kx, y by ky, turn w, shear sh (2026-11-13: a face seen at a changing
        angle thins one way only; one growth for both ways made a thin face's thinning move its far ends)."""
        X = np.atleast_2d(X)
        r = self.P - self.c0
        if X.shape[1] == 6:
            kx, ky, w, sh = X[:, 2:3], X[:, 3:4], X[:, 4:5], X[:, 5:6]
            if EXACT_TURN:
                # now = c0 + v' + R(w)(then - c0), so d = now - then = R(-w) v' + (I - R(-w)) r, r = now - c0
                # (2026-11-14: first written with cos w - 1, the second-order part with the wrong sign)
                cw, sw = 1.0 - np.cos(w), np.sin(w)
                dx = (kx + cw) * r[None, :, 0] + (sh - sw) * r[None, :, 1]
                dy = (sh + sw) * r[None, :, 0] + (ky + cw) * r[None, :, 1]
            else:
                dx = kx * r[None, :, 0] + (sh - w) * r[None, :, 1]
                dy = (sh + w) * r[None, :, 0] + ky * r[None, :, 1]
            return X[:, None, :2] + np.stack([dx, dy], -1)
        return X[:, None, :2] + X[:, 2:3, None] * r[None] + X[:, 3:4, None] * np.stack([-r[:, 1], r[:, 0]], 1)[None]

    def residuals(self, X):
        """Per point at motions X: the picked crossing's offset from where the boundary should be (px), its chi
        (capped at CHI1: no crossing near = one failed test), and whether it counts (known now, seen then)."""
        # (2026-11-14: the same numbers, gathered with flat indices; 20 % faster)
        d = self.disp(X)
        M, n = d.shape[:2]
        kk = self.then_pos.shape[-1]
        u = d[..., 0] * self.N[None, :, 0] + d[..., 1] * self.N[None, :, 1]
        tau = d[..., 0] * self.Tg[None, :, 0] + d[..., 1] * self.Tg[None, :, 1]
        ti = np.clip(np.round(tau - self.taus[0]).astype(np.intp), 0, len(self.taus) - 1)
        flat = (ti * n + np.arange(n)[None]).ravel()
        cand = self.then_pos.reshape(-1, kk)[flat].reshape(M, n, kk)
        cvar = self.then_var.reshape(-1, kk)[flat].reshape(M, n, kk)
        target = self.s_now[None] - u
        var = cvar + self.v_now[None, :, None] + 2 * SYS**2
        dif = cand - target[..., None]
        r2 = np.maximum(np.abs(dif) - DEAD, 0.0) ** 2 / var
        r2[~np.isfinite(r2)] = np.inf
        k = np.argmin(r2, -1).ravel()
        rows = np.arange(M * n)
        r2b = r2.reshape(-1, kk)[rows, k].reshape(M, n)
        off = dif.reshape(-1, kk)[rows, k].reshape(M, n)
        self.last_var = var.reshape(-1, kk)[rows, k].reshape(M, n) - 2 * SYS**2  # noise part only
        qx = self.P[None, :, 0] - d[..., 0]
        qy = self.P[None, :, 1] - d[..., 1]
        seen = bil(self.vf, qx.ravel(), qy.ravel()).reshape(M, n) > 0.999
        counts = self.ok[None] & seen & (np.abs(tau) <= self.TMAX)
        if self.hide_fn is not None:  # where the motion puts a point then, another part covered it: untestable
            counts &= ~self.hide_fn(qx, qy)
        chi = np.minimum(r2b, CHI1)
        return off, chi, counts

    def cost(self, X):
        _, chi, counts = self.residuals(X)
        # where under half of the points measured now were seen then: not testable (as edge_vel7's strip)
        c = (chi * counts).sum(1) / B_CORR
        return np.where(counts.sum(1) >= 0.5 * max(int(self.ok.sum()), 1), c, np.inf)

    def set_labels(self, lab_now, lab_then, H):
        """(user, 2026-11-15) the pieces of both frames (regions8.pieces; then in its own pixels, reached through H)
        for counting the region boundaries near each outline point."""
        self.lab_now, self.lab_then, self._Hinv = lab_now, lab_then, np.linalg.inv(H)

    @staticmethod
    def _crossings_count(lab, X, Y):
        h, w = lab.shape
        xi, yi = np.round(X).astype(int), np.round(Y).astype(int)
        ok = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
        L = np.where(ok, lab[np.clip(yi, 0, h - 1), np.clip(xi, 0, w - 1)], -1)
        # only changes between two pieces (> 0): the partition's dividing pixels (-1, 0) are not a region
        prev = np.full(len(L), -1)
        cnt = np.zeros(len(L), int)
        for j in range(L.shape[1]):
            v = L[:, j]
            pos = v > 0
            cnt += pos & (prev > 0) & (v != prev)
            prev = np.where(pos, v, prev)
        return cnt, ok.all(1)

    def outside_r2(self, x, off):
        """(user, 2026-11-15) a correspondence's outside side: at motion x each point's picked crossing then lies at
        P - d + (s_now + off) N_then; the ray 3..8 px beyond it then against the ray 3..8 px beyond the boundary now
        (the place behind moves with the object: another stretch of floor). -> per point: mean colour now, then; the
        number of region boundaries crossed now, then (None without labels); known (the frame before saw it)."""
        d = self.disp(np.asarray(x, float)[None])[0]
        w = float(x[4])
        c_, s_ = np.cos(-w), np.sin(-w)
        Nt = np.stack([c_ * self.N[:, 0] - s_ * self.N[:, 1], s_ * self.N[:, 0] + c_ * self.N[:, 1]], 1)
        Xc = self.P - d + (np.nan_to_num(self.s_now) + np.nan_to_num(off))[:, None] * self.N
        Xb = Xc[:, None, :] + self._dd3[None, :, None] * Nt[:, None, :]
        k = len(self._dd3)
        bt = bil(self._stg, Xb[..., 0].ravel(), Xb[..., 1].ravel()).reshape(len(self.P), k, 3).mean(1)
        sv = (bil(self.vf, Xb[..., 0].ravel(), Xb[..., 1].ravel()).reshape(len(self.P), k) > 0.999).all(1)
        known = sv & np.isfinite(off) & np.isfinite(self.s_now)
        if self.lab_now is None:
            return self.out_now, bt, None, None, known
        nn, okn = self._crossings_count(self.lab_now, self._Xb_now[..., 0], self._Xb_now[..., 1])
        xr, yr = _map(self._Hinv, Xb[..., 0].ravel(), Xb[..., 1].ravel())
        nt, okt = self._crossings_count(self.lab_then, xr.reshape(Xb.shape[:2]), yr.reshape(Xb.shape[:2]))
        return self.out_now, bt, nn, nt, known & okn & okt

    def outside_sure(self, x, off, use):
        """(user, 2026-11-15) is the edge `use` at motion x in front of the same thing in both frames? Not its detail
        (floor texture, the inside of a plain object: unreliable, and the place behind moves with the object) but:
        (1) the mean colour beyond the edge (3..8 px) in both frames, one brightness gain allowed (light), tested at
        ALPHA against the colours' own spread along the edge (texture) and the noise, per independent sample; (2) the
        region boundaries nearby: a point whose ray crosses a different number of them now and then is one where a
        clear edge does not match; B_CORR such points (one independent sample) and the edge is not sure. (Light
        edges are not told apart yet: a light edge that does not match also makes it not sure; sure only orders.)
        Under half the points known: not sure."""
        a, b, nn, nt, kn = self.outside_r2(x, off)
        kn = kn & use
        if kn.sum() < max(2 * B_CORR, 0.5 * use.sum()):
            return False
        if nn is not None and (nn[kn] != nt[kn]).sum() >= B_CORR:
            return False
        a, b = a[kn], b[kn]
        neff = max(kn.sum() / B_CORR, 1.0)
        ma, mb = a.mean(0), b.mean(0)
        g = float(ma @ mb / max(mb @ mb, 1e-6))
        S = (np.cov(a.T) + g * g * np.cov(b.T)) / neff + np.eye(3) * (1 + g * g) * self.unit / 3 / neff
        dm = ma - g * mb
        d2 = float(dm @ np.linalg.solve(S, dm))
        return bool(d2 <= ME.chi2_level(ME.ALPHA, 2))

    def line_start(self, f, x0):
        """(2026-11-14, KPX) x0's growth, turn and shear scaled by s = 0 .. 1.5 (same shift), within the bounds; the
        lowest f. The pairs' affine start can overshoot a narrow cost valley (walker s303 f70 p59: kx -0.21 against
        -0.08 true, 330 at the start); the old growth bound happened to clip it near."""
        if x0 is None:
            return None
        b = np.array(x0, float).copy(); b[2:] = 0.0
        ss = np.linspace(0.0, 1.5, 16)
        Xs = np.clip(b[None] + ss[:, None] * (np.asarray(x0, float) - b)[None], self.lo, self.hi)
        return Xs[int(np.argmin(f(Xs)))]

    def pairs_affine(self, about, span=12.0, step=0.25):
        """Each pair of neighbouring segments' own best translation (grid about `about`), at the pair's middle;
        the affine motion (vx, vy, kx, ky, w, sh) about c0 that carries them best (least squares, each pair by
        its point count). None with under three pairs."""
        segs = segments_by_turn(self.N)
        if len(segs) < 3:
            return None
        g = np.arange(-span, span + step / 2, step)
        gx, gy = np.meshgrid(g + about[0], g + about[1])
        X = np.stack([gx.ravel(), gy.ravel(), 0 * gx.ravel(), 0 * gx.ravel()], 1)
        C = np.zeros((len(X), len(segs)))
        Kc = np.zeros((len(X), len(segs)))
        for i in range(0, len(X), 256):
            _, chi, cnt = self.residuals(X[i:i + 256])
            for k, s in enumerate(segs):
                C[i:i + 256, k] = (chi * cnt)[:, s].sum(1)
                Kc[i:i + 256, k] = cnt[:, s].sum(1)
        rows, rhs, wts = [], [], []
        for k in range(len(segs)):
            a, b = k, (k + 1) % len(segs)
            sel = np.r_[segs[a], segs[b]]
            nok = self.ok[sel].sum()
            if nok < 2 * MIN_SEG:
                continue
            c = np.where(Kc[:, a] + Kc[:, b] >= 0.5 * nok, C[:, a] + C[:, b], np.inf)
            j = int(np.argmin(c))
            if not np.isfinite(c[j]):
                continue
            rx, ry = self.P[sel].mean(0) - self.c0
            # dx = vx + kx rx + (sh - w) ry ; dy = vy + (sh + w) rx + ky ry
            rows += [[1, 0, rx, 0, -ry, ry], [0, 1, 0, ry, rx, rx]]
            rhs += [X[j, 0], X[j, 1]]
            wts += [nok, nok]
        if len(rows) < 6:
            return None
        A, y, w = np.array(rows, float), np.array(rhs), np.sqrt(np.array(wts, float))
        return np.linalg.lstsq(A * w[:, None], y * w, rcond=None)[0]

    def jac_u(self, x):
        """d(normal displacement)/d(motion) per point at motion x: (n, 4) or (n, 6)."""
        r = self.P - self.c0
        N = self.N
        if len(x) == 6:
            w = x[4]
            if EXACT_TURN:
                dw = np.stack([np.sin(w) * r[:, 0] - np.cos(w) * r[:, 1], np.cos(w) * r[:, 0] + np.sin(w) * r[:, 1]], 1)
            else:
                dw = np.stack([-r[:, 1], r[:, 0]], 1)
            cols = [np.tile([1.0, 0.0], (len(r), 1)), np.tile([0.0, 1.0], (len(r), 1)), np.stack([r[:, 0], 0 * r[:, 0]], 1),
                    np.stack([0 * r[:, 1], r[:, 1]], 1), dw, np.stack([r[:, 1], r[:, 0]], 1)]
        else:
            cols = [np.tile([1.0, 0.0], (len(r), 1)), np.tile([0.0, 1.0], (len(r), 1)), r, np.stack([-r[:, 1], r[:, 0]], 1)]
        return np.stack([(c * N).sum(1) for c in cols], 1)

    def lm(self, x0, sig, lo, hi, sel=None, iters=60):
        """Least cost from x0: the cost as cost() (each counted point's capped chi, over sel) plus (x / sig)^2.
        Each step: the points within the cap and beyond the dead zone as least squares in their offsets (an offset
        moves with the normal displacement), damped (Levenberg-Marquardt); a step is taken only if the cost falls."""
        n = len(self.P)
        sel = np.ones(n, bool) if sel is None else np.asarray(sel)
        if sel.dtype != bool:
            m_ = np.zeros(n, bool); m_[sel] = True; sel = m_
        nok = max(int(self.ok[sel].sum()), 1)
        sig = np.asarray(sig, float)
        ip = 1.0 / sig ** 2
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)

        def obj(x):
            _, chi, cnt = self.residuals(x[None])
            c = ((chi * cnt)[0, sel]).sum() / B_CORR
            if cnt[0, sel].sum() < 0.5 * nok:
                return np.inf
            return c + float((x ** 2 * ip).sum())

        x = np.clip(np.asarray(x0, float), lo, hi)
        c = obj(x)
        lam = 1e-3
        for _ in range(iters):
            off, chi, cnt = [a[0] for a in self.residuals(x[None])]
            var = self.last_var[0] + 2 * SYS**2
            use = sel & cnt & (chi < CHI1) & np.isfinite(off) & (np.abs(off) > DEAD)
            sq = np.sqrt(var[use])
            e = (off[use] - np.sign(off[use]) * DEAD) / sq
            J = self.jac_u(x)[use] / sq[:, None]
            g = J.T @ e / B_CORR + x * ip
            Hm = J.T @ J / B_CORR + np.diag(ip)
            moved = False
            for _ in range(12):
                A = Hm + lam * np.diag(np.diag(Hm) + 1e-9)
                try:
                    step = -np.linalg.solve(A, g)
                except np.linalg.LinAlgError:
                    lam *= 10
                    continue
                xn = np.clip(x + step, lo, hi)
                cn = obj(xn)
                if cn < c - 1e-9:
                    moved = np.abs(xn - x).max() > 1e-6
                    x, c, lam = xn, cn, max(lam / 3, 1e-7)
                    break
                lam *= 4
            if not moved:
                break
        return x, c

    def lm_t_batch(self, X0, sel, iters=10):
        """(2026-11-15, speed) lm over the translation only, for many starts at once: the same cost (each counted
        point's capped chi over sel, no prior), the same damped Gauss-Newton steps and acceptance (a step only if
        the cost falls; damping per start), the residuals of all starts in one call. -> X (M, 6), cost (M,)"""
        n = len(self.P)
        sel = np.asarray(sel)
        if sel.dtype != bool:
            m_ = np.zeros(n, bool); m_[sel] = True; sel = m_
        nok = max(int(self.ok[sel].sum()), 1)
        lo, hi = -U, U

        def obj(X):
            _, chi, cnt = self.residuals(X)
            c = (chi * cnt)[:, sel].sum(1) / B_CORR
            return np.where(cnt[:, sel].sum(1) < 0.5 * nok, np.inf, c)

        X = np.array(X0, float)
        X[:, 2:] = 0.0
        X[:, :2] = np.clip(X[:, :2], lo, hi)
        c = obj(X)
        lam = np.full(len(X), 1e-3)
        live = np.ones(len(X), bool)
        Nn = self.N
        for _ in range(iters):
            if not live.any():
                break
            L = np.flatnonzero(live)
            off, chi, cnt = self.residuals(X[L])
            var = self.last_var + 2 * SYS ** 2
            use = sel[None] & cnt & (chi < CHI1) & np.isfinite(off) & (np.abs(off) > DEAD)
            sq = np.sqrt(np.where(use, var, 1.0))
            e = np.where(use, (np.nan_to_num(off) - np.sign(np.nan_to_num(off)) * DEAD) / sq, 0.0)
            Jw = np.where(use[..., None], Nn[None] / sq[..., None], 0.0)  # (m, n, 2)
            g = np.einsum("mni,mn->mi", Jw, e) / B_CORR
            Hm = np.einsum("mni,mnj->mij", Jw, Jw) / B_CORR
            moved = np.zeros(len(L), bool)
            pend = np.ones(len(L), bool)
            lamL = lam[L].copy()
            for _ in range(12):
                if not pend.any():
                    break
                P_ = np.flatnonzero(pend)
                d = np.diagonal(Hm[P_], axis1=1, axis2=2)
                A = Hm[P_] + lamL[P_, None, None] * (np.eye(2)[None] * (d + 1e-9)[:, None, :])
                det = A[:, 0, 0] * A[:, 1, 1] - A[:, 0, 1] * A[:, 1, 0]
                okd = np.abs(det) > 1e-300
                inv = np.stack([np.stack([A[:, 1, 1], -A[:, 0, 1]], -1), np.stack([-A[:, 1, 0], A[:, 0, 0]], -1)], 1) / np.where(okd, det, 1.0)[:, None, None]
                step = -np.einsum("mij,mj->mi", inv, g[P_])
                Xn = X[L[P_]].copy()
                Xn[:, :2] = np.clip(Xn[:, :2] + step, lo, hi)
                cn = obj(Xn)
                acc = okd & (cn < c[L[P_]] - 1e-9)
                for j, a in zip(P_, acc):
                    pass
                Ai = P_[acc]
                if len(Ai):
                    moved[Ai] = np.abs(Xn[acc] - X[L[Ai]]).max(1) > 1e-6
                    X[L[Ai]] = Xn[acc]
                    c[L[Ai]] = cn[acc]
                    lamL[Ai] = np.maximum(lamL[Ai] / 3, 1e-7)
                    pend[Ai] = False
                Ri = P_[~acc]
                lamL[Ri] *= np.where(okd[~acc], 4.0, 10.0)
            lam[L] = lamL
            live[L[~moved]] = False
        return X, c

    def refine(self, f, x0, scale, lo, hi, sig, sel=None):
        """One start's refinement: the pattern search on f, or lm on the same cost."""
        if OPT == "lm":
            return self.lm(x0, sig, lo, hi, sel)
        return psearch(f, x0, scale=scale, lo=lo, hi=hi)

    def turn_grid(self):
        """The best of the translation grid at every turn (2026-11-14: a limb turning 0.29 rad a frame; with no turn
        the best translation slid 36 px along it, and the search from there never reached the turn). Turn step:
        the farthest point moves one translation step (1 px) per turn step."""
        rmax = max(float(np.linalg.norm(self.P - self.c0, axis=1).max()), 1.0)
        ws = np.arange(-W_MAX, W_MAX + 1e-9, 1.0 / rmax)
        g = np.arange(-U, U + 0.5, 1.0)
        vx, vy = np.meshgrid(g, g)
        best = (np.inf, None)
        for w in ws:
            G = np.stack([vx.ravel(), vy.ravel(), 0 * vx.ravel(), 0 * vx.ravel(), np.full(vx.size, w), 0 * vx.ravel()], 1)
            S = np.concatenate([self.cost(G[i : i + 512]) for i in range(0, len(G), 512)])
            j = int(np.argmin(S))
            if S[j] < best[0]:
                best = (S[j], G[j])
        return best[1]

    def solve_edges(self, iters=6, kc=int(os.environ.get("C8_EMKC", "1000"))):
        """(user, 2026-11-14) the motion computed from edge correspondences, not searched: each edge (the outline cut
        at its corners, segments_by_turn) matched alone by a translation (the whole-pixel grid, as solve's; its local
        minima that pass chance for the edge, up to kc); each candidate gives its points' measured normal motions
        (the crossing it picks: u = N.t - off, points within the cap). The six motion numbers then from those
        equations, N_i . disp_i(x) = u_i, weighted least squares (Gauss-Newton for the exact turn); each edge takes
        the candidate nearest the motion, an edge that does not fit the motion (its chi beyond chance for its
        points) is left out, and the motion is solved again, until nothing changes. Then lm from there on the cost.
        -> x, cost, info (per edge: candidate used or why not)."""
        n = len(self.P)
        g = np.arange(-U, U + 0.5, 1.0)
        vx, vy = np.meshgrid(g, g)
        G = np.stack([vx.ravel(), vy.ravel()] + [0 * vx.ravel()] * 4, 1)
        CP = np.zeros((len(G), n), np.float32)
        KP = np.zeros((len(G), n), bool)
        for i in range(0, len(G), 256):
            _, chi, cnt = self.residuals(G[i:i + 256])
            CP[i:i + 256] = chi * cnt
            KP[i:i + 256] = cnt
        nok = max(int(self.ok.sum()), 1)
        S = np.where(KP.sum(1) >= 0.5 * nok, CP.sum(1) / B_CORR, np.inf)
        self.grid = S.reshape(vx.shape)
        j0 = int(np.argmin(S))
        segs = segments_by_turn(self.N)
        # each edge's candidates: local minima of its own translation cost that pass chance (2 numbers fitted)
        cands = []
        for s in segs:
            ne = max(int(self.ok[s].sum()), 1)
            cs = np.where(KP[:, s].sum(1) >= 0.5 * ne, CP[:, s].sum(1) / B_CORR, np.inf).reshape(vx.shape)
            pad = np.pad(cs, 1, constant_values=np.inf)
            nb = np.min([pad[1 + a:1 + a + cs.shape[0], 1 + b:1 + b + cs.shape[1]] for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b], 0)
            lim = ME.chi2_level(ME.ALPHA, max(int(round(KP[:, s].sum(1).max() / B_CORR)) - 2, 1))
            # local minima of the whole-pixel map, each refined to its sub-pixel translation on this edge alone
            # (walker f130 p43: a bottom edge 0.5 px off its grid point costs 75 against 41; 1.3 at its own place)
            idx = np.flatnonzero((cs <= nb) & np.isfinite(cs))
            idx = idx[np.argsort(cs.ravel()[idx])][:kc]
            cl = []
            lo_t = np.r_[-U, -U, 0.0, 0.0, 0.0, 0.0]
            hi_t = np.r_[U, U, 0.0, 0.0, 0.0, 0.0]
            if BATCH and len(idx):
                XT, CT = self.lm_t_batch(G[idx], s, iters=10)
                OFF, CHI, CNT = self.residuals(XT)
                VAR = self.last_var + 2 * SYS ** 2
            for kk, k in enumerate(idx):
                if BATCH:
                    xt, ct = XT[kk], CT[kk]
                    off, chi, cnt = OFF[kk], CHI[kk], CNT[kk]
                else:
                    xt, ct = self.lm(G[k], [np.inf] * 6, lo_t, hi_t, s, iters=10)
                    off, chi, cnt = [a[0] for a in self.residuals(xt[None])]
                lim_k = ME.chi2_level(ME.ALPHA, max(int(round(cnt[s].sum() / B_CORR)) - 2, 1))
                if not ct <= lim_k or any(np.hypot(*(xt[:2] - c_["t"])) < 0.5 for c_ in cl):
                    continue
                var = VAR[kk] if BATCH else self.last_var[0] + 2 * SYS ** 2
                use = np.zeros(n, bool)
                use[s] = True
                use &= cnt & np.isfinite(off) & (chi < CHI1)
                if use.sum() < 2:
                    continue
                u = self.N @ xt[:2] - off
                sure_c = False
                if SURE:
                    sure_c = self.outside_sure(xt, off, use)
                cl.append(dict(t=xt[:2].copy(), use=use, u=np.where(use, u, 0.0), var=np.where(use, var, 1.0), cost=float(ct), sure=sure_c))
            cands.append(cl)

        def pred(x):
            return (self.disp(x[None])[0] * self.N).sum(1)

        def solve_from(corr, x):
            rows = np.zeros(n, bool)
            u = np.zeros(n)
            w = np.ones(n)
            for use_, u_, v_ in corr:
                rows |= use_
                u[use_] = u_[use_]
                w[use_] = 1.0 / v_[use_]
            if rows.sum() < 6:
                return None
            sw = np.sqrt(w[rows] / B_CORR)

            def gn(x, free):
                for _ in range(4):
                    J = self.jac_u(x)[rows][:, free]
                    r = u[rows] - pred(x)[rows]
                    dx, *_ = np.linalg.lstsq(J * sw[:, None], r * sw, rcond=None)
                    x = x.copy()
                    x[free] = np.clip(x[free] + dx, self.lo[free], self.hi[free])
                    if np.abs(dx).max() < 1e-4:
                        break
                return x, float((((u[rows] - pred(x)[rows]) * sw) ** 2).sum())

            # (2026-11-14) nested: the shift, then the growths, the turn, the shear, each kept only if the chi falls
            # beyond chance for the numbers it adds (a strip's two sides cannot fix its motion along them: aperture)
            x = x.copy()
            x[2:] = 0.0
            # (2026-11-15, walker f50 p74) the shift too: first along the direction the normals fix best, the other
            # direction only if it lowers the chi beyond chance for one number (one straight edge fixes only its
            # normal part; the part along it stays where x had it)
            Nr = self.N[rows] * sw[:, None]
            ev, V = np.linalg.eigh(Nr.T @ Nr)
            e1 = V[:, 1]
            x1 = x.copy()
            for _ in range(4):
                r = u[rows] - pred(x1)[rows]
                a_ = (self.N[rows] @ e1) * sw
                t_ = float((a_ * r * sw).sum() / max((a_ * a_).sum(), 1e-12))
                x1[:2] = np.clip(x1[:2] + t_ * e1, self.lo[:2], self.hi[:2])
                if abs(t_) < 1e-4:
                    break
            chi1 = float((((u[rows] - pred(x1)[rows]) * sw) ** 2).sum())
            x2, chi = gn(x1, np.array([0, 1]))
            if chi1 - chi > ME.chi2_level(ME.ALPHA, 1):
                x = x2
            else:
                x, chi = x1, chi1
            free = [0, 1]
            for add in ([2, 3], [4], [5]):
                x2, chi2 = gn(x, np.array(free + add))
                if chi - chi2 > ME.chi2_level(ME.ALPHA, len(add)):
                    x, chi, free = x2, chi2, free + add
            return x

        def edge_at(x):
            """Per edge at motion x: passes (its cost within chance), and its correspondences there."""
            off, chx, cnx = [a[0] for a in self.residuals(x[None])]
            var = self.last_var[0] + 2 * SYS ** 2
            u = pred(x) - off
            res = []
            for s_ in segs:
                ne = max(int(self.ok[s_].sum()), 1)
                ce = (chx * cnx)[s_].sum() / B_CORR if cnx[s_].sum() >= 0.5 * ne else np.inf
                ok_ = ce <= ME.chi2_level(ME.ALPHA, max(int(round(cnx[s_].sum() / B_CORR)), 1))
                use = np.zeros(n, bool)
                use[s_] = True
                use &= cnx & np.isfinite(off) & (chx < CHI1)
                res.append((ok_, (use, np.where(use, u, 0.0), np.where(use, var, 1.0))))
            return res

        # (2026-11-14) each edge: if it already fits the motion, its correspondences there; if not, the candidate
        # whose translation is nearest the motion's displacement of the edge (2-D); an edge on a candidate that
        # still does not fit after the solve is left out the next time (another thing's edge, or none then)
        def iterate(x, allowed):
            out = [False] * len(segs)
            state = None
            how = ["no candidate"] * len(segs)
            for it in range(iters):
                ea = edge_at(x)
                dmean = [self.disp(x[None])[0][s_].mean(0) for s_ in segs]
                corr, st_, how = [], [], []
                for e, (ok_, cr) in enumerate(ea):
                    if not allowed[e]:
                        st_.append(("skip", None)); how.append("not used yet")
                    elif ok_:
                        corr.append(cr); st_.append(("fit", None)); how.append("fits the motion")
                    elif out[e]:
                        st_.append(("out", None)); how.append("left out (does not fit the motion)")
                    elif cands[e]:
                        k = int(np.argmin([np.hypot(*(c_["t"] - dmean[e])) for c_ in cands[e]]))
                        c_ = cands[e][k]
                        corr.append((c_["use"], c_["u"], c_["var"])); st_.append(("cand", k))
                        how.append(f"candidate t ({c_['t'][0]:+.0f},{c_['t'][1]:+.0f}) of {len(cands[e])}")
                    else:
                        st_.append(("none", None)); how.append("no candidate within chance")
                x1 = solve_from(corr, x)
                if os.environ.get("C8_EMDBG"): print("   it", it, st_, "x", None if x1 is None else np.round(x1, 3))
                if x1 is None or st_ == state:
                    break
                ea1 = edge_at(x1)
                out = [out[e] or (st_[e][0] == "cand" and not ea1[e][0]) for e in range(len(segs))]
                x, state = x1, st_
            return x, how

        def pick(x):
            xl, cl = self.lm(x, [np.inf] * 6, self.lo, self.hi)
            _, _, cnt = self.residuals(xl[None])
            return xl, cl, chi_z(cl, cnt[0].sum() / B_CORR - 6)

        everyone = [True] * len(segs)
        xa, how = iterate(np.r_[G[j0, :2], 0.0, 0.0, 0.0, 0.0], everyone)
        x, c, za = pick(xa)
        self.sure_info = None
        if SURE:
            # (user, 2026-11-15) a sure edge: exactly one candidate whose correspondence matches on both sides (inside
            # by the crossing itself, outside by outside_r2 at ALPHA); two or more such places: ambiguous, not sure.
            # The sure edges' correspondences then fix only what they can (nested: a shift along a lone straight edge
            # is not fixed by it and stays at the whole start's), then every edge joins as before.
            sure = [sum(c_["sure"] for c_ in cl) == 1 for cl in cands]
            if any(sure):
                corr_s = [next((c_["use"], c_["u"], c_["var"]) for c_ in cands[e] if c_["sure"]) for e in range(len(segs)) if sure[e]]
                xs1 = solve_from(corr_s, x.copy())
                if xs1 is not None:
                    xb, how_b = iterate(xs1, everyone)
                    xb, cb, zb = pick(xb)
                    self.sure_info = dict(sure=sure, x_whole=x.copy(), c_whole=c, z_whole=za, x_sure=xb.copy(), c_sure=cb, z_sure=zb, x_sure0=xs1.copy())
                    if zb < za:
                        x, c, how = xb, cb, how_b
        info = how
        self.edge_info = (segs, info)
        return x, c

    def solve(self, prior=True):
        if EDGEMOT:
            return self.solve_edges()
        g = np.arange(-U, U + 0.5, 1.0)
        vx, vy = np.meshgrid(g, g)
        G = np.stack([vx.ravel(), vy.ravel(), 0 * vx.ravel(), 0 * vx.ravel()], 1)
        S = np.concatenate([self.cost(G[i : i + 256]) for i in range(0, len(G), 256)])
        self.grid = S.reshape(vx.shape)
        j = int(np.argmin(S))
        if AFFINE:
            # each growth and the shear with the growth prior, the turn with the turn prior
            pri = (lambda X: ((X[:, 2] / SIGMA_K) ** 2 + (X[:, 3] / SIGMA_K) ** 2 + (X[:, 4] / SIGMA_W) ** 2 + (X[:, 5] / SIGMA_K) ** 2)) if prior else (lambda X: 0.0)  # noqa: E731
            f = lambda X: self.cost(X) + pri(X)  # noqa: E731
            LO, HI = self.lo, self.hi
            # two starts (2026-11-13: from no growth alone the search stopped where a shrinking face's two sides
            # pull apart, cost 108 against 8 at its true shrink): no growth, and the affine motion that best
            # carries the neighbouring segment pairs' own translations
            best = None
            starts = [np.r_[G[j, :2], 0.0, 0.0, 0.0, 0.0], self.line_start(f, self.pairs_affine(G[j, :2])) if KPX else self.pairs_affine(G[j, :2])]
            if TURN_GRID:
                starts.append(self.turn_grid())
            for x0 in starts:
                if x0 is None:
                    continue
                x0 = np.clip(x0, LO, HI)
                sig = [np.inf, np.inf, SIGMA_K, SIGMA_K, SIGMA_W, SIGMA_K] if prior else [np.inf] * 6
                x, c = self.refine(f, x0, [1, 1, 0.02, 0.02, 0.02, 0.02], LO, HI, sig)
                if best is None or c < best[1]:
                    best = (x, c)
            return best
        pri = (lambda X: (X[:, 2] / SIGMA_K) ** 2 + (X[:, 3] / SIGMA_W) ** 2) if prior else (lambda X: 0.0)  # noqa: E731
        f = lambda X: self.cost(X) + pri(X)  # noqa: E731
        x, c = psearch(f, G[j], scale=[1, 1, 0.02, 0.02], lo=[-U, -U, -V7.SCALE_MAX, -W_MAX], hi=[U, U, V7.SCALE_MAX, W_MAX])
        return x, c


# ---- segments for looking at residuals (user, 2026-11-13): by how far the normal turns. A corner: the normal
# turns at least CORNER_DEG within a few points; a smooth bend: a segment's normal may turn at most MAX_DEG, the
# segments as long as possible. The velocity is fitted on the whole outline and does not use them. ----
CORNER_DEG = float(os.environ.get("CORNER_DEG", "45"))
MAX_DEG = float(os.environ.get("MAX_DEG", "135"))


MIN_SEG = V4.MIN_EDGE  # a segment: at least 8 outline points (user)
DIR_WIN = V4.MIN_EDGE  # a direction: the mean normal over at least 8 points (user)


def smooth_normals(N, win=DIR_WIN):
    """Each point's direction from the mean of the normals over win consecutive points (i - win/2 .. i + win/2 - 1)."""
    n = len(N)
    k = np.arange(win) - win // 2
    M = N[(np.arange(n)[:, None] + k[None]) % n].mean(1)
    return M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-9)


def segments_by_turn(N, corner_deg=CORNER_DEG, max_deg=MAX_DEG, win=DIR_WIN, min_seg=MIN_SEG):
    """Closed outline normals N (n, 2) -> list of index arrays (consecutive, wrapping). A corner at i: the
    direction of the win points before i and of the win points from i differ by corner_deg or more (strongest
    first, corners at least min_seg apart). Segments under min_seg points join the neighbour nearer in direction;
    a segment whose direction turns over max_deg is cut into the fewest equal-turn parts, each min_seg or more."""
    n = len(N)
    S = smooth_normals(N, win)
    ang = np.arctan2(S[:, 1], S[:, 0])
    h = win // 2
    before, after = np.roll(ang, h), np.roll(ang, -h)  # windows i-win..i-1 and i..i+win-1
    turn = np.degrees(np.abs(np.angle(np.exp(1j * (after - before)))))
    cand = np.nonzero(turn >= corner_deg)[0]
    corners = []
    for i in cand[np.argsort(-turn[cand], kind="stable")]:
        if all(min(abs(i - c), n - abs(i - c)) >= min_seg for c in corners):
            corners.append(int(i))
    corners = sorted(corners)
    if not corners:
        corners = [0]
    segs = []
    for k, c in enumerate(corners):
        e = corners[(k + 1) % len(corners)]
        L = (e - c) % n or n
        segs.append((c + np.arange(L)) % n)
    # short segments join the neighbour nearer in direction (the shortest first)
    def mdir(s):
        v = S[s].mean(0)
        return v / max(np.linalg.norm(v), 1e-9)
    while len(segs) > 1:
        lens = [len(s) for s in segs]
        k = int(np.argmin(lens))
        if lens[k] >= min_seg:
            break
        p, q = (k - 1) % len(segs), (k + 1) % len(segs)
        dk = mdir(segs[k])
        j = p if mdir(segs[p]) @ dk >= mdir(segs[q]) @ dk else q
        if j == p:
            segs[p] = np.r_[segs[p], segs[k]]
        else:
            segs[q] = np.r_[segs[k], segs[q]]
        del segs[k]
    out = []
    for idx in segs:
        L = len(idx)
        un = np.degrees(np.unwrap(ang[idx]))
        total = un.max() - un.min()
        parts = max(1, min(int(np.ceil(total / max_deg - 1e-9)), L // min_seg))
        if parts == 1:
            out.append(idx)
            continue
        cum = np.r_[0, np.cumsum(np.abs(np.diff(un)))]
        cuts = [int(np.searchsorted(cum, cum[-1] * j / parts)) for j in range(1, parts)]
        bounds = [0] + cuts + [L]
        for j in range(1, len(bounds) - 1):  # keep each part min_seg or more
            bounds[j] = int(np.clip(bounds[j], bounds[j - 1] + min_seg, L - min_seg * (len(bounds) - 1 - j)))
        for a_, b_ in zip(bounds[:-1], bounds[1:]):
            out.append(idx[a_:b_])
    return out


def seg_fit(O, sel, centre_v, span=8.0):
    """A segment alone, translation only: its best (vx, vy) and how far each can go within +1 of its least cost
    (on a 0.25 px grid about the whole fit, +-span)."""
    g = np.arange(-span, span + 0.125, 0.25)
    gx, gy = np.meshgrid(g + centre_v[0], g + centre_v[1])
    X = np.stack([gx.ravel(), gy.ravel(), 0 * gx.ravel(), 0 * gx.ravel()], 1)
    def part(Xb):
        _, chi, cnt = O.residuals(Xb)
        return ((chi * cnt)[:, sel]).sum(1)

    c = np.concatenate([part(X[i:i + 512]) for i in range(0, len(X), 512)]) / B_CORR
    j = int(np.argmin(c))
    w = c <= c[j] + 1
    return X[j, :2], c[j], (X[w, 0].min(), X[w, 0].max()), (X[w, 1].min(), X[w, 1].max())


def pair_fit(O, sel, about, span=12.0):
    """Two neighbouring segments together (one alone has too little spread of direction for a 2-D motion;
    user 2026-11-13), translation only: best (vx, vy) on a 0.25 px grid about `about`, its least cost, and its
    covariance from a quadratic fitted to the cost within 2 px of the best (None where that is not a bowl)."""
    g = np.arange(-span, span + 0.125, 0.25)
    gx, gy = np.meshgrid(g + about[0], g + about[1])
    X = np.stack([gx.ravel(), gy.ravel(), 0 * gx.ravel(), 0 * gx.ravel()], 1)

    def part(Xb):
        _, chi, cnt = O.residuals(Xb)
        return ((chi * cnt)[:, sel]).sum(1)

    c = np.concatenate([part(X[i:i + 512]) for i in range(0, len(X), 512)]) / B_CORR
    j = int(np.argmin(c))
    near = np.hypot(X[:, 0] - X[j, 0], X[:, 1] - X[j, 1]) <= 2.0
    dx, dy = X[near, 0] - X[j, 0], X[near, 1] - X[j, 1]
    A = np.stack([np.ones_like(dx), dx, dy, dx * dx, dx * dy, dy * dy], 1)
    co = np.linalg.lstsq(A, c[near], rcond=None)[0]
    Hm = np.array([[2 * co[3], co[4]], [co[4], 2 * co[5]]])
    cov = None
    if np.all(np.linalg.eigvalsh(Hm) > 1e-6):
        cov = 2 * np.linalg.inv(Hm)  # cost ~ chi^2: cov = (H / 2)^-1
    return X[j, :2], c[j], cov


# ---- parts that move apart (user, 2026-11-13: every edge may move on its own, as a person in one colour moves
# hands and feet apart from the body). A part is a run of neighbouring segments along the outline (an arm goes out
# and comes back along it), at least two of them (one alone has too little spread of direction for a 2-D motion).
# The whole outline is one part first; a part is cut in two only where the two halves' own motions lower the cost
# by more than chance would at ALPHA for the extra motion's 2 numbers; the halves are then tried again. ----
def split_parts(O, segs, whole, span=12.0, step=0.25):
    """Each part with the whole outline's own motion model (affine with its priors, 2026-11-13: translation-only
    parts against an affine whole took a face's perspective growth for two motions). Start points from a
    translation grid about the whole fit `whole` (its full motion), and that motion. Returns a list of (segment indices, motion, cost)."""
    whole = np.asarray(whole, float)
    about = whole[:2]
    g = np.arange(-span, span + step / 2, step)
    gx, gy = np.meshgrid(g + about[0], g + about[1])
    X = np.stack([gx.ravel(), gy.ravel(), 0 * gx.ravel(), 0 * gx.ravel()], 1)
    m = len(segs)
    C = np.zeros((len(X), m))
    Kc = np.zeros((len(X), m))
    Ko = np.array([O.ok[s].sum() for s in segs], float)
    for i in range(0, len(X), 256):
        _, chi, cnt = O.residuals(X[i:i + 256])
        for j, s in enumerate(segs):
            C[i:i + 256, j] = (chi * cnt)[:, s].sum(1) / B_CORR
            Kc[i:i + 256, j] = cnt[:, s].sum(1)
    dof = 6 if AFFINE else 4
    lim = ME.chi2_level(ME.ALPHA, dof)
    K_, W_ = V7.SCALE_MAX, W_MAX
    cache = {}

    def fit(run):
        key = tuple(int(r) for r in run)
        if key in cache:
            return cache[key]
        sel = np.concatenate([segs[j] for j in run])
        nok = max(int(O.ok[sel].sum()), 1)
        c = C[:, run].sum(1)
        c = np.where(Kc[:, run].sum(1) >= 0.5 * nok, c, np.inf)
        j = int(np.argmin(c))

        def f(Xm):
            _, chi, cnt = O.residuals(Xm)
            cc = (chi * cnt)[:, sel].sum(1) / B_CORR
            cc = np.where(cnt[:, sel].sum(1) >= 0.5 * nok, cc, np.inf)
            if AFFINE:
                return cc + (Xm[:, 2] / SIGMA_K) ** 2 + (Xm[:, 3] / SIGMA_K) ** 2 + (Xm[:, 4] / SIGMA_W) ** 2 + (Xm[:, 5] / SIGMA_K) ** 2
            return cc + (Xm[:, 2] / SIGMA_K) ** 2 + (Xm[:, 3] / SIGMA_W) ** 2

        # starts: the part's own best translation, the whole outline's motion, and (with a turn now free, 2026-11-14)
        # the affine motion carrying the run's neighbouring segment pairs' own translations (as the whole fit's)
        starts = [np.r_[X[j, :2], np.zeros(len(whole) - 2)], whole]
        if AFFINE:
            pa = pairs_start(run)
            if pa is not None:
                starts.append(O.line_start(f, pa) if KPX else np.clip(pa, O.lo, O.hi))
        res = []
        for x0 in starts:
            if AFFINE:
                res.append(O.refine(f, x0, [1, 1, 0.02, 0.02, 0.02, 0.02], O.lo, O.hi,
                                    [np.inf, np.inf, SIGMA_K, SIGMA_K, SIGMA_W, SIGMA_K], sel))
            else:
                res.append(psearch(f, x0, scale=[1, 1, 0.02, 0.02], lo=[-U, -U, -K_, -W_], hi=[U, U, K_, W_]))
        x, cc = min(res, key=lambda r: r[1])
        cache[key] = (x, float(cc))
        return cache[key]

    def pairs_start(run):
        rows, rhs, wts = [], [], []
        ring = len(run) == m
        for i in range(len(run) if ring else len(run) - 1):
            a, b = run[i], run[(i + 1) % len(run)]
            sel = np.r_[segs[a], segs[b]]
            nok = O.ok[sel].sum()
            if nok < 2 * MIN_SEG:
                continue
            c = np.where(Kc[:, a] + Kc[:, b] >= 0.5 * nok, C[:, a] + C[:, b], np.inf)
            jj = int(np.argmin(c))
            if not np.isfinite(c[jj]):
                continue
            rx, ry = O.P[sel].mean(0) - O.c0
            rows += [[1, 0, rx, 0, -ry, ry], [0, 1, 0, ry, rx, rx]]
            rhs += [X[jj, 0], X[jj, 1]]
            wts += [nok, nok]
        if len(rows) < 6:
            return None
        A_, y_, w_ = np.array(rows, float), np.array(rhs), np.sqrt(np.array(wts, float))
        return np.linalg.lstsq(A_ * w_[:, None], y_ * w_, rcond=None)[0]

    def best_cut(run, closed):
        L = len(run)
        if closed:  # two arcs of the ring, each two segments or more
            pairs = [(np.roll(run, -a)[:b], np.roll(run, -a)[b:]) for a in range(L) for b in range(2, L - 1)]
        else:
            pairs = [(run[:b], run[b:]) for b in range(2, L - 1)]
        best = None
        for A, B in pairs:
            (va, ca), (vb, cb) = fit(A), fit(B)
            if best is None or ca + cb < best[0]:
                best = (ca + cb, A, va, ca, B, vb, cb)
        return best

    out = []
    todo = [(np.arange(m), True)]
    while todo:
        run, closed = todo.pop()
        v, c = fit(run)
        b = best_cut(run, closed) if len(run) >= 4 else None
        if b is not None and np.isfinite(b[0]) and c - b[0] > lim:
            todo += [(b[1], False), (b[4], False)]
        else:
            out.append((run, v, c))
    return out


def disp_at(O, x, pts):
    """(2026-11-15) the displacement now - then of motion x (6 numbers, about the outline's centre O.c0) at any
    points pts (n, 2), not only the outline's: the same formula as Outline.disp."""
    x = np.asarray(x, float)
    r = np.asarray(pts, float) - O.c0
    if len(x) == 6:
        kx, ky, w, sh = x[2:6]
        if EXACT_TURN:
            cw, sw = 1.0 - np.cos(w), np.sin(w)
            dx = (kx + cw) * r[:, 0] + (sh - sw) * r[:, 1]
            dy = (sh + sw) * r[:, 0] + (ky + cw) * r[:, 1]
        else:
            dx = kx * r[:, 0] + (sh - w) * r[:, 1]
            dy = (sh + w) * r[:, 0] + ky * r[:, 1]
        return x[None, :2] + np.stack([dx, dy], 1)
    return x[None, :2] + x[2] * r + x[3] * np.stack([-r[:, 1], r[:, 0]], 1)


def piece_motions(lab, noisy_then, sn, st, valid, unit, raw, H, pieces_wanted, floor_prob=None, min_area=30):
    """(user, 2026-11-15) each piece's own motion from its whole outline (solve as configured), and whether it is
    ground. A motion counts only if its fit passes chance: cost <= chi2(ALPHA, counted/B_CORR - 6), as the
    calibration's match. Ground: the floor network says floor (its mean over the piece above one half) AND the
    piece's outline matches the frame before under no motion of its own (the camera's motion H only), within
    chance: cost(0) <= chi2(ALPHA, counted/B_CORR). Both cues needed; a piece whose outline cannot be tested is
    not ground (unknown is not evidence).
    -> {q: dict(x (or None), O (or None), ground, cost, lim, cost0, lim0, net, why)}"""
    res = {}
    for q in pieces_wanted:
        m = lab == q
        e = dict(x=None, O=None, ground=False, cost=np.nan, lim=np.nan, cost0=np.nan, lim0=np.nan,
                 net=float(floor_prob[m].mean()) if floor_prob is not None else np.nan, why="")
        res[int(q)] = e
        if m.sum() < min_area:
            e["why"] = "small"
            continue
        ys_, xs_ = np.nonzero(m)
        TE = frame_edges(noisy_then, raw, unit, (xs_.min() - U - 10, ys_.min() - U - 10, xs_.max() + U + 10, ys_.max() + U + 10), H)
        try:
            O = Outline(m, sn, st, valid, unit, V4.piece_gain(m, sn, st, valid), raw_then=raw, H=H, then_edges=TE)
        except Exception as ex:  # an outline too short to measure
            e["why"] = f"no outline ({type(ex).__name__})"
            continue
        if O.ok.sum() < 30:
            e["why"] = "outline not measured"
            continue
        e["O"] = O
        _, chi0, cnt0 = [a[0] for a in O.residuals(np.zeros((1, 6)))]
        n0 = cnt0.sum()
        e["cost0"] = float((chi0 * cnt0).sum() / B_CORR)
        e["lim0"] = float(ME.chi2_level(ME.ALPHA, max(int(round(n0 / B_CORR)), 1)))
        still = n0 >= 0.5 * O.ok.sum() and e["cost0"] <= e["lim0"]
        e["ground"] = bool(still and e["net"] > 0.5)
        x, c = O.solve()
        _, chi, cnt = [a[0] for a in O.residuals(np.asarray(x)[None])]
        e["cost"] = float(c)
        e["lim"] = float(ME.chi2_level(ME.ALPHA, max(int(round(cnt.sum() / B_CORR)) - 6, 1)))
        if np.isfinite(c) and c <= e["lim"]:
            e["x"] = np.asarray(x, float)
        elif e["ground"]:
            e["x"] = np.zeros(6)  # still on the ground: its motion is the camera's
        else:
            e["why"] = "no motion passes chance"
    return res
