"""Edges and corners from the outline's shape alone (user, 2026-11-12).

An edge is a stretch of a piece's outline a smooth curve describes within the boundary's own position noise; a
corner is where no smooth curve does (the direction jumps). The region beyond plays no part: where the outside
changes along a straight edge the edge goes on (that point is set by the other boundary, not by this piece).
Straight: a line alone describes the edge within the noise (then the edge fixes only its normal motion).

Noise: each outline point's boundary is the sub-pixel crossing of the object's colour along its normal, its
variance the colour noise over the profile's steepness (as edge_vel5's boundary term); points without a crossing
are unknown and take no part. Neighbouring points share errors over B_CORR points (measured, edge_bcalib).
Every test at the one rate ALPHA. No other numbers.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import motion_evidence as ME  # noqa: E402
import edge_vel4 as V4  # noqa: E402
from statistics import NormalDist  # noqa: E402

bil = V4.bil
Z1 = NormalDist().inv_cdf(1 - ME.ALPHA)  # one-sided
CHI1 = ME.chi2_level(ME.ALPHA, 1)


def chi2_q(dof):
    """chi2 quantile at 1 - ALPHA for any positive dof (Wilson-Hilferty)."""
    k = max(float(dof), 1e-3)
    return k * (1 - 2 / (9 * k) + Z1 * np.sqrt(2 / (9 * k))) ** 3


def boundary_now(sn, P, N, unit, bleed, step=0.25, mask=None):
    """Each point's sub-pixel boundary along its outward normal: where the colour stops being the object's
    (deep inside, bleed..bleed+2 px; in a piece thinner than that, its deepest 3 depths still inside, from 2 px)
    nearest the outline point; its variance unit / steepness^2. (n,), (n,)."""
    depths = np.arange(2, bleed + 3, dtype=float)
    Xd = P[:, None, :] - depths[None, :, None] * N[:, None, :]
    cd = bil(sn, *Xd.reshape(-1, 2).T).reshape(len(P), len(depths), 3)
    if mask is not None:
        h, w = mask.shape
        qi = np.clip(np.round(Xd).astype(int), 0, [w - 1, h - 1])
        ins = mask[qi[..., 1], qi[..., 0]] > 0
    else:
        ins = np.ones(Xd.shape[:2], bool)
    # the deepest three depths inside
    rank = np.cumsum(ins[:, ::-1], 1)[:, ::-1]
    use = ins & (rank <= 3)
    cnt = use.sum(1)
    a = (cd * use[..., None]).sum(1) / np.maximum(cnt, 1)[:, None]
    lvl = np.sqrt(max(unit, 0.1) * ME.chi2_level(ME.ALPHA, 3))
    ss = np.arange(-bleed, bleed + step / 2, step)
    X = P[:, None, :] + ss[None, :, None] * N[:, None, :]
    c = bil(sn, X[..., 0].ravel(), X[..., 1].ravel()).reshape(len(P), len(ss), 3)
    d = np.sqrt(((c - a[:, None, :]) ** 2).sum(-1))
    s = np.full(len(P), np.nan)
    var = np.full(len(P), np.nan)
    for i in range(len(P)):
        if cnt[i] == 0:
            continue
        inside = d[i] <= lvl
        k = np.nonzero(inside[:-1] & ~inside[1:])[0]
        if not len(k):
            continue
        k = k[np.argmin(np.abs(ss[k]))]
        d0, d1 = d[i, k], d[i, k + 1]
        s[i] = ss[k] + (lvl - d0) / max(d1 - d0, 1e-9) * step
        var[i] = unit / max((d1 - d0) / step, 1e-6) ** 2
    return s, var


def _fit(Q, var, deg):
    """Weighted polynomial y(t) about the chord of Q: returns (chi, dof_eff, coef, cov, frame) or None."""
    ok = np.isfinite(var)
    if ok.sum() < deg + 2:
        return None
    q = Q[ok]
    o = q[0]
    ax = q[-1] - q[0]
    L = np.linalg.norm(ax)
    if L < 1e-6:
        return None
    ax = ax / L
    nx = np.array([-ax[1], ax[0]])
    t = (q - o) @ ax
    y = (q - o) @ nx
    w = 1.0 / np.maximum(var[ok], 1e-6)
    B = np.stack([t**j for j in range(deg + 1)], 1)
    A = (B * w[:, None]).T @ B
    try:
        cov = np.linalg.inv(A)
    except np.linalg.LinAlgError:
        return None
    c = cov @ ((B * w[:, None]).T @ y)
    r = y - B @ c
    chi = float((w * r**2).sum()) / ME_BCORR
    dof = ok.sum() / ME_BCORR - (deg + 1)
    return chi, dof, c, cov * ME_BCORR, (o, ax, nx), t, r * np.sqrt(w)


ME_BCORR = float(os.environ.get("B_CORR", "3.75"))


def passes(Q, var, deg):
    f = _fit(Q, var, deg)
    if f is None:
        return None  # too few known points: cannot tell
    chi, dof = f[0], f[1]
    return bool(chi <= chi2_q(max(dof, 1.0)))


def _tangent(Q, var, end):
    """Direction (unit, along increasing index) at the segment's first (end=0) or last (end=1) point, and its
    angle variance, from the segment's quadratic (or line, if fewer points)."""
    nok = np.isfinite(var).sum()
    deg = 2 if nok >= 6 else 1
    f = _fit(Q, var, deg)
    if f is None:
        return None, np.inf
    chi, dof, c, cov, (o, ax, nx), t, _ = f
    tt = t[-1] if end else t[0]
    g = np.array([0.0, 1.0, 2 * tt])[: deg + 1]
    slope = float(g @ c)
    vs = float(g @ cov @ g)
    d = ax + slope * nx
    d /= np.linalg.norm(d)
    return d, vs / (1 + slope**2) ** 2


def corners(Q, var, min_pts=3):
    """Corner indices of a closed outline Q (n, 2): split where no quadratic fits within the noise (at the point
    farthest from the chord), then keep a split only where the two sides' directions differ beyond chance."""
    n = len(Q)
    if n < 2 * min_pts:
        return []
    ok = np.isfinite(var)
    far = int(np.argmax(np.linalg.norm(Q - Q[0], axis=1)))
    cuts = {0, far}
    todo = [(0, far), (far, n)]
    while todo:
        a, b = todo.pop()
        idx = np.arange(a, b + 1) % n
        if len(idx) < 2 * min_pts:
            continue
        p = passes(Q[idx], var[idx], 2)
        if p is None or p:
            continue
        o, e = Q[idx[0]], Q[idx[-1]]
        ax = e - o
        L = np.linalg.norm(ax)
        if L < 1e-6:
            dist = np.linalg.norm(Q[idx] - o, axis=1)
        else:
            nx = np.array([-ax[1], ax[0]]) / L
            dist = np.abs((Q[idx] - o) @ nx)
        dist = np.where(ok[idx], dist / np.sqrt(np.maximum(var[idx], 1e-6)), -1)
        dist[:min_pts] = -1
        dist[-min_pts:] = -1
        k = int(np.argmax(dist))
        if dist[k] <= 0:
            continue
        m = a + k
        cuts.add(m % n)
        todo += [(a, m), (m, b)]
    cuts = sorted(cuts)
    if len(cuts) < 2:
        return []
    # the joins: a corner only where the directions on the two sides differ beyond chance; the least
    # significant join goes first, then the rest are tested again on the longer sides
    def seg(a, b):
        return np.arange(a, b + (n if b <= a else 0) + 1) % n

    while len(cuts) >= 2:
        worst = None
        for i, c in enumerate(cuts):
            prv, nxt = cuts[i - 1], cuts[(i + 1) % len(cuts)]
            i1, i2 = seg(prv, c), seg(c, nxt)
            d1, v1 = _tangent(Q[i1], var[i1], 1)
            d2, v2 = _tangent(Q[i2], var[i2], 0)
            if d1 is None or d2 is None or not np.isfinite(v1 + v2):
                z2 = 0.0  # unknown: not a corner (it then gives no motion along either side)
            else:
                ang = np.arctan2(d1[0] * d2[1] - d1[1] * d2[0], d1 @ d2)
                z2 = ang**2 / max(v1 + v2, 1e-12)
            if z2 <= CHI1 and (worst is None or z2 < worst[0]):
                worst = (z2, c)
        if worst is None:
            break
        cuts.remove(worst[1])
    return cuts if len(cuts) >= 2 else []


def strip_textured(sn, P, N, unit, bleed, r_in, corr, mask=None):
    """Does the deep strip vary along the edge beyond its noise, once a smooth (quadratic) shading trend is
    taken out? Then its colours, slid along the edge, tell where it went (texture); else they cannot. Only
    strip pixels inside the piece; too few: None (unknown)."""
    deep = np.arange(bleed, bleed + r_in, dtype=float)
    X = P[:, None, :] - deep[None, :, None] * N[:, None, :]
    c = bil(sn, *X.reshape(-1, 2).T).reshape(len(P), r_in, 3)
    keep = np.ones(len(P), bool)
    if mask is not None:
        h, w = mask.shape
        qi = np.clip(np.round(X).astype(int), 0, [w - 1, h - 1])
        keep = (mask[qi[..., 1], qi[..., 0]] > 0).all(1)
    c = c[keep]
    n = len(c)
    if n < 5:
        return None, 0.0, 0.0
    t = np.linspace(-1, 1, n)
    B = np.stack([np.ones(n), t, t**2], 1)
    coef, *_ = np.linalg.lstsq(B, c.reshape(n, -1), rcond=None)
    r = c.reshape(n, -1) - B @ coef
    chi = float((r**2).sum()) / max(unit, 1e-6) / corr
    dof = (n - 3) * r_in * 3 / corr
    q = chi2_q(dof)
    return bool(chi > q), chi, q


# ---- how much an edge tells along itself, continuously (user, 2026-11-13: the nearer a line is to straight, the
# larger its error along itself; not a yes/no) ----
def curvature_fraction(Q, var):
    """The share of the edge's measured bend that is real: its quadratic's bend coefficient c against its own
    noise, E[c_hat^2] = c^2 + var(c), so max(0, 1 - var(c) / c_hat^2). 0: straight within the noise (its
    boundary fixes no motion along it); towards 1: bent well beyond it. Too few known points: 0 (unknown)."""
    f = _fit(Q, var, 2)
    if f is None:
        return 0.0
    c, cov = f[2], f[3]
    vc = float(cov[2, 2])
    c2 = float(c[2]) ** 2
    if not np.isfinite(vc) or c2 <= 0:
        return 0.0
    return max(0.0, 1.0 - vc / c2)


def texture_fraction(sn, P, N, unit, bleed, r_in, corr, mask=None):
    """The share of the deep strip's variation along the edge (smooth shading trend taken out) that is texture,
    not noise: chi against its expectation under noise alone (its dof): max(0, 1 - dof / chi). Unknown: 0."""
    deep = np.arange(bleed, bleed + r_in, dtype=float)
    X = P[:, None, :] - deep[None, :, None] * N[:, None, :]
    c = bil(sn, *X.reshape(-1, 2).T).reshape(len(P), r_in, 3)
    keep = np.ones(len(P), bool)
    if mask is not None:
        h, w = mask.shape
        qi = np.clip(np.round(X).astype(int), 0, [w - 1, h - 1])
        keep = (mask[qi[..., 1], qi[..., 0]] > 0).all(1)
    c = c[keep]
    n = len(c)
    if n < 5:
        return 0.0
    t = np.linspace(-1, 1, n)
    B = np.stack([np.ones(n), t, t**2], 1)
    coef, *_ = np.linalg.lstsq(B, c.reshape(n, -1), rcond=None)
    r = c.reshape(n, -1) - B @ coef
    chi = float((r**2).sum()) / max(unit, 1e-6) / corr
    dof = (n - 3) * r_in * 3 / corr
    if chi <= 0:
        return 0.0
    return max(0.0, 1.0 - dof / chi)
