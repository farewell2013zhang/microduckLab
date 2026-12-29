"""Pieces for contour8: edge_regions' partition, then the dividing lines that lie on no colour change removed.

edge_regions (left as it is: v5-v7 use it) cuts the frame in two steps. Edge pixels: Canny per channel, its
strong level reached by noise alone with chance ALPHA, its weak level with chance one half for pixels that
continue a strong one. Pieces: pixels away from edges, grown by a watershed until they meet; -1 where they meet.
A chain of weak pixels can run through an even colour on noise alone, and the watershed then closes a piece
along it (2026-11-13, figure s308 f80: from the tip of an arm held in front of the torso down to the torso's
lower edge, cutting the torso in two; clean colour on both sides (22, 65, 174), step 0).

The change (user, 2026-11-13): every dividing-line pixel is tested on its own: the colour 1 and 2 px to each
side along the line's normal (the 5x5 blur reaches 2 px, so a real edge still differs there and another edge
further off is not reached), the two sides' difference (a step) and the line's own colour against the sides' mean (a thin line, user
2026-11-13) against the noise, chi2(6) at ALPHA. A run of at least
MIN_EDGE (8, an edge's least length) connected line pixels between the same two pieces with no change: the line
there is not on a colour change, it goes, and the two pieces are one. A shorter run stays (a low-contrast real
edge can show a gap by chance; a wrong join deletes a boundary for good). edge_regions' merge_flat then runs as
before.
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import edge_regions as ER  # noqa: E402
import motion_evidence as ME  # noqa: E402

import functools  # noqa: E402
_chi2 = functools.lru_cache(maxsize=None)(ME.chi2_level)  # (2026-11-15, speed) the same levels, computed once each

NB = os.environ.get("R8_NB", "1") == "1"  # (2026-11-16, speed) numba kernels (r8_nb.py), same steps
MIN_RUN = 8  # px: as edge_vel4.MIN_EDGE, an edge's least length
SIDE = (1.0, 2.0)  # px each side along the normal


def _bil(img, x, y):
    h, w = img.shape[:2]
    x = np.clip(x, 0, w - 1.001)
    y = np.clip(y, 0, h - 1.001)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    return (img[y0, x0] * (1 - fx) * (1 - fy) + img[y0, x0 + 1] * fx * (1 - fy)
            + img[y0 + 1, x0] * (1 - fx) * fy + img[y0 + 1, x0 + 1] * fx * fy)


def line_test(lab, soft, unit):
    """Each dividing-line pixel: its two pieces (the two most common in its 5x5), the normal (from the first's
    pixels there towards the second's), and the colour chi across it (step + thin line, 6 dof). Returns ys, xs, a, b, chi (a < b; a = -1
    where fewer than two pieces are near)."""
    h, w = lab.shape
    ys, xs = np.nonzero(lab == -1)
    n = len(ys)
    A, B, C = np.full(n, -1), np.full(n, -1), np.full(n, np.inf)
    nx, ny = np.zeros(n), np.zeros(n)
    ok = np.zeros(n, bool)
    if NB:
        import r8_nb
        A, B, nx, ny, ok = r8_nb.line_pairs(np.ascontiguousarray(lab, np.int64), ys.astype(np.int64), xs.astype(np.int64))
    for i, (y, x) in enumerate(zip(ys, xs) if not NB else ()):
        y0, y1, x0, x1 = max(y - 2, 0), min(y + 3, h), max(x - 2, 0), min(x + 3, w)
        win = lab[y0:y1, x0:x1]
        v, c = np.unique(win[win > 0], return_counts=True)
        if len(v) < 2:
            continue
        a, b = sorted(v[np.argsort(-c)[:2]].tolist())
        wy, wx = np.mgrid[y0:y1, x0:x1]
        d = np.array([wx[win == b].mean() - wx[win == a].mean(), wy[win == b].mean() - wy[win == a].mean()])
        L = np.linalg.norm(d)
        if L < 1e-6:
            continue
        A[i], B[i], nx[i], ny[i], ok[i] = a, b, d[0] / L, d[1] / L, True
    s = np.array(SIDE)
    pa = _bil(soft, (xs[:, None] - s[None] * nx[:, None]).ravel(), (ys[:, None] - s[None] * ny[:, None]).ravel())
    pb = _bil(soft, (xs[:, None] + s[None] * nx[:, None]).ravel(), (ys[:, None] + s[None] * ny[:, None]).ravel())
    ca = pa.reshape(n, len(s), -1).mean(1)
    cb = pb.reshape(n, len(s), -1).mean(1)
    c0 = soft[ys, xs].astype(np.float64)
    # a step: the two sides differ; variance unit per channel (unit: a blurred pixel's two-frame difference, i.e.
    # two independent pixels; each side's two samples, 1 px apart, share their noise). A thin line (user
    # 2026-11-13, figure f30: an arm's 1 px dark rim between an arm and a torso of nearly one colour; the blur
    # spreads it evenly to both sides, so the sides agree): the line's own colour against the sides' mean,
    # variance (unit / 2)(1 + 1/4 + 1/4). The two are uncorrelated (equal side variances): chi2(6) together.
    step = ((ca - cb) ** 2).sum(-1) / unit
    ridge = ((c0 - (ca + cb) / 2) ** 2).sum(-1) / (0.75 * unit)
    C = np.where(ok, step + ridge, np.inf)
    return ys, xs, A, B, C


def remove_flat_lines(lab, soft, unit):
    """lab with every run of MIN_RUN or more connected line pixels between the same two pieces and no colour
    change across them removed, and those two pieces joined (the smaller id kept). Returns lab, the runs."""
    ys, xs, A, B, C = line_test(lab, soft, unit)
    lim = _chi2(ME.ALPHA, 6)
    same = (A > 0) & (C <= lim)
    out = lab.copy()
    parent = {}

    def root(q):
        while parent.get(q, q) != q:
            q = parent[q]
        return q

    runs = []
    for a, b in set(zip(A[same].tolist(), B[same].tolist())):
        k = same & (A == a) & (B == b)
        m = np.zeros(lab.shape, np.uint8)
        m[ys[k], xs[k]] = 1
        cnt, cc = cv2.connectedComponents(m, connectivity=8)
        for j in range(1, cnt):
            yy, xx = np.nonzero(cc == j)
            if len(yy) < MIN_RUN:
                continue
            runs.append((a, b, list(zip(xx.tolist(), yy.tolist()))))
            ra, rb = root(a), root(b)
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)
    for q in np.unique(lab):
        if q > 0 and root(int(q)) != q:
            out[lab == q] = root(int(q))
    for a, b, px in runs:
        for x, y in px:
            out[y, x] = root(a)
    # a line pixel whose labelled neighbours are all one piece now: inside it (as merge_flat)
    if NB:
        import r8_nb
        return r8_nb.absorb_lines(np.ascontiguousarray(out, np.int64)).astype(out.dtype), runs
    pad = np.pad(out, 1, constant_values=-1)
    for y, x in zip(*np.nonzero(out == -1)):
        nb = pad[y:y + 3, x:x + 3]
        v = np.unique(nb[nb > 0])
        if len(v) == 1:
            out[y, x] = v[0]
    return out, runs


def pieces(noisy, soft, unit):
    """edge_regions' partition, the flat lines removed, then edge_regions' merge_flat as before."""
    lab = ER.partition(noisy, ER.noise_edges(soft), ER.MIN_TEST)
    lab, _ = remove_flat_lines(lab, soft, unit)
    return ER.merge_flat(lab, soft, unit)


# ---- occlusion order between neighbouring pieces (user, 2026-11-15): by whose outline is whole where they meet ----
# Where three regions meet (pieces A and B and a third C), the piece in front keeps its own outline: it runs on from
# the A|B stretch into the A|C stretch without a break (a T-junction's bar); the piece behind is cut by it: its
# outline turns there from B|A onto B|C (the T's stem). Each piece's outline is the pixel chain (no smoothing, so a
# turn is not spread); its direction over MIN_RUN points each side of the meeting point; the turn there less the
# turn the outline makes anyway nearby (its own bend, the mean of the turns one window before and after), against
# the same quantity at the outline's ordinary points (robust spread: the pixel chain's own noise and wiggle), two
# sided at ALPHA. Whole on one side and broken on the other: an order; anything else (both whole, both broken, a
# meeting point not found on both): unknown.
Z_ALPHA = float(ME.Z(ME.ALPHA))
def _quant_sd(W=MIN_RUN, n=400):
    """The turn residual's spread on digital straight lines (pixel chains of lines at many angles)."""
    rs = []
    for ang in np.linspace(0, np.pi / 2, 37)[1:-1]:
        img = np.zeros((n, n), np.uint8)
        c, sn_ = np.cos(ang), np.sin(ang)
        cv2.line(img, (int(n / 2 - 150 * c), int(n / 2 - 150 * sn_)), (int(n / 2 + 150 * c), int(n / 2 + 150 * sn_)), 1, 1)
        ys, xs = np.nonzero(img)
        o = np.argsort(xs * c + ys * sn_)
        p = np.stack([xs[o], ys[o]], 1).astype(float)[20:-20]
        a = p[W:-W] - p[:-2 * W]
        b = p[2 * W:] - p[W:-W]
        th = np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(1))
        rs.append(th[W:-W] - 0.5 * (th[:-2 * W] + th[2 * W:]))
    r = np.concatenate(rs)
    return float(np.sqrt(np.mean(r ** 2)))


QUANT_SD = _quant_sd()
NB_REACH = 4  # px outward along the normal to find the neighbouring piece past the dividing pixels (-1, 0)


def _chain(mask):
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return [c[:, 0, :].astype(float) for c in cs if len(c) >= 4 * MIN_RUN]


def _turns(p, W):
    """Signed turn at each point i: from the chord p[i-W] -> p[i] to the chord p[i] -> p[i+W] (rad)."""
    a = p - np.roll(p, W, 0)
    b = np.roll(p, -W, 0) - p
    return np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(1))


def _neighbours(lab, q, p):
    """The piece just outside each outline point of piece q: the first label > 0 other than q within NB_REACH px
    outward (the outward side found from the chain's turning direction); -1 none (dividing pixels only, or the
    frame's border)."""
    t = np.roll(p, -1, 0) - np.roll(p, 1, 0)
    n = np.stack([t[:, 1], -t[:, 0]], 1)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    h, w = lab.shape
    area2 = (p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]).sum()
    if area2 < 0:  # image coordinates (y down): make n point outward
        n = -n
    nb = np.full(len(p), -1)
    for d in np.arange(1.0, NB_REACH + 0.5, 1.0):
        x = np.round(p[:, 0] + d * n[:, 0]).astype(int)
        y = np.round(p[:, 1] + d * n[:, 1]).astype(int)
        ok = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        L = np.where(ok, lab[np.clip(y, 0, h - 1), np.clip(x, 0, w - 1)], -1)
        take = (nb < 0) & (L > 0) & (L != q)
        nb[take] = L[take]
    return nb


def _runs(nb):
    """Runs of one neighbour, at least MIN_RUN points; shorter runs (and -1) are no run. -> list (start, end, label)
    in chain order, end exclusive, indices mod len."""
    L = len(nb)
    if (nb == nb[0]).all():
        return [(0, L, int(nb[0]))]
    s0 = int(np.flatnonzero(nb != np.roll(nb, 1))[0])
    v = np.roll(nb, -s0)
    out, i = [], 0
    while i < L:
        j = i
        while j < L and v[j] == v[i]:
            j += 1
        if v[i] > 0 and j - i >= MIN_RUN:
            out.append(((i + s0) % L, (j + s0) % L, int(v[i])))
        i = j
    return out


def junctions(lab, min_area=30):
    """Every piece's meeting points: where its outline's neighbour changes from one piece to another (two runs in a
    row, nothing longer than MIN_RUN between). -> {piece: (chain, turn residual per point, robust sd, [(index, from,
    to)])}"""
    W = MIN_RUN
    res = {}
    for q in np.unique(lab):
        if q <= 0:
            continue
        m = lab == q
        if m.sum() < min_area:
            continue
        for p in _chain(m):
            th = _turns(p, W)
            r = th - 0.5 * (np.roll(th, W) + np.roll(th, -W))
            r = (r + np.pi) % (2 * np.pi) - np.pi
            nb = _neighbours(lab, q, p)
            runs = _runs(nb)
            J = []
            for k in range(len(runs)):
                a, b = runs[k], runs[(k + 1) % len(runs)]
                if len(runs) < 2 or a[2] == b[2]:
                    continue
                gap = (b[0] - a[1]) % len(p)
                if gap > MIN_RUN:
                    continue
                J.append(((a[1] + gap // 2) % len(p), a[2], b[2]))
            near = np.zeros(len(p), bool)
            for j, *_ in J:
                near[(j + np.arange(-2 * W, 2 * W + 1)) % len(p)] = True
            ordinary = r[~near] if (~near).sum() > 2 * W else r
            sd = 1.4826 * np.median(np.abs(ordinary - np.median(ordinary)))
            # floor: the pixel chain's own quantization (each point +-0.5 px, sd 1/sqrt(12)), its effect on this
            # residual measured on straight lines at every angle (a ruler drawn in pixels still wiggles)
            sd = max(sd, QUANT_SD)
            prev = res.get(q)
            if prev is None or len(p) > len(prev[0]):
                res[int(q)] = (p, r, max(sd, 1e-3), J)
    return res


def order(lab, min_area=30, ground=()):
    """Occlusion order of neighbouring pieces by their whole shared boundary (user, 2026-11-15: not one meeting point):
    the stretch A and B share ends at meeting points on each one's outline (its junctions with B as one of the two
    neighbours). A is in front of B when A's outline is whole at every such point of its own and B's is broken at
    one at least, and not the other way round; anything else unknown. A ground piece (ground: labels) is behind any
    other piece it meets, whatever the outlines say (the ground hides nothing standing on it).
    -> list of dicts: a, b, front (or None), why, za / zb (each one's z at its meeting points), points."""
    jx = junctions(lab, min_area)
    ends = {}
    for A, (pA, rA, sA, JA) in jx.items():
        for j, b1, b2 in JA:
            for B in (b1, b2):
                ends.setdefault((A, B), []).append((rA[j] / sA, pA[j]))
    ground = set(int(g) for g in ground)
    out = []
    for (A, B) in sorted(ends):
        if B < A and (B, A) in ends:
            continue
        ea, eb = ends.get((A, B), []), ends.get((B, A), [])
        za, zb = np.array([e[0] for e in ea]), np.array([e[0] for e in eb])
        pts = [e[1] for e in ea + eb]
        if (A in ground) != (B in ground):
            out.append(dict(a=A, b=B, front=B if A in ground else A, why="ground behind", za=za, zb=zb, points=pts))
            continue
        a_whole = len(za) > 0 and (np.abs(za) <= Z_ALPHA).all()
        b_whole = len(zb) > 0 and (np.abs(zb) <= Z_ALPHA).all()
        a_broken = (np.abs(za) > Z_ALPHA).any()
        b_broken = (np.abs(zb) > Z_ALPHA).any()
        if a_whole and b_broken and not (b_whole and a_broken):
            front, why = A, ""
        elif b_whole and a_broken and not (a_whole and b_broken):
            front, why = B, ""
        else:
            front = None
            why = ("both whole" if a_whole and b_whole else "both broken" if a_broken and b_broken
                   else "one side not seen" if not len(za) or not len(zb) else "mixed")
        out.append(dict(a=A, b=B, front=front, why=why, za=za, zb=zb, points=pts))
    return out


# ---- occlusion order from parts hidden or revealed between the two frames (user, 2026-11-15): a part of a piece seen
# in the frame before that is not there now, where another piece now is, was hidden by that piece (it is behind);
# a part now seen that the frame before showed covered by another piece was revealed (the other is in front).
# This is the first test; the ground rule second; the outline's turns (order above) only when both cannot tell. ----

def adjacent_pairs(lab, min_area=30, reach=NB_REACH):
    """Pairs of pieces (> 0, at least min_area px) that come within `reach` px of each other (past the dividing
    pixels)."""
    ids = [int(q) for q, n in zip(*np.unique(lab, return_counts=True)) if q > 0 and n >= min_area]
    ok = set(ids)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 1, 2 * reach + 1))
    pairs = set()
    for q in ids:
        d = cv2.dilate((lab == q).astype(np.uint8), k) > 0
        for r in np.unique(lab[d]):
            if r != q and int(r) in ok:
                pairs.add((min(q, int(r)), max(q, int(r))))
    return sorted(pairs)


def _binom_two_sided(k1, k2):
    """Chance of a split at least as uneven as k1 : k2 when each count is either side with one half (exact)."""
    import math
    n = k1 + k2
    if n == 0:
        return 1.0
    hi = max(k1, k2)
    tail = sum(math.exp(math.lgamma(n + 1) - math.lgamma(j + 1) - math.lgamma(n - j + 1) - n * math.log(2)) for j in range(hi, n + 1))
    return min(1.0, 2 * tail)


def _then_label(LT, Hinv, X):
    """The piece of the frame before at points X (n, 2) given in this frame's coordinates (camera removed): reached
    through Hinv into the frame before's own pixels; -1 outside it."""
    w = Hinv[2, 0] * X[:, 0] + Hinv[2, 1] * X[:, 1] + Hinv[2, 2]
    xr = (Hinv[0, 0] * X[:, 0] + Hinv[0, 1] * X[:, 1] + Hinv[0, 2]) / w
    yr = (Hinv[1, 0] * X[:, 0] + Hinv[1, 1] * X[:, 1] + Hinv[1, 2]) / w
    xi, yi = np.round(xr).astype(int), np.round(yr).astype(int)
    h, wd = LT.shape
    inside = (xi >= 0) & (xi < wd) & (yi >= 0) & (yi < h)
    return np.where(inside, LT[np.clip(yi, 0, h - 1), np.clip(xi, 0, wd - 1)], -1)


def hidden_revealed(lab, LT, Hinv, dfun, A, B, b_corr):
    """Parts of A and B near where they meet, hidden or revealed between the frames. dfun(q, pts) -> the piece q's
    own displacement now - then at pts (its whole-outline motion, camera removed).
    For a pixel p of A now (within R px of B, R = the largest relative displacement there + 2):
      B's part there was hidden by A  (A in front): under B's motion p comes from a place the frame before showed
        as B (the piece of the frame before that B's nearest pixel comes from), and under A's own motion it does not;
      A's part there was revealed from under B (B in front): under A's own motion p comes from a place the frame
        before showed as B, and under B's motion it does not.
    The same for B's pixels with A and B swapped. Only where the two were different pieces the frame before (A's
    own sources mostly another piece than B's). Counts in independent samples (pixels / b_corr^2).
    -> (n for A in front, n for B in front, detail)"""
    mA, mB = lab == A, lab == B
    votes = {A: 0.0, B: 0.0}
    det = {}
    for X, Y, mX, mY in ((A, B, mA, mB), (B, A, mB, mA)):
        # each pixel's nearest pixel of Y
        dist, idx = cv2.distanceTransformWithLabels((~mY).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        yy, xx = np.nonzero(mY)
        lut = np.zeros((idx.max() + 1, 2))
        zl = idx[yy, xx]
        lut[zl] = np.stack([xx, yy], 1)
        ys, xs = np.nonzero(mX & (dist <= 4))
        if len(ys) == 0:
            continue
        P0 = np.stack([xs, ys], 1).astype(float)
        rel = np.abs(dfun(X, P0) - dfun(Y, P0)).max()
        R = min(np.ceil(rel) + 2, 40)
        ys, xs = np.nonzero(mX & (dist <= R))
        P = np.stack([xs, ys], 1).astype(float)
        Q = lut[idx[ys, xs]]
        lY = _then_label(LT, Hinv, Q - dfun(Y, Q))  # Y's piece then, near here
        own = _then_label(LT, Hinv, P - dfun(X, P))  # where p comes from under its own motion
        oth = _then_label(LT, Hinv, P - dfun(Y, P))  # where p comes from under Y's motion
        pos = own[own > 0]
        modeX = np.bincount(pos).argmax() if len(pos) else -1
        sep = (lY > 0) & (lY != modeX)
        hid = sep & (oth == lY) & (own != lY) & (own > 0)  # Y's part hidden by X: X in front
        rev = sep & (own == lY) & (oth != lY) & (oth > 0)  # X's part revealed from under Y: Y in front
        votes[X] += hid.sum() / b_corr ** 2
        votes[Y] += rev.sum() / b_corr ** 2
        det[X] = dict(R=float(R), n=int(len(P)), hidden_other=int(hid.sum()), revealed_self=int(rev.sum()),
                      hid_pts=P[hid], rev_pts=P[rev])
    return votes[A], votes[B], det


def order_all(lab, LT, Hinv, dfun, has_motion, ground, b_corr, alpha, min_area=30):
    """(user, 2026-11-15) occlusion order of neighbouring pieces, three tests by priority:
    1. parts hidden or revealed (hidden_revealed), both pieces' motions known: A in front when its count beats
       B's beyond chance (two-sided sign test, each count either side with one half under no order, at alpha);
    2. the ground rule (a ground piece is behind any non-ground piece) when 1 cannot tell; when 1 tells the
       opposite of 2: a conflict, left unknown and reported;
    3. the outline's turns (order) when 1 and 2 cannot tell.
    -> list of dicts: a, b, front, by ('hidden' / 'ground' / 'outline' / None), why, nA, nB, chance, det"""
    ground = set(int(g) for g in ground)
    turn = {(o["a"], o["b"]): o for o in order(lab, min_area)}
    out = []
    for A, B in adjacent_pairs(lab, min_area):
        e = dict(a=A, b=B, front=None, by=None, why="", nA=0.0, nB=0.0, chance=1.0, det={}, points=[])
        if has_motion(A) and has_motion(B):
            nA, nB, det = hidden_revealed(lab, LT, Hinv, dfun, A, B, b_corr)
            k1, k2 = int(round(nA)), int(round(nB))
            ch = _binom_two_sided(k1, k2)
            e.update(nA=nA, nB=nB, chance=ch, det=det)
            if ch <= alpha:
                e.update(front=A if k1 > k2 else B, by="hidden")
            else:
                e["why"] = "hidden: " + ("nothing hidden or revealed" if k1 + k2 == 0 else "within chance")
        else:
            e["why"] = "hidden: a motion unknown"
        g = None
        if (A in ground) != (B in ground):
            g = B if A in ground else A
        if e["by"] == "hidden" and g is not None and g != e["front"]:
            e.update(front=None, by=None, why=f"conflict: hidden says {e['front']} in front, ground says {g}")
        elif e["by"] is None and not e["why"].startswith("conflict") and g is not None:
            e.update(front=g, by="ground")
        if e["by"] is None and not e["why"].startswith("conflict"):
            t = turn.get((A, B))
            if t is not None:
                e["points"] = t["points"]
                if t["front"] is not None:
                    e.update(front=t["front"], by="outline")
                else:
                    e["why"] += "; outline: " + t["why"]
            else:
                e["why"] += "; outline: no meeting point"
        out.append(e)
    return out


# ---- occlusion order from edge matches, no motion fit (user, 2026-11-15). A boundary two pieces share moves with
# the one in front. Each outline point's edge is matched to the frame before (camera removed by H, so the frame
# before is st in this frame's coordinates) along its normal only: the shift u (now - then, outward) where the
# colour profile across it now matches then. A piece's own motion near the meeting place is read from its other
# edges there (their shifts, each one number along its normal: a 2-number translation fitted, with its
# uncertainty); the shared boundary's shifts are then tested against each side's: consistent with A's and not
# with B's -> A in front. A piece that does not move gives shifts 0 and needs no separate test (the ground, a
# wall). ----
PROF = np.arange(-4.0, 4.01, 1.0)  # px across the edge: the 5x5 blur's reach (2 px) each side and as much again
USTEP = 0.5
ESEP = 2.0  # px: two minima this far apart are two different matches


def _normals(p, W=MIN_RUN):
    t = np.roll(p, -W, 0) - np.roll(p, W, 0)
    n = np.stack([t[:, 1], -t[:, 0]], 1)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    area2 = (p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]).sum()
    return -n if area2 < 0 else n


def edge_shifts(lab, sn, st, valid, unit, umax, b_corr, alpha, min_area=30):
    """Every piece's outline points (every round(b_corr)-th: about independent), each one's neighbour, outward
    normal and edge shift. The cost of shift u: sum over the profile PROF and the 3 colours of (now(s) - then(s -
    u))^2 / (2 unit), divided by b_corr (samples within it are one); matched when its least cost is within chance,
    chi2(alpha, 3 len(PROF) / b_corr); ambiguous when another least cost ESEP px or more away is within chance
    too; its variance from the cost's curvature there. -> {q: dict(p, n, nb, u, var, ok)}"""
    us = np.arange(-umax, umax + 1e-6, USTEP)
    lim = _chi2(alpha, max(int(round(3 * len(PROF) / b_corr)), 1))
    stride = max(int(round(b_corr)), 1)
    vf = (valid > 0).astype(np.float32)
    snf, stf = sn.astype(np.float32), st.astype(np.float32)
    res = {}
    for q in np.unique(lab):
        if q <= 0 or (lab == q).sum() < min_area:
            continue
        chains = _chain(lab == q)
        if not chains:
            continue
        p = max(chains, key=len)
        n = _normals(p)
        nb = _neighbours(lab, int(q), p)
        p, n, nb = p[::stride], n[::stride], nb[::stride]
        X = p[:, None, :] + PROF[None, :, None] * n[:, None, :]
        now = _bil(snf, X[..., 0].ravel(), X[..., 1].ravel()).reshape(X.shape[:2] + (3,))  # (k, s, 3)
        Xt = p[:, None, None, :] + (PROF[None, None, :] - us[None, :, None])[..., None] * n[:, None, None, :]
        then = _bil(stf, Xt[..., 0].ravel(), Xt[..., 1].ravel()).reshape(Xt.shape[:3] + (3,))  # (k, u, s, 3)
        seen = _bil(vf[..., None], Xt[..., 0].ravel(), Xt[..., 1].ravel()).reshape(Xt.shape[:3]) > 0.999
        c = ((now[:, None] - then) ** 2).sum(-1) / (2 * max(unit, 1e-6))
        c = np.where(seen.all(-1), c.sum(-1) / b_corr, np.inf)  # (k, u)
        j = np.argmin(c, 1)
        cb = c[np.arange(len(p)), j]
        far = np.abs(us[None, :] - us[j][:, None]) >= ESEP
        second = np.where(far, c, np.inf).min(1)
        # curvature: parabola through the least cost and its two neighbours
        jl, jr = np.clip(j - 1, 0, len(us) - 1), np.clip(j + 1, 0, len(us) - 1)
        cl, cr = c[np.arange(len(p)), jl], c[np.arange(len(p)), jr]
        curv = (cl + cr - 2 * cb) / USTEP ** 2
        den = np.where(curv > 0, curv, np.nan)
        u = us[j] + 0.5 * USTEP * (cl - cr) / np.where(np.isfinite(den), den * USTEP, np.inf)
        var = 2.0 / den  # cost is chi2/2-like in u: half the second derivative is 1/var
        ok = np.isfinite(cb) & (cb <= lim) & (second > lim) & np.isfinite(var) & (j > 0) & (j < len(us) - 1)
        res[int(q)] = dict(p=p, n=n, nb=nb, u=u, var=var, ok=ok, cost=cb)
    return res


def _fit_v(n, u, var):
    """Weighted least squares translation v from shifts u_i = n_i . v (variance var_i) -> v, its covariance, chi2,
    dof; None when fewer than 3 points."""
    if len(u) < 3:
        return None
    W = 1.0 / var
    A = (n.T * W) @ n
    try:
        C = np.linalg.inv(A)
    except np.linalg.LinAlgError:
        C = np.linalg.pinv(A)
    v = C @ ((n.T * W) @ u)
    r = u - n @ v
    return v, C, float((r ** 2 * W).sum()), len(u) - 2


def _consistent(n, u, var, v, C):
    """chi2 of the shifts u against the translation v (covariance C): residual covariance diag(var) + n C n^T."""
    r = u - n @ v
    S = np.diag(var) + n @ C @ n.T
    try:
        return float(r @ np.linalg.solve(S, r))
    except np.linalg.LinAlgError:
        return np.inf


def edge_order(lab, E, alpha, near=None):
    """(user, 2026-11-15) per neighbouring pair A, B (both with a shared stretch in E): the shared boundary's shifts
    (A's points facing B, and B's points facing A, each along its own outward normal) against the motion of A's
    other matched edges within `near` px of the stretch (default: as far as the stretch is long) and the same for
    B. A in front when the stretch is consistent with A's motion (chi2 within chance at alpha) and not with B's;
    unknown when both or neither, or a side's motion cannot be read (fewer than 3 edges, or its edges disagree
    beyond chance among themselves).
    -> {(A, B): dict(front, why, chiA, chiB, k, lim, vA, vB, pts)}"""
    out = {}
    for A, B in adjacent_pairs(lab):
        if A not in E or B not in E:
            continue
        sa, sb = E[A], E[B]
        mA = (sa["nb"] == B) & sa["ok"]
        mB = (sb["nb"] == A) & sb["ok"]
        sh_n = np.concatenate([sa["n"][mA], sb["n"][mB]])
        sh_u = np.concatenate([sa["u"][mA], sb["u"][mB]])
        sh_v = np.concatenate([sa["var"][mA], sb["var"][mB]])
        sh_p = np.concatenate([sa["p"][mA], sb["p"][mB]])
        e = dict(front=None, why="", chiA=np.nan, chiB=np.nan, k=len(sh_u), lim=np.nan, vA=None, vB=None, pts=sh_p)
        out[(A, B)] = e
        if len(sh_u) < 2:
            e["why"] = "shared edge not matched"
            continue
        ext = float(np.linalg.norm(sh_p.max(0) - sh_p.min(0))) if near is None else near
        fits = {}
        for X, Y, s in ((A, B, sa), (B, A, sb)):
            d = np.min(np.linalg.norm(s["p"][:, None] - sh_p[None], axis=-1), 1)
            own = s["ok"] & (s["nb"] != Y) & (d <= max(ext, 1.0))
            f = _fit_v(s["n"][own], s["u"][own], s["var"][own])
            if f is None:
                fits[X] = (None, f"{X}: under 3 other edges matched near")
            elif f[2] > _chi2(alpha, max(f[3], 1)):
                fits[X] = (None, f"{X}: its edges near disagree (chi {f[2]:.0f} vs {_chi2(alpha, max(f[3], 1)):.0f})")
            else:
                fits[X] = (f, "")
        e["vA"] = None if fits[A][0] is None else fits[A][0][0]
        e["vB"] = None if fits[B][0] is None else fits[B][0][0]
        if fits[A][0] is None or fits[B][0] is None:
            e["why"] = "; ".join(w for _, w in fits.values() if w)
            continue
        lim = _chi2(alpha, len(sh_u))
        cA = _consistent(sh_n, sh_u, sh_v, fits[A][0][0], fits[A][0][1])
        cB = _consistent(sh_n, sh_u, sh_v, fits[B][0][0], fits[B][0][1])
        e.update(chiA=cA, chiB=cB, lim=lim)
        if cA <= lim < cB:
            e["front"] = A
        elif cB <= lim < cA:
            e["front"] = B
        else:
            e["why"] = "moves with both" if cA <= lim and cB <= lim else "moves with neither"
    return out


def still_pieces(E, alpha):
    """Pieces whose matched edges are all consistent with no motion of their own (camera only): chi2 of the shifts
    against 0 within chance. -> {q: (chi, lim, k)}"""
    res = {}
    for q, s in E.items():
        k = int(s["ok"].sum())
        if k < 3:
            continue
        c = float((s["u"][s["ok"]] ** 2 / s["var"][s["ok"]]).sum())
        res[q] = (c, _chi2(alpha, k), k)
    return res


def order_edges_all(lab, E, ground, alpha, min_area=30):
    """Priority (user, 2026-11-15): 1 edge_order; 2 the ground rule when 1 cannot tell (conflict with 1: unknown,
    reported); 3 the outline's turns when 1 and 2 cannot tell. -> list of dicts a, b, front, by, why, d (edge_order's)"""
    ground = set(int(g) for g in ground)
    eo = edge_order(lab, E, alpha)
    turn = {(o["a"], o["b"]): o for o in order(lab, min_area)}
    out = []
    for (A, B) in adjacent_pairs(lab, min_area):
        d = eo.get((A, B), dict(front=None, why="no outline", pts=np.zeros((0, 2))))
        e = dict(a=A, b=B, front=d["front"], by="edges" if d["front"] is not None else None, why="edges: " + d["why"] if d["front"] is None else "", d=d)
        g = (B if A in ground else A) if (A in ground) != (B in ground) else None
        if e["by"] == "edges" and g is not None and g != e["front"]:
            e.update(front=None, by=None, why=f"conflict: edges say {e['front']} in front, ground says {g}")
        elif e["by"] is None and g is not None:
            e.update(front=g, by="ground")
        if e["by"] is None and not e["why"].startswith("conflict"):
            t = turn.get((A, B))
            if t is not None and t["front"] is not None:
                e.update(front=t["front"], by="outline")
            else:
                e["why"] += "; outline: " + (t["why"] if t is not None else "no meeting point")
        out.append(e)
    return out


# ---- (user, 2026-11-15) each piece's motion from most of its edges; its other edges re-matched under it, with
# local deformation (a linear deformation besides the translation, kept only when it explains beyond chance); an
# edge still unexplained is hidden there if it moves with the neighbour there. Order: pieces with no unexplained
# edge (beyond chance) first; their shared edges are theirs and leave the neighbour's own set. ----
QVAR = 1.0 / 12.0  # px^2: an outline point's position is a pixel's centre, +-0.5 px (uniform)
KMAX = 6


def edge_candidates(lab, sn, st, valid, unit, umax, b_corr, alpha, min_area=30, gain_fn=None):
    """As edge_shifts, but every match within chance kept (local least costs at least ESEP apart, each with its
    variance): cu, cv (k, KMAX; nan where none). gain_fn(mask) -> per-colour brightness gain now / then round the
    piece (user, 2026-11-15: a reflective floor seen from a turning camera brightens as a whole; contour8 scales
    the frame before by it the same way); then is scaled by it. -> {q: dict(p, n, nb, cu, cv, gain)}"""
    us = np.arange(-umax, umax + 1e-6, USTEP)
    lim = _chi2(alpha, max(int(round(3 * len(PROF) / b_corr)), 1))
    stride = max(int(round(b_corr)), 1)
    vf = (valid > 0).astype(np.float32)
    snf, stf = sn.astype(np.float32), st.astype(np.float32)
    res = {}
    for q in np.unique(lab):
        if q <= 0 or (lab == q).sum() < min_area:
            continue
        chains = _chain(lab == q)
        if not chains:
            continue
        p = max(chains, key=len)
        n = _normals(p)
        nb = _neighbours(lab, int(q), p)
        p, n, nb = p[::stride], n[::stride], nb[::stride]
        X = p[:, None, :] + PROF[None, :, None] * n[:, None, :]
        now = _bil(snf, X[..., 0].ravel(), X[..., 1].ravel()).reshape(X.shape[:2] + (3,))
        Xt = p[:, None, None, :] + (PROF[None, None, :] - us[None, :, None])[..., None] * n[:, None, None, :]
        then = _bil(stf, Xt[..., 0].ravel(), Xt[..., 1].ravel()).reshape(Xt.shape[:3] + (3,))
        gq = np.ones(3) if gain_fn is None else np.asarray(gain_fn(lab == q), float)
        then = then * gq.astype(np.float32)
        seen = _bil(vf[..., None], Xt[..., 0].ravel(), Xt[..., 1].ravel()).reshape(Xt.shape[:3]) > 0.999
        c = ((now[:, None] - then) ** 2).sum(-1) / (2 * max(unit, 1e-6))
        c = np.where(seen.all(-1), c.sum(-1) / b_corr, np.inf)
        cl = np.concatenate([np.full((len(p), 1), np.inf), c[:, :-1]], 1)
        cr = np.concatenate([c[:, 1:], np.full((len(p), 1), np.inf)], 1)
        mins = (c <= cl) & (c <= cr) & (c <= lim) & np.isfinite(cl) & np.isfinite(cr)
        cu = np.full((len(p), KMAX), np.nan)
        cv = np.full((len(p), KMAX), np.nan)
        for i in np.flatnonzero(mins.any(1)):
            js = np.flatnonzero(mins[i])
            js = js[np.argsort(c[i, js])]
            kept = []
            for j in js:
                if all(abs(us[j] - us[k]) >= ESEP for k in kept):
                    kept.append(j)
            for m_, j in enumerate(kept[:KMAX]):
                curv = (c[i, j - 1] + c[i, j + 1] - 2 * c[i, j]) / USTEP ** 2
                if curv <= 0:
                    continue
                cu[i, m_] = us[j] + 0.5 * USTEP * (c[i, j - 1] - c[i, j + 1]) / (curv * USTEP)
                cv[i, m_] = 2.0 / curv + QVAR
        res[int(q)] = dict(p=p, n=n, nb=nb, cu=cu, cv=cv, gain=gq)
    return res


def _rows(p, n, c0, affine):
    if not affine:
        return n
    r = p - c0
    return np.stack([n[:, 0], n[:, 1], n[:, 0] * r[:, 0], n[:, 0] * r[:, 1], n[:, 1] * r[:, 0], n[:, 1] * r[:, 1]], 1)


def _explain(A, cu, cv, th, lim1):
    """Each point's candidate nearest the prediction A th; explained when its chi is within lim1. -> pick u, var,
    chi, explained"""
    pred = A @ th
    chi = (cu - pred[:, None]) ** 2 / cv
    chi = np.where(np.isfinite(chi), chi, np.inf)
    k = np.argmin(chi, 1)
    i = np.arange(len(pred))
    return cu[i, k], cv[i, k], chi[i, k], chi[i, k] <= lim1


def group_motion(s, use, alpha):
    """The motion most of the piece's edges (points `use`, those with a candidate) share. Hypotheses: a translation
    from each pair of points (their first candidates) and from each point alone (along its normal); each one's
    explained points counted; the best few refined (each point's nearest candidate, weighted least squares,
    repeated). The linear deformation is added when it lowers the explained points' chi beyond chi2(alpha, 4).
    -> dict(th, affine, c0, explained (bool over all points), testable (has a candidate), n_in) or None"""
    lim1 = _chi2(alpha, 1)
    idx = np.flatnonzero(use & np.isfinite(s["cu"][:, 0]))
    if len(idx) < 3:
        return None
    p, n, cu, cv = s["p"][idx], s["n"][idx], s["cu"][idx], s["cv"][idx]
    c0 = p.mean(0)
    sub = idx if len(idx) <= 80 else idx[np.linspace(0, len(idx) - 1, 80).astype(int)]
    loc = np.searchsorted(idx, sub)
    Hs = [cu[i, 0] * n[i] for i in loc]
    for a in range(len(loc)):
        for b in range(a + 1, len(loc)):
            M = np.stack([n[loc[a]], n[loc[b]]])
            if abs(np.linalg.det(M)) > 1e-6:
                Hs.append(np.linalg.solve(M, [cu[loc[a], 0], cu[loc[b], 0]]))
    Hs = np.array(Hs)
    pred = Hs @ n.T  # (h, k)
    chi = (cu[None] - pred[..., None]) ** 2 / cv[None]
    cnt = (np.nan_to_num(chi, nan=np.inf).min(-1) <= lim1).sum(1)
    best = None
    for h in np.argsort(-cnt)[:5]:
        for affine in (False, True):
            A = _rows(p, n, c0, affine)
            th = np.r_[Hs[h], np.zeros(4)] if affine else Hs[h].copy()
            for _ in range(10):
                u, v, ch, ex = _explain(A, cu, cv, th, lim1)
                if ex.sum() < A.shape[1] + 1:
                    break
                W = 1.0 / v[ex]
                th_new = np.linalg.lstsq(A[ex] * np.sqrt(W)[:, None], u[ex] * np.sqrt(W), rcond=None)[0]
                if np.allclose(th_new, th, atol=1e-4):
                    th = th_new
                    break
                th = th_new
            u, v, ch, ex = _explain(A, cu, cv, th, lim1)
            cand = dict(th=th, affine=affine, c0=c0, n_in=int(ex.sum()), chi=float(ch[ex].sum()), ex=ex)
            if not affine:
                tr = cand
            else:
                # the deformation only when it explains beyond chance: more points, or the same points better
                if not (cand["n_in"] > tr["n_in"] or (cand["n_in"] == tr["n_in"] and tr["chi"] - cand["chi"] > _chi2(alpha, 4))):
                    cand = tr
                if best is None or cand["n_in"] > best["n_in"] or (cand["n_in"] == best["n_in"] and cand["chi"] < best["chi"]):
                    best = cand
    full = np.zeros(len(s["p"]), bool)
    full[idx] = best["ex"]
    testable = np.zeros(len(s["p"]), bool)
    testable[idx] = True
    return dict(th=best["th"], affine=best["affine"], c0=best["c0"], explained=full, testable=testable, n_in=best["n_in"])


def explains(g, p, n, cu, cv, alpha):
    """Do the motion g's predicted shifts at points p (normals n) match a candidate within chance? -> bool"""
    A = _rows(p, n, g["c0"], g["affine"])
    return _explain(A, cu, cv, g["th"], _chi2(alpha, 1))[3]


def _binom_tail(k, n, a):
    """P(X >= k) for X ~ binomial(n, a)."""
    import math
    if k <= 0:
        return 1.0
    if a <= 0:
        return 0.0
    if a >= 1 or k > n:
        return 1.0 if a >= 1 and k <= n else 0.0
    return float(sum(math.exp(math.lgamma(n + 1) - math.lgamma(j + 1) - math.lgamma(n - j + 1) + j * math.log(a) + (n - j) * math.log1p(-a)) for j in range(k, n + 1)))


def group_order(lab, E, alpha, min_area=30):
    """(user, 2026-11-15) the occlusion order from each piece's group motion.
    Rounds: every piece not yet fixed gets its group motion from its own points (those not claimed by a fixed
    piece). Unexplained points: testable (a candidate) but none consistent; each is unexplained by chance with
    alpha (the chi2(alpha, 1) cut), so 'none hidden' when P(binomial(testable, alpha) >= unexplained) > alpha.
    Fixed this round: the pieces with none hidden; when there is none, the piece with the most explained points
    (its motion is still the one most of its edges share). A fixed piece X claims, for each neighbour Y, Y's points
    facing X that X's motion explains and Y's does not (they are X's edge: X in front there).
    Pair verdict (A, B), on the shared stretch (A's points facing B and B's facing A, testable): A in front when A's
    motion explains it (unexplained within chance as above) and B's does not (beyond chance); unknown otherwise.
    -> (motions {q: group_motion dict + fixed round, hidden test}, list of pair dicts)"""
    G, claimed, fixed = {}, {q: np.zeros(len(s["p"]), bool) for q, s in E.items()}, {}
    rnd = 0
    while True:
        todo = [q for q in E if q not in fixed]
        if not todo:
            break
        cur = {}
        for q in todo:
            g = group_motion(E[q], ~claimed[q], alpha)
            if g is not None:
                k_un = int((g["testable"] & ~g["explained"]).sum())
                n_t = int(g["testable"].sum())
                g["unexplained"], g["n_test"] = k_un, n_t
                g["hidden_chance"] = _binom_tail(k_un, n_t, alpha)
                cur[q] = g
        if not cur:
            break
        clean = [q for q, g in cur.items() if g["hidden_chance"] > alpha]
        pick = clean if clean else [max(cur, key=lambda q: cur[q]["n_in"])]
        for q in pick:
            g = cur[q]
            g["round"] = rnd
            G[q] = g
            fixed[q] = True
            for Y, sY in E.items():
                if Y in fixed:
                    continue
                face = sY["nb"] == q
                if not face.any():
                    continue
                ex_q = explains(g, sY["p"][face], sY["n"][face], sY["cu"][face], sY["cv"][face], alpha)
                gY = cur.get(Y)
                ex_y = gY["explained"][face] if gY is not None else np.zeros(face.sum(), bool)
                w = np.flatnonzero(face)
                claimed[Y][w[ex_q & ~ex_y]] = True
        for q in todo:
            if q not in cur:
                fixed[q] = True  # no motion can be read: left out
        rnd += 1
    pairs = []
    for A, B in adjacent_pairs(lab, min_area):
        e = dict(a=A, b=B, front=None, why="", kA=0, kB=0, n=0, pts=np.zeros((0, 2)))
        pairs.append(e)
        if A not in E or B not in E:
            e["why"] = "no outline"
            continue
        sa, sb = E[A], E[B]
        fa = (sa["nb"] == B) & np.isfinite(sa["cu"][:, 0])
        fb = (sb["nb"] == A) & np.isfinite(sb["cu"][:, 0])
        P = np.concatenate([sa["p"][fa], sb["p"][fb]])
        N = np.concatenate([sa["n"][fa], sb["n"][fb]])
        CU = np.concatenate([sa["cu"][fa], sb["cu"][fb]])
        CV = np.concatenate([sa["cv"][fa], sb["cv"][fb]])
        e["pts"], e["n"] = P, len(P)
        if len(P) < 2:
            e["why"] = "shared edge not matched"
            continue
        if A not in G or B not in G:
            e["why"] = "a motion unknown"
            continue
        uA = int((~explains(G[A], P, N, CU, CV, alpha)).sum())
        uB = int((~explains(G[B], P, N, CU, CV, alpha)).sum())
        e["kA"], e["kB"] = uA, uB
        okA = _binom_tail(uA, len(P), alpha) > alpha
        okB = _binom_tail(uB, len(P), alpha) > alpha
        if okA and not okB:
            e["front"] = A
        elif okB and not okA:
            e["front"] = B
        else:
            e["why"] = "moves with both" if okA and okB else "moves with neither"
    return G, pairs


# ---- (user, 2026-11-15) one-sided edge matching: only the piece's own side is compared, never the colour beyond
# its edge (when the piece moves, what lies beyond is another place); the edge is where the colour leaves the
# piece's own colour, and the colour beyond it must still differ from the piece's (an edge in both frames). ----
TSTEP = 0.25
IN_D = (2.0, 4.0)   # px inside the edge: the piece's own colour (past the 5x5 blur's 2 px reach)
OUT_D = (2.0, 4.0)  # px beyond the edge: must differ from the piece's colour


def _side_mean(img, P, N, t0, d0, d1, sign):
    """Mean colour over the ray at t0 + sign*[d0, d1] (1 px steps) for each point: (k, ..., 3)."""
    ds = np.arange(d0, d1 + 1e-6, 1.0)
    acc = 0
    for d in ds:
        tt = t0 + sign * d
        X = P[..., 0] + tt * N[..., 0]
        Y = P[..., 1] + tt * N[..., 1]
        acc = acc + _bil(img, X.ravel(), Y.ravel()).reshape(X.shape + (3,))
    return acc / len(ds)


def edge_candidates1(lab, sn, st, valid, unit, umax, b_corr, alpha, min_area=30, gain_fn=None):
    """Per outline point (every round(b_corr)-th): the piece's own colour a = now's mean IN_D px inside. The edge now
    s0: the first place outward from IN_D[0] inside where the colour leaves a beyond chance (|c - a|^2 / unit >
    chi2(alpha, 3)), sub-pixel; it counts only if the colour OUT_D beyond it differs from a beyond chance (the
    difference of two means of 3 px: variance 2 unit / 3 per colour... taken as unit, conservative).
    Then (gain-scaled, camera removed): every such place t along the same line within umax where the colour
    before it (IN_D inside) matches a within chance, and beyond it (OUT_D) differs from a beyond chance. Each is a
    candidate shift u = s0 - t. Its variance: each crossing's position noise (unit over the colour's slope there,
    squared, along the step's direction), now and then, plus QVAR.
    -> {q: dict(p, n, nb, cu, cv, gain)} as edge_candidates"""
    lev = _chi2(alpha, 3)
    ts = np.arange(-umax - IN_D[1], umax + OUT_D[1] + 1e-6, TSTEP)
    stride = max(int(round(b_corr)), 1)
    vf = (valid > 0).astype(np.float32)[..., None]
    snf, stf = sn.astype(np.float32), st.astype(np.float32)
    res = {}
    for q in np.unique(lab):
        if q <= 0 or (lab == q).sum() < min_area:
            continue
        chains = _chain(lab == q)
        if not chains:
            continue
        p = max(chains, key=len)
        n = _normals(p)
        nb = _neighbours(lab, int(q), p)
        p, n, nb = p[::stride], n[::stride], nb[::stride]
        k = len(p)
        gq = np.ones(3) if gain_fn is None else np.asarray(gain_fn(lab == q), float)
        a = _side_mean(snf, p, n, np.zeros(k), *IN_D, -1)  # (k, 3) own colour now
        cu = np.full((k, KMAX), np.nan)
        cv = np.full((k, KMAX), np.nan)

        def crossings(img, tgrid):
            X = p[:, None, 0] + tgrid[None] * n[:, None, 0]
            Y = p[:, None, 1] + tgrid[None] * n[:, None, 1]
            c = _bil(img, X.ravel(), Y.ravel()).reshape(X.shape + (3,))
            D = ((c - a[:, None]) ** 2).sum(-1) / max(unit, 1e-6)
            up = (D[:, :-1] <= lev) & (D[:, 1:] > lev)
            return c, D, up

        # now: the edge within +-IN_D[1] of the outline point
        tn = np.arange(-IN_D[0], IN_D[0] + 2.0 + 1e-6, TSTEP)
        cN, DN, upN = crossings(snf, tn)
        cT, DT, upT = crossings(stf * gq.astype(np.float32), ts)
        seenT = (_bil(vf, (p[:, None, 0] + ts[None] * n[:, None, 0]).ravel(), (p[:, None, 1] + ts[None] * n[:, None, 1]).ravel()).reshape(k, len(ts)) > 0.999)
        for i in range(k):
            j = np.flatnonzero(upN[i])
            if not len(j):
                continue
            j = j[0]
            f_ = (lev - DN[i, j]) / max(DN[i, j + 1] - DN[i, j], 1e-9)
            s0 = tn[j] + f_ * TSTEP
            e = cN[i, j + 1] - cN[i, j]
            stepdir = _side_mean(snf, p[i:i + 1], n[i:i + 1], np.array([s0]), *OUT_D, +1)[0] - a[i]
            if (stepdir ** 2).sum() / unit <= lev:
                continue  # no edge now: the colour beyond is the piece's own
            ed = stepdir / np.linalg.norm(stepdir)
            slopeN = abs(e @ ed) / TSTEP
            var0 = unit / max(slopeN, 1e-6) ** 2
            cands = []
            for jj in np.flatnonzero(upT[i]):
                if not (seenT[i, jj] and seenT[i, jj + 1]):
                    continue
                g = (lev - DT[i, jj]) / max(DT[i, jj + 1] - DT[i, jj], 1e-9)
                t = ts[jj] + g * TSTEP
                inside = _side_mean(stf * gq.astype(np.float32), p[i:i + 1], n[i:i + 1], np.array([t]), *IN_D, -1)[0]
                beyond = _side_mean(stf * gq.astype(np.float32), p[i:i + 1], n[i:i + 1], np.array([t]), *OUT_D, +1)[0]
                ci = ((inside - a[i]) ** 2).sum() / unit
                if ci > lev or ((beyond - a[i]) ** 2).sum() / unit <= lev:
                    continue
                slopeT = abs((cT[i, jj + 1] - cT[i, jj]) @ ed) / TSTEP
                cands.append((ci, s0 - t, var0 + unit / max(slopeT, 1e-6) ** 2 + QVAR))
            cands.sort()
            kept = []
            for ci, u, v in cands:
                if all(abs(u - u2) >= ESEP for _, u2, _ in kept):
                    kept.append((ci, u, v))
            for m_, (ci, u, v) in enumerate(kept[:KMAX]):
                cu[i, m_], cv[i, m_] = u, v
        res[int(q)] = dict(p=p, n=n, nb=nb, cu=cu, cv=cv, gain=gq)
    return res


# ---- (user, 2026-11-15) edge by edge: the outline cut into edges (a run of one neighbour with no corner, at
# least MIN_RUN px); each edge matched as a whole: its shift at its middle along its normal (a) and its turn (b,
# the shift changing along it), from its points' one-sided crossings voting; an edge's match counts only beyond
# chance. A piece's motion from most of its edges, and that beyond chance too. Vectorized for speed. ----
W_TURN = 0.5  # rad: the turn searched per edge, as contour8's W_MAX (the fastest limb turn seen 0.39)


def point_crossings(lab, sn, st, valid, unit, umax, alpha, gain_fn=None, min_area=30, stride=2):
    """All pieces at once. Outline points (every `stride` px) with normal, neighbour, piece; the edge now s0 and every
    then crossing (one-sided, as edge_candidates1, vectorized: inside/beyond means at whole grid steps).
    -> dict(P, N, NB, Q, s0ok, idx (point of each candidate), u, var), chains {q: (start, end)} into P"""
    lev = _chi2(alpha, 3)
    Ps, Ns, NBs, Qs, G, Gq, MU, CI = [], [], [], [], [], [], [], []
    chains = {}
    off = 0
    for q in np.unique(lab):
        if q <= 0 or (lab == q).sum() < min_area:
            continue
        ch = _chain(lab == q)
        if not ch:
            continue
        p = max(ch, key=len)
        n = _normals(p)
        nb = _neighbours(lab, int(q), p)
        p, n, nb = p[::stride], n[::stride], nb[::stride]
        Ps.append(p); Ns.append(n); NBs.append(nb); Qs.append(np.full(len(p), int(q)))
        G.append(np.tile(np.ones(3) if gain_fn is None else np.asarray(gain_fn(lab == q), float), (len(p), 1)))
        Gq.append(int(q))
        # (user, 2026-11-15) the piece's own colour: the distribution of its pixels at least 2 px inside (the blur's
        # reach: no mixing with the neighbours), mean and covariance (its shading and texture; noise included)
        # a thin piece (an arm seen edge-on, under 5 px across) has no pixel 2 px inside: then its innermost ones
        dq = cv2.distanceTransform(np.pad((lab == q).astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
        mq = dq >= min(2.0 + 1.0, float(dq.max()))
        cq = sn[mq].astype(np.float64)
        Cq = np.cov(cq.T) + np.eye(3) * 1e-3 if len(cq) > 3 else np.eye(3) * unit
        Cq = Cq + np.eye(3) * unit / 3  # a 3 px mean still carries noise: never narrower than it
        MU.append(np.tile(cq.mean(0), (len(p), 1))); CI.append(np.tile(np.linalg.inv(Cq), (len(p), 1, 1)))
        chains[int(q)] = (off, off + len(p))
        off += len(p)
    if not Ps:
        return None, {}
    P, N, NB, Q, Gn, MUa, CIa = (np.concatenate(a) for a in (Ps, Ns, NBs, Qs, G, MU, CI))
    DIST = os.environ.get("R8_DIST", "1") == "1"
    k = len(P)
    snf, stf = sn.astype(np.float32), st.astype(np.float32)
    vf = (valid > 0).astype(np.float32)[..., None]

    def ray(img, t):
        X = P[:, None, 0] + t[None] * N[:, None, 0]
        Y = P[:, None, 1] + t[None] * N[:, None, 1]
        return _bil(img, X.ravel(), Y.ravel()).reshape(X.shape + (img.shape[-1],))

    a = ray(snf, -np.arange(IN_D[0], IN_D[1] + 1e-6, 1.0)).mean(1)  # (k, 3) own colour now
    # (user, 2026-11-15, choice 1) "the same colour" allows the piece's own variation: per point, the spread of its
    # own colour a along its outline within MIN_RUN px each side (texture, shading: a turning body's shading changes
    # a little between frames), added to the pixel noise; per colour channel, mean over channels
    scale = np.full(k, float(unit))
    hw = max(MIN_RUN // stride, 1)
    for q, (s_, e_) in chains.items():
        L = e_ - s_
        if L < 3:
            continue
        aq = a[s_:e_]
        ii = (np.arange(L)[:, None] + np.arange(-hw, hw + 1)[None]) % L
        win = aq[ii]  # (L, 2hw+1, 3)
        tex = ((win - win.mean(1, keepdims=True)) ** 2).sum(-1).mean(1) / 3.0
        scale[s_:e_] = unit + tex
    step = int(round(1.0 / TSTEP))
    i_in = np.arange(int(IN_D[0]) * step, int(IN_D[1]) * step + 1, step)
    i_out = np.arange(int(OUT_D[0]) * step, int(OUT_D[1]) * step + 1, step)
    pad = int(max(IN_D[1], OUT_D[1])) * step

    def crossings(img, t0, t1, gain):
        ts = np.arange(t0 - IN_D[1], t1 + OUT_D[1] + 1e-6, TSTEP)
        c = ray(img, ts) * gain[:, None, :]
        if DIST:
            dc = c - MUa[:, None]
            D = np.einsum("kti,kij,ktj->kt", dc, CIa, dc)
        else:
            D = ((c - a[:, None]) ** 2).sum(-1) / np.maximum(scale, 1e-6)[:, None]
        up = np.zeros_like(D, bool)
        up[:, pad:-pad - 1] = (D[:, pad:-pad - 1] <= lev) & (D[:, pad + 1:-pad] > lev)
        J = np.arange(D.shape[1])
        jin = np.clip(J[:, None] - i_in[None], 0, len(ts) - 1)
        jout = np.clip(J[:, None] + 1 + i_out[None], 0, len(ts) - 1)
        cin = c[:, jin].mean(2)
        cout = c[:, jout].mean(2)
        cb = c[:, np.clip(J + 1 + step, 0, len(ts) - 1)]  # 1 px past the crossing: the boundary itself
        if DIST:
            di = cin - MUa[:, None]; do = cout - MUa[:, None]
            ok_in = np.einsum("kti,kij,ktj->kt", di, CIa, di) <= lev
            ok_out = (np.einsum("kti,kij,ktj->kt", do, CIa, do) > lev) | (((cout - cb) ** 2).sum(-1) / unit > lev)
        else:
            ok_in = ((cin - a[:, None]) ** 2).sum(-1) / scale[:, None] <= lev
            # (user, 2026-11-15) beyond the edge differs from the piece's own colour, or from the boundary's (a thin
            # line between two pieces of one colour: an arm's crease against the torso)
            ok_out = (((cout - a[:, None]) ** 2).sum(-1) / scale[:, None] > lev) | (((cout - cb) ** 2).sum(-1) / scale[:, None] > lev)
        up &= ok_in & ok_out
        ii, jj = np.nonzero(up)
        f = (lev - D[ii, jj]) / np.maximum(D[ii, jj + 1] - D[ii, jj], 1e-9)
        t = ts[jj] + f * TSTEP
        ed = cout[ii, jj] - (MUa[ii] if DIST else a[ii])
        ed /= np.maximum(np.linalg.norm(ed, axis=1, keepdims=True), 1e-9)
        slope = np.abs(((c[ii, jj + 1] - c[ii, jj]) * ed).sum(1)) / TSTEP
        return ii, t, scale[ii] / np.maximum(slope, 1e-6) ** 2, ts, jj

    ii, t, v, _, _ = crossings(snf, -IN_D[0], IN_D[0] + 2.0, np.ones((k, 3), np.float32))
    s0 = np.full(k, np.nan); v0 = np.full(k, np.nan)
    first = np.ones(len(ii), bool); first[1:] = ii[1:] != ii[:-1]  # nonzero is row-major: the first per point
    s0[ii[first]] = t[first]; v0[ii[first]] = v[first]
    # the light on a piece: unchanged, or changed as round it (piece_gain: the still majority within 15 px); per
    # piece the one under which more of its points find a crossing (user, 2026-11-15: the figure is not the floor
    # that brightened; the gain round it scaled its own colour off)
    res_g = []
    for gn in (np.ones((k, 3)), Gn):
        iT, tT, vT, tsT, jT = crossings(stf, -umax, umax, gn.astype(np.float32))
        seen = ray(vf, tsT)[..., 0] > 0.999
        keep = np.isfinite(s0[iT]) & seen[iT, jT] & seen[iT, np.minimum(jT + 1, len(tsT) - 1)]
        res_g.append((iT[keep], tT[keep], vT[keep]))
    choose = np.zeros(k, bool)  # True: the surroundings' gain
    for q, (s_, e_) in chains.items():
        n1 = len(np.unique(res_g[0][0][(res_g[0][0] >= s_) & (res_g[0][0] < e_)]))
        n2 = len(np.unique(res_g[1][0][(res_g[1][0] >= s_) & (res_g[1][0] < e_)]))
        choose[s_:e_] = n2 > n1
    k0 = ~choose[res_g[0][0]]; k1 = choose[res_g[1][0]]
    iT = np.r_[res_g[0][0][k0], res_g[1][0][k1]]; tT = np.r_[res_g[0][1][k0], res_g[1][1][k1]]; vT = np.r_[res_g[0][2][k0], res_g[1][2][k1]]
    return dict(P=P, N=N, NB=NB, Q=Q, s0=s0, idx=iT, u=s0[iT] - tT, var=v0[iT] + vT + QVAR), chains


def outline_edges(lab, X, chains, min_run=MIN_RUN, stride=2):
    """Each piece's outline cut into edges: runs of one neighbour (>= min_run px), cut again at corners (the turn
    residual beyond Z_ALPHA, as the junctions' test). -> list of dict(q, nb, i0, i1) (point indices into X, i1
    exclusive; a run across the chain's end wraps: given as an index array 'ix')"""
    out = []
    W = max(min_run // stride, 2)
    for q, (s, e) in chains.items():
        p = X["P"][s:e]; nb = X["NB"][s:e]; L = len(p)
        th = _turns(p, W)
        r = th - 0.5 * (np.roll(th, W) + np.roll(th, -W))
        r = (r + np.pi) % (2 * np.pi) - np.pi
        sd = max(1.4826 * np.median(np.abs(r - np.median(r))), QUANT_SD)
        corner = np.abs(r) / sd > Z_ALPHA
        # local corner peaks only
        cpk = corner & (np.abs(r) >= np.roll(np.abs(r), 1)) & (np.abs(r) >= np.roll(np.abs(r), -1))
        lab_ = nb.copy()
        cut = cpk | (lab_ != np.roll(lab_, 1))
        if not cut.any():
            cut[0] = True
        starts = np.flatnonzero(cut)
        for a_, b_ in zip(starts, np.r_[starts[1:], starts[0] + L]):
            ix = np.arange(a_, b_) % L
            if len(ix) * stride < min_run or nb[ix[0]] <= 0:
                continue
            out.append(dict(q=q, nb=int(nb[ix[0]]), ix=ix + s))
    return out


def match_edges(X, edges, umax, alpha, b_corr, stride=2):
    """Each edge's matches: (a, b) with the edge's points' shifts u_i = a + b tau_i (tau: px along the edge from its
    middle; b the turn). Votes: every point's candidates, for each b on a grid (steps moving the edge's ends by
    USTEP), give a = u - b tau; a peak of points agreeing within their noise (chi2(alpha, 1)) is a match; refined
    by weighted least squares on its points. A match counts only beyond chance: a point agrees by chance with
    probability w/(2 umax) (w its candidates' agreement windows summed), points independent per b_corr px:
    P(binomial(n, p) >= support) <= alpha / (number of (a, b) cells tried). Adds to each edge: c (middle), n
    (normal), t (tangent), m (list of (a, b, cov 2x2, support, n))"""
    lim1 = _chi2(alpha, 1)
    idx, U, V = X["idx"], X["u"], X["var"]
    order = np.argsort(idx, kind="stable")
    idx, U, V = idx[order], U[order], V[order]
    first = np.searchsorted(idx, np.arange(len(X["P"]) + 1))
    for e in edges:
        ix = e["ix"]
        p = X["P"][ix]; n = X["N"][ix]
        c = p.mean(0)
        nm = n.mean(0); nm /= max(np.linalg.norm(nm), 1e-9)
        tg = np.array([-nm[1], nm[0]])
        tau = (p - c) @ tg
        e.update(c=c, n=nm, t=tg, m=[])
        rows, us, vs = [], [], []
        for j, i in enumerate(ix):
            s, f_ = first[i], first[i + 1]
            rows += [j] * (f_ - s); us.append(U[s:f_]); vs.append(V[s:f_])
        if not rows:
            continue
        rows = np.array(rows); us = np.concatenate(us); vs = np.concatenate(vs)
        half = max(np.abs(tau).max(), 1.0)
        nb_ = int(np.ceil(np.tan(W_TURN) * half / USTEP))
        bs = np.arange(-nb_, nb_ + 1) * USTEP / half
        A = us[None] - bs[:, None] * tau[rows][None]  # (nb, m)
        # agreement counted per point (a point's several candidates count once): for every (b, a-centre)
        best = []
        npts = len(ix)
        OH = np.zeros((len(rows), npts), np.float32); OH[np.arange(len(rows)), rows] = 1.0
        tried = len(bs) * int(2 * umax / USTEP)
        nind = max(npts * stride / b_corr, 1.0)
        w = (2 * np.sqrt(lim1 * vs))
        pchance = min(1.0, np.bincount(rows, weights=w, minlength=npts).mean() / (2 * umax))
        for bi in range(len(bs)):
            a_c = A[bi]
            # candidate centres: each vote; agreement of others within their windows
            dif = np.abs(a_c[:, None] - a_c[None, :])
            agree = dif ** 2 <= lim1 * (vs[:, None] + vs[None, :])
            # support per centre: distinct points agreeing
            sup = ((agree.astype(np.float32) @ OH) > 0).sum(1)
            j = int(np.argmax(sup))
            best.append((sup[j], bi, j))
        best.sort(reverse=True)
        used = []
        for sup, bi, j in best:
            sup_ind = sup * stride / b_corr
            if _binom_tail(int(np.floor(sup_ind)), int(np.ceil(nind)), pchance) > alpha / tried:
                break
            a0, b0 = A[bi, j], bs[bi]
            if any(abs(a0 - a1) < ESEP and abs(b0 - b1) * half < ESEP for a1, b1, *_ in used):
                continue
            # refine: each point's candidate nearest the line, within chance
            pred = a0 + b0 * tau[rows]
            ok = (us - pred) ** 2 <= lim1 * vs
            # one per point: nearest
            sel = []
            for r in np.unique(rows[ok]):
                cand = np.flatnonzero(ok & (rows == r))
                sel.append(cand[np.argmin(np.abs(us[cand] - pred[cand]))])
            sel = np.array(sel)
            if len(sel) < 2:
                continue
            Am = np.stack([np.ones(len(sel)), tau[rows[sel]]], 1)
            Wt = 1.0 / vs[sel]
            C = np.linalg.pinv((Am.T * Wt) @ Am)
            ab = C @ ((Am.T * Wt) @ us[sel])
            C = C * b_corr / stride  # neighbouring points are not independent
            used.append((ab[0], ab[1], C, len(sel), npts))
            if len(used) >= KMAX:
                break
        e["m"] = used
    return edges


def _edge_rows(e, c0, affine):
    n, t, r = e["n"], e["t"], e["c"] - c0
    if not affine:
        return np.array([[n[0], n[1]], [0.0, 0.0]])
    return np.array([[n[0], n[1], n[0] * r[0], n[0] * r[1], n[1] * r[0], n[1] * r[1]],
                     [0.0, 0.0, n[0] * t[0], n[0] * t[1], n[1] * t[0], n[1] * t[1]]])


def _edge_explain(e, th, c0, affine, lim2):
    """The edge's match nearest the motion's prediction: (chi2 of (a, b) against it, index) ; inf when none."""
    if not e["m"]:
        return np.inf, -1
    pr = _edge_rows(e, c0, affine) @ th
    best = (np.inf, -1)
    for k, (a, b, C, *_ ) in enumerate(e["m"]):
        r = np.array([a, b]) - pr
        try:
            x = float(r @ np.linalg.solve(C, r))
        except np.linalg.LinAlgError:
            continue
        if x < best[0]:
            best = (x, k)
    return best


def group_motion_e(es, alpha, umax):
    """A piece's motion from most of its matched edges es (each with matches). Hypotheses: a translation from each
    pair of edges' first matches (their a: two normals) and each edge alone (along its normal); each refined
    (each edge's nearest match within chi2(alpha, 2), weighted least squares on (a, b)); the linear deformation
    added when it explains more edges, or the same edges beyond chi2(alpha, 4). Beyond chance: an edge agrees with
    a random motion with p = its matches' agreement ellipses' area / the searched area (2 umax x 2 tan W_TURN);
    P(binomial(edges, mean p) >= explained) <= alpha / hypotheses tried. -> dict or None (with why)"""
    lim2 = _chi2(alpha, 2)
    es = [e for e in es if e["m"]]
    if len(es) < 2:
        return None
    c0 = np.mean([e["c"] for e in es], 0)
    Hs = [es[i]["m"][0][0] * es[i]["n"] for i in range(len(es))]
    for i in range(len(es)):
        for j in range(i + 1, len(es)):
            M = np.stack([es[i]["n"], es[j]["n"]])
            if abs(np.linalg.det(M)) > 1e-3:
                Hs.append(np.linalg.solve(M, [es[i]["m"][0][0], es[j]["m"][0][0]]))
    best = None
    scored = []
    for h in Hs:
        ex = sum(_edge_explain(e, h, c0, False, lim2)[0] <= lim2 for e in es)
        scored.append((ex, len(scored)))
    scored.sort(reverse=True)
    for ex0, hi in scored[:5]:
        for affine in (False, True):
            th = np.r_[Hs[hi], np.zeros(4)] if affine else np.array(Hs[hi], float)
            for _ in range(10):
                R, Y, Wi = [], [], []
                for e in es:
                    x, k = _edge_explain(e, th, c0, affine, lim2)
                    if x <= lim2:
                        a, b, C, *_ = e["m"][k]
                        R.append(_edge_rows(e, c0, affine)); Y.append([a, b]); Wi.append(np.linalg.inv(C))
                if len(R) * 2 < len(th) + 1:
                    break
                A = np.zeros((len(th), len(th))); y = np.zeros(len(th))
                for Rm, Ym, Wm in zip(R, Y, Wi):
                    A += Rm.T @ Wm @ Rm; y += Rm.T @ Wm @ np.array(Ym)
                th_new = np.linalg.pinv(A) @ y
                done = np.allclose(th_new, th, atol=1e-4)
                th = th_new
                if done:
                    break
            res = [_edge_explain(e, th, c0, affine, lim2)[0] for e in es]
            n_in = int(sum(r <= lim2 for r in res)); chi = float(sum(r for r in res if r <= lim2))
            cand = dict(th=th, affine=affine, c0=c0, n_in=n_in, chi=chi, ex=[r <= lim2 for r in res])
            if not affine:
                tr = cand
                continue
            if not (cand["n_in"] > tr["n_in"] or (cand["n_in"] == tr["n_in"] and tr["chi"] - cand["chi"] > _chi2(alpha, 4))):
                cand = tr
            if best is None or cand["n_in"] > best["n_in"] or (cand["n_in"] == best["n_in"] and cand["chi"] < best["chi"]):
                best = cand
    area = 2 * umax * 2 * np.tan(W_TURN)
    ps = [min(1.0, sum(np.pi * lim2 * np.sqrt(max(np.linalg.det(C), 0)) for _, _, C, *_ in e["m"]) / area) for e in es]
    best["chance"] = _binom_tail(best["n_in"], len(es), float(np.mean(ps)))
    best["tried"] = len(Hs)
    best["real"] = best["chance"] <= alpha / len(Hs)
    best["edges"] = es
    best["n_test"] = len(es)
    return best


def group_order_e(lab, edges, alpha, umax, min_area=30):
    """As group_order, edge by edge. Rounds: each piece not fixed: its motion from its own edges (not claimed);
    only a motion beyond chance is used. Fixed first: pieces whose unexplained edges are within chance
    (binomial(edges, alpha)); else the one with the most explained edges. A fixed piece X claims a neighbour Y's
    edges facing X that X's motion explains and Y's does not. Pair (A, B): their shared edges (A's facing B, B's
    facing A): A in front when A's motion explains them (unexplained within chance) and B's does not.
    -> (motions {q: dict}, pairs list)"""
    lim2 = _chi2(alpha, 2)
    by = {}
    for e in edges:
        by.setdefault(e["q"], []).append(e)
    G, fixed, claimed = {}, set(), set()
    rnd = 0
    while True:
        todo = [q for q in by if q not in fixed]
        if not todo:
            break
        cur = {}
        for q in todo:
            g = group_motion_e([e for e in by[q] if id(e) not in claimed], alpha, umax)
            if g is None or not g["real"]:
                continue
            k_un = g["n_test"] - g["n_in"]
            g["unexplained"] = k_un
            g["hidden_chance"] = _binom_tail(k_un, g["n_test"], alpha)
            cur[q] = g
        if not cur:
            break
        clean = [q for q, g in cur.items() if g["hidden_chance"] > alpha]
        pick = clean if clean else [max(cur, key=lambda q: cur[q]["n_in"])]
        for q in pick:
            g = cur[q]; g["round"] = rnd; G[q] = g; fixed.add(q)
            for e in edges:
                if e["nb"] == q and e["q"] not in fixed and e["m"]:
                    xq = _edge_explain(e, g["th"], g["c0"], g["affine"], lim2)[0] <= lim2
                    gy = cur.get(e["q"])
                    xy = gy is not None and _edge_explain(e, gy["th"], gy["c0"], gy["affine"], lim2)[0] <= lim2
                    if xq and not xy:
                        claimed.add(id(e))
        rnd += 1
    pairs = []
    for A, B in adjacent_pairs(lab, min_area):
        sh = [e for e in edges if ((e["q"] == A and e["nb"] == B) or (e["q"] == B and e["nb"] == A)) and e["m"]]
        d = dict(a=A, b=B, front=None, why="", kA=0, kB=0, n=len(sh), pts=np.array([e["c"] for e in sh]).reshape(-1, 2))
        pairs.append(d)
        if not sh:
            d["why"] = "shared edge not matched"; continue
        if A not in G or B not in G:
            d["why"] = "a motion unknown"; continue
        uA = sum(_edge_explain(e, G[A]["th"], G[A]["c0"], G[A]["affine"], lim2)[0] > lim2 for e in sh)
        uB = sum(_edge_explain(e, G[B]["th"], G[B]["c0"], G[B]["affine"], lim2)[0] > lim2 for e in sh)
        d["kA"], d["kB"] = int(uA), int(uB)
        okA = _binom_tail(int(uA), len(sh), alpha) > alpha
        okB = _binom_tail(int(uB), len(sh), alpha) > alpha
        if okA and not okB:
            d["front"] = A
        elif okB and not okA:
            d["front"] = B
        else:
            d["why"] = "moves with both" if okA and okB else "moves with neither"
    return G, pairs


# ---- (2026-11-15) edge matching v2: an edge (even a curved one) moves as one: its points' shifts u_i = n_i . (v +
# w J (p_i - c)) (translation v, turn w about its middle c). Found as the piece's motion is: hypotheses v from
# pairs of points' candidates (normals apart) and single points (along their normal: a straight edge's only
# observable part); the support = points with a candidate within chance; refined with the turn by weighted least
# squares (pinv: a straight edge's tangential part stays undetermined and harmless). A match is kept only beyond
# chance. An edge's match = its chosen points and their shifts, tested as a whole against a piece's motion. ----
def match_edges2(X, edges, umax, alpha, b_corr, stride=2):
    lim1 = _chi2(alpha, 1)
    idx, U, V = X["idx"], X["u"], X["var"]
    order = np.argsort(idx, kind="stable")
    idx, U, V = idx[order], U[order], V[order]
    first = np.searchsorted(idx, np.arange(len(X["P"]) + 1))
    corr = b_corr / stride
    for e in edges:
        ix = e["ix"]
        p = X["P"][ix]; n = X["N"][ix]
        c = p.mean(0)
        e.update(c=c, m=[])
        rows, us, vs = [], [], []
        for j, i in enumerate(ix):
            s, f_ = first[i], first[i + 1]
            rows += [j] * (f_ - s); us.append(U[s:f_]); vs.append(V[s:f_])
        if len(set(rows)) < 2:
            continue
        rows = np.array(rows); us = np.concatenate(us); vs = np.concatenate(vs)
        nr = n[rows]
        npts = len(ix)
        # hypotheses
        Hs = [us[i] * nr[i] for i in range(len(us))]
        Ii, Jj = np.triu_indices(len(us), 1)
        det = nr[Ii, 0] * nr[Jj, 1] - nr[Ii, 1] * nr[Jj, 0]
        okp = (np.abs(det) > 0.05) & (rows[Ii] != rows[Jj])
        Ii, Jj, det = Ii[okp], Jj[okp], det[okp]
        vx = (us[Ii] * nr[Jj, 1] - us[Jj] * nr[Ii, 1]) / det
        vy = (nr[Ii, 0] * us[Jj] - nr[Jj, 0] * us[Ii]) / det
        Hs = np.concatenate([np.array(Hs).reshape(-1, 2), np.stack([vx, vy], 1)])
        Hs = Hs[np.all(np.abs(Hs) <= umax, 1)]
        if not len(Hs):
            continue
        OH = np.zeros((len(us), npts), np.float32); OH[np.arange(len(us)), rows] = 1.0
        pred = Hs @ nr.T  # (h, m)
        agree = (us[None] - pred) ** 2 <= lim1 * vs[None]
        sup = ((agree.astype(np.float32) @ OH) > 0).sum(1)
        w = 2 * np.sqrt(lim1 * vs)
        pch = min(1.0, np.bincount(rows, weights=w, minlength=npts).mean() / (2 * umax))
        nind = max(int(np.ceil(npts / corr)), 1)
        used = []
        free = np.ones(len(us), bool)  # candidates not yet taken by a match: a further match needs its own support
        AgOH = agree.astype(np.float32)
        while len(used) < KMAX:
            sup = (((AgOH * free[None]) @ OH) > 0).sum(1)
            h = int(np.argmax(sup))
            k_ind = int(np.floor(sup[h] / corr))
            if _binom_tail(k_ind, nind, pch) > alpha / len(Hs):
                break
            free &= ~agree[h]
            v = Hs[h]
            if any(np.hypot(*(v - m["v"])) < ESEP for m in used):
                continue
            th = np.r_[v, 0.0]
            for _ in range(5):
                A3 = np.stack([n[:, 0], n[:, 1], ((p - c) @ np.array([[0, 1], [-1, 0]]) * n).sum(1)], 1)  # n . J r
                pr = A3[rows] @ th
                ok = (us - pr) ** 2 <= lim1 * vs
                sel = []
                for r in np.unique(rows[ok]):
                    cand = np.flatnonzero(ok & (rows == r))
                    sel.append(cand[np.argmin(np.abs(us[cand] - pr[cand]))])
                sel = np.array(sel, int)
                if len(sel) < 2:
                    break
                Wt = 1.0 / vs[sel]
                Am = A3[rows[sel]]
                th_new = np.linalg.pinv((Am.T * Wt) @ Am) @ ((Am.T * Wt) @ us[sel])
                if abs(th_new[2]) > W_TURN:
                    th_new[2] = np.clip(th_new[2], -W_TURN, W_TURN)
                done = np.allclose(th_new, th, atol=1e-3)
                th = th_new
                if done:
                    break
            if len(sel) < 2:
                continue
            free[sel] = False
            if any(np.hypot(*(th[:2] - m_["v"])) < ESEP and abs(th[2] - m_["w"]) * max(np.abs((p - c) @ np.array([-n.mean(0)[1], n.mean(0)[0]])).max(), 1.0) < ESEP for m_ in used):
                continue  # the same match reached from another start
            m = dict(v=th[:2], w=th[2], pts=rows[sel], P=p[rows[sel]], N=n[rows[sel]], u=us[sel], var=vs[sel], support=len(sel), n=npts)
            used.append(m)
        e["m"] = used
    return edges


def _edge_explain2(e, th, c0, affine, alpha, b_corr, stride=2):
    """An edge's match nearest a piece's motion th: its points' shifts against the motion's prediction, chi over
    independent samples (stride / b_corr), within chi2(alpha, their number)? -> (chi - limit, index); inf none."""
    best = (np.inf, -1)
    for k, m in enumerate(e["m"]):
        A = _rows(m["P"], m["N"], c0, affine)
        r = m["u"] - A @ th
        f = stride / b_corr
        chi = float((r ** 2 / m["var"]).sum() * f)
        lim = _chi2(alpha, max(int(round(len(r) * f)), 1))
        if chi - lim < best[0]:
            best = (chi - lim, k)
    return best


def group_motion_e2(es, alpha, umax, b_corr, stride=2):
    es = [e for e in es if e["m"]]
    if len(es) < 2:
        return None
    c0 = np.mean([e["c"] for e in es], 0)
    Hs = []
    for e in es:
        for m in e["m"][:2]:
            Hs.append(m["v"])
    best = None
    for h in Hs:
        for affine in (False, True):
            th = np.r_[h, np.zeros(4)] if affine else np.array(h, float)
            for _ in range(8):
                A_, y_, w_ = [], [], []
                for e in es:
                    x, k = _edge_explain2(e, th, c0, affine, alpha, b_corr, stride)
                    if x <= 0:
                        m = e["m"][k]
                        A_.append(_rows(m["P"], m["N"], c0, affine)); y_.append(m["u"]); w_.append(1.0 / m["var"])
                if not A_:
                    break
                A = np.concatenate(A_); y = np.concatenate(y_); W = np.concatenate(w_)
                if len(y) < len(th) + 1:
                    break
                th_new = np.linalg.pinv((A.T * W) @ A) @ ((A.T * W) @ y)
                done = np.allclose(th_new, th, atol=1e-4)
                th = th_new
                if done:
                    break
            res = [_edge_explain2(e, th, c0, affine, alpha, b_corr, stride)[0] for e in es]
            n_in = int(sum(r <= 0 for r in res))
            cand = dict(th=th, affine=affine, c0=c0, n_in=n_in, score=float(sum(r for r in res if r <= 0)), ex=[r <= 0 for r in res])
            if not affine:
                tr = cand
                continue
            if cand["n_in"] <= tr["n_in"]:
                cand = tr  # the deformation only when it explains more edges
            if best is None or cand["n_in"] > best["n_in"] or (cand["n_in"] == best["n_in"] and cand["score"] < best["score"]):
                best = cand
    # beyond chance: an edge's match agrees with a random motion only if each of its independent samples does
    ps = []
    lim1 = _chi2(alpha, 1)
    for e in es:
        pe = 0.0
        for m in e["m"]:
            q = float(np.mean(2 * np.sqrt(lim1 * m["var"])) / (2 * umax))
            pe += q ** max(int(round(len(m["u"]) * stride / b_corr)), 1)
        ps.append(min(pe, 1.0))
    best["chance"] = _binom_tail(best["n_in"], len(es), float(np.mean(ps)))
    best["tried"] = 2 * len(Hs)
    best["real"] = best["chance"] <= alpha / best["tried"]
    best["edges"] = es
    best["n_test"] = len(es)
    return best


def group_order_e2(lab, edges, alpha, umax, b_corr, min_area=30, whole=None):
    """As group_order_e with edge matches v2. whole: {piece: match_whole list}."""
    whole = whole or {}
    by = {}
    for e in edges:
        by.setdefault(e["q"], []).append(e)
    G, fixed, claimed = {}, set(), set()
    ex = lambda e, g: _edge_explain2(e, g["th"], g["c0"], g["affine"], alpha, b_corr)[0] <= 0
    rnd = 0
    while True:
        todo = [q for q in by if q not in fixed]
        cur = {}
        for q in todo:
            g = group_motion_e3([e for e in by[q] if id(e) not in claimed], alpha, umax, b_corr, whole=whole.get(q, ()))
            if g is None or not g["real"]:
                continue
            g["unexplained"] = g["n_test"] - g["n_in"]
            g["hidden_chance"] = _binom_tail(g["unexplained"], g["n_test"], alpha)
            cur[q] = g
        if not cur:
            break
        clean = [q for q, g in cur.items() if g["hidden_chance"] > alpha]
        pick = clean if clean else [max(cur, key=lambda q: cur[q]["n_in"])]
        for q in pick:
            g = cur[q]; g["round"] = rnd; G[q] = g; fixed.add(q)
            for e in edges:
                if e["nb"] == q and e["q"] not in fixed and e["m"] and ex(e, g):
                    gy = cur.get(e["q"])
                    if gy is None or not ex(e, gy):
                        claimed.add(id(e))
        rnd += 1
    pairs = []
    for A, B in adjacent_pairs(lab, min_area):
        sh = [e for e in edges if ((e["q"] == A and e["nb"] == B) or (e["q"] == B and e["nb"] == A)) and e["m"]]
        d = dict(a=A, b=B, front=None, why="", kA=0, kB=0, n=len(sh), pts=np.array([e["c"] for e in sh]).reshape(-1, 2))
        pairs.append(d)
        if not sh:
            d["why"] = "shared edge not matched"; continue
        if A not in G or B not in G:
            d["why"] = "a motion unknown"; continue
        uA = sum(not ex(e, G[A]) for e in sh)
        uB = sum(not ex(e, G[B]) for e in sh)
        d["kA"], d["kB"] = int(uA), int(uB)
        okA = _binom_tail(int(uA), len(sh), alpha) > alpha
        okB = _binom_tail(int(uB), len(sh), alpha) > alpha
        if okA and not okB:
            d["front"] = A
        elif okB and not okA:
            d["front"] = B
        else:
            d["why"] = "moves with both" if okA and okB else "moves with neither"
    return G, pairs


def _pack(es, c0, affine, b_corr, stride, alpha):
    """All matches of edges es stacked for one motion model: rows A, shifts u, var, match id per row; per match its
    edge and its chi limit."""
    A_, u_, v_, mid, medge, mlim = [], [], [], [], [], []
    f = stride / b_corr
    k = 0
    for ei, e in enumerate(es):
        for m in e["m"]:
            A_.append(_rows(m["P"], m["N"], c0, affine)); u_.append(m["u"]); v_.append(m["var"])
            mid.append(np.full(len(m["u"]), k)); medge.append(ei)
            mlim.append(_chi2(alpha, max(int(round(len(m["u"]) * f)), 1)))
            k += 1
    return dict(A=np.concatenate(A_), u=np.concatenate(u_), var=np.concatenate(v_), mid=np.concatenate(mid),
                medge=np.array(medge), mlim=np.array(mlim), nm=k, ne=len(es), f=f)


def _explain_packed(pk, th):
    """Per edge: (best chi - limit over its matches, which match)."""
    r = pk["u"] - pk["A"] @ th
    chi = np.bincount(pk["mid"], weights=r ** 2 / pk["var"], minlength=pk["nm"]) * pk["f"] - pk["mlim"]
    best = np.full(pk["ne"], np.inf); arg = np.full(pk["ne"], -1)
    o = np.lexsort((chi, pk["medge"]))
    e_sorted = pk["medge"][o]
    firsts = np.r_[True, e_sorted[1:] != e_sorted[:-1]]
    best[e_sorted[firsts]] = chi[o[firsts]]
    arg[e_sorted[firsts]] = o[firsts]
    return best, arg


def group_order_e2(lab, edges, alpha, umax, b_corr, min_area=30, whole=None):
    """As group_order_e with edge matches v2. whole: {piece: match_whole list}."""
    whole = whole or {}
    by = {}
    for e in edges:
        by.setdefault(e["q"], []).append(e)
    G, fixed, claimed = {}, set(), set()
    ex = lambda e, g: _edge_explain2(e, g["th"], g["c0"], g["affine"], alpha, b_corr)[0] <= 0
    rnd = 0
    while True:
        todo = [q for q in by if q not in fixed]
        cur = {}
        for q in todo:
            g = group_motion_e3([e for e in by[q] if id(e) not in claimed], alpha, umax, b_corr, whole=whole.get(q, ()))
            if g is None or not g["real"]:
                continue
            g["unexplained"] = g["n_test"] - g["n_in"]
            g["hidden_chance"] = _binom_tail(g["unexplained"], g["n_test"], alpha)
            cur[q] = g
        if not cur:
            break
        clean = [q for q, g in cur.items() if g["hidden_chance"] > alpha]
        pick = clean if clean else [max(cur, key=lambda q: cur[q]["n_in"])]
        for q in pick:
            g = cur[q]; g["round"] = rnd; G[q] = g; fixed.add(q)
            for e in edges:
                if e["nb"] == q and e["q"] not in fixed and e["m"] and ex(e, g):
                    gy = cur.get(e["q"])
                    if gy is None or not ex(e, gy):
                        claimed.add(id(e))
        rnd += 1
    pairs = []
    for A, B in adjacent_pairs(lab, min_area):
        sh = [e for e in edges if ((e["q"] == A and e["nb"] == B) or (e["q"] == B and e["nb"] == A)) and e["m"]]
        d = dict(a=A, b=B, front=None, why="", kA=0, kB=0, n=len(sh), pts=np.array([e["c"] for e in sh]).reshape(-1, 2))
        pairs.append(d)
        if not sh:
            d["why"] = "shared edge not matched"; continue
        if A not in G or B not in G:
            d["why"] = "a motion unknown"; continue
        uA = sum(not ex(e, G[A]) for e in sh)
        uB = sum(not ex(e, G[B]) for e in sh)
        d["kA"], d["kB"] = int(uA), int(uB)
        okA = _binom_tail(int(uA), len(sh), alpha) > alpha
        okB = _binom_tail(int(uB), len(sh), alpha) > alpha
        if okA and not okB:
            d["front"] = A
        elif okB and not okA:
            d["front"] = B
        else:
            d["why"] = "moves with both" if okA and okB else "moves with neither"
    return G, pairs


def _pack(es, c0, affine, b_corr, stride, alpha):
    """All matches of edges es stacked for one motion model: rows A, shifts u, var, match id per row; per match its
    edge and its chi limit."""
    A_, u_, v_, mid, medge, mlim = [], [], [], [], [], []
    f = stride / b_corr
    k = 0
    for ei, e in enumerate(es):
        for m in e["m"]:
            A_.append(_rows(m["P"], m["N"], c0, affine)); u_.append(m["u"]); v_.append(m["var"])
            mid.append(np.full(len(m["u"]), k)); medge.append(ei)
            mlim.append(_chi2(alpha, max(int(round(len(m["u"]) * f)), 1)))
            k += 1
    return dict(A=np.concatenate(A_), u=np.concatenate(u_), var=np.concatenate(v_), mid=np.concatenate(mid),
                medge=np.array(medge), mlim=np.array(mlim), nm=k, ne=len(es), f=f)


def _explain_packed(pk, th):
    """Per edge: (best chi - limit over its matches, which match)."""
    r = pk["u"] - pk["A"] @ th
    chi = np.bincount(pk["mid"], weights=r ** 2 / pk["var"], minlength=pk["nm"]) * pk["f"] - pk["mlim"]
    best = np.full(pk["ne"], np.inf); arg = np.full(pk["ne"], -1)
    o = np.lexsort((chi, pk["medge"]))
    e_sorted = pk["medge"][o]
    firsts = np.r_[True, e_sorted[1:] != e_sorted[:-1]]
    best[e_sorted[firsts]] = chi[o[firsts]]
    arg[e_sorted[firsts]] = o[firsts]
    return best, arg


def group_motion_e3(es, alpha, umax, b_corr, stride=2, whole=()):
    """group_motion_e2, vectorized over the matches. whole: the piece's whole-outline matches (match_whole), each a
    further start (user, 2026-11-15: the whole outline sets the tone; the motion kept is the one most edges agree
    with, whichever start it came from)."""
    es = [e for e in es if e["m"]]
    if len(es) < 2:
        return None
    c0 = np.mean([e["c"] for e in es], 0)
    # (user, 2026-11-15) consistency over the whole outline: a motion is ranked by how much of the outline (points)
    # its explained edges cover, not by how many edges (a short edge matches almost anywhere)
    elen = np.array([len(e["ix"]) for e in es], float)
    pks = {aff: _pack(es, c0, aff, b_corr, stride, alpha) for aff in (False, True)}
    Hs = [(np.asarray(m["v"], float), None) for e in es for m in e["m"][:2]]
    Hs += [(None, rigid_to_affine(m, c0)) for m in whole]
    best = None
    for h, haff in Hs:
        for affine in (False, True):
            if h is None and not affine:
                h = haff[:2]
            pk = pks[affine]
            th = (haff.copy() if haff is not None else np.r_[h, np.zeros(4)]) if affine else np.array(h, float)
            for _ in range(8):
                b, arg = _explain_packed(pk, th)
                use = np.isin(pk["mid"], arg[b <= 0])
                if use.sum() < len(th) + 1:
                    break
                A = pk["A"][use]; W = 1.0 / pk["var"][use]
                th_new = np.linalg.pinv((A.T * W) @ A) @ ((A.T * W) @ pk["u"][use])
                done = np.allclose(th_new, th, atol=1e-4)
                th = th_new
                if done:
                    break
            b, arg = _explain_packed(pk, th)
            use = np.isin(pk["mid"], arg[b <= 0])
            if use.sum() >= len(th):
                A = pk["A"][use]; W = 1.0 / pk["var"][use]
                cov = np.linalg.pinv((A.T * W) @ A) * (b_corr / stride)
            else:
                cov = np.eye(len(th)) * np.inf
            cand = dict(th=th, cov=cov, affine=affine, c0=c0, n_in=int((b <= 0).sum()), pts=float(elen[b <= 0].sum()), score=float(b[b <= 0].sum()), ex=list(b <= 0), from_whole=haff is not None)
            if not affine:
                tr = cand
                continue
            if cand["pts"] <= tr["pts"]:
                cand = tr  # the deformation only when it explains more of the outline
            if best is None or cand["pts"] > best["pts"] or (cand["pts"] == best["pts"] and cand["score"] < best["score"]):
                best = cand
    lim1 = _chi2(alpha, 1)
    ps = []
    for e in es:
        pe = sum(float(np.mean(2 * np.sqrt(lim1 * m["var"])) / (2 * umax)) ** max(int(round(len(m["u"]) * stride / b_corr)), 1) for m in e["m"])
        ps.append(min(pe, 1.0))
    best["chance"] = _binom_tail(best["n_in"], len(es), float(np.mean(ps)))
    best["tried"] = 2 * len(Hs)
    best["real"] = best["chance"] <= alpha / best["tried"]
    best["edges"] = es
    best["n_test"] = len(es)
    return best


def disp_of(g, x):
    """A group motion's displacement at point x and its 2x2 covariance."""
    r = x - g["c0"]
    if g["affine"]:
        J = np.array([[1, 0, r[0], r[1], 0, 0], [0, 1, 0, 0, r[0], r[1]]], float)
    else:
        J = np.eye(2)
    return J @ g["th"], J @ g["cov"] @ J.T


def still_by_parallax(g, g0, epi, x, alpha):
    """(user, 2026-11-15) is a piece with motion g still? After the ground's motion H a still point's remaining
    displacement is the camera's translation seen at its own depth: along the line from it to the epipole epi
    (homogeneous K t). So: g - g0 (the ground's shared motion) at x, its part across that line within chance
    (z at alpha, two sided); with no translation (epi at the origin) the whole difference within chi2(alpha, 2).
    -> (still, z)"""
    d, C = disp_of(g, x)
    d0, C0 = disp_of(g0, x)
    r = d - d0
    S = C + C0
    if not np.all(np.isfinite(S)):
        return False, np.inf
    if np.linalg.norm(epi[:2]) < 1e-9 and abs(epi[2]) < 1e-9:
        chi = float(r @ np.linalg.pinv(S) @ r)
        return chi <= _chi2(alpha, 2), chi
    dirv = epi[:2] / epi[2] - x if abs(epi[2]) > 1e-9 * np.linalg.norm(epi[:2]) else epi[:2]
    dirv = dirv / max(np.linalg.norm(dirv), 1e-12)
    perp = np.array([-dirv[1], dirv[0]])
    zz = float(r @ perp) / np.sqrt(max(float(perp @ S @ perp), 1e-12))
    return abs(zz) <= Z_ALPHA, zz


# ==== (user, 2026-11-15) motion by MATCHING, not by search. Both frames' outlines found separately and cut into edges
# at corners; edges matched in three stages, each only for the edges the one before left unmatched:
#   1. edge to edge (end to end);  2. the edge from any start along the other frame's outline of a matching piece;
#   3. any outline, any start.
# A match: the two point runs (same arc-length spacing) aligned by a rigid motion in closed form (Kabsch), then
# point-to-line refinement; kept when its residual is within chance. A straight edge is extended past its corners
# into its neighbours until its position along itself is fixed to 1 px (user: a straight edge alone cannot fix
# that). A piece's motion then from most of its edges' matches; occlusion order as before. ====
SD_ALONG = 1.0  # px: the least-fixed direction of an edge's position must be known this well (the evaluation's 1 px)


def frame_outlines(lab, img, unit, alpha, min_area=30, stride=2, only=None):
    """One frame's piece outlines with sub-pixel boundary points (user, 2026-11-15: placed where the image's colour
    changes fastest across the boundary, the edge's middle, so that the same edge lands on the same place in both
    frames whatever the pieces' cutting; not where the colour leaves the piece's own range, which moved with how
    wide that range was). Each chain point (every `stride` px) is moved along its outward normal, within -2..+3 px,
    to the largest colour gradient (parabola through the peak); a boundary point exists only where the colour 2 px
    to each side differs beyond chi2(alpha, 3) (each side noise unit); its variance unit / gradient^2. Normals from
    the boundary points themselves, over MIN_RUN px of outline (not across gaps). Also each point's inside colour
    (2-4 px in) and its local spread along the outline. -> {q: dict(P, N, var, nb, mu, C, ok, a, tex, unit)}"""
    lev = _chi2(alpha, 3)
    imgf = img.astype(np.float32)
    out = {}
    ts = np.arange(-2.0, 3.0 + 1e-6, 0.25)
    for q in (np.unique(lab) if only is None else only):
        if q <= 0 or (lab == q).sum() < min_area:
            continue
        ch = _chain(lab == q)
        if not ch:
            continue
        p = max(ch, key=len)
        n = _normals(p)
        nb = _neighbours(lab, int(q), p)
        p, n, nb = p[::stride], n[::stride], nb[::stride]
        dq = cv2.distanceTransform(np.pad((lab == q).astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
        mq = dq >= min(3.0, float(dq.max()))
        cq = imgf[mq].astype(np.float64)
        C = (np.cov(cq.T) if len(cq) > 3 else np.zeros((3, 3))) + np.eye(3) * unit
        mu = cq.mean(0)
        X = p[:, None, 0] + ts[None] * n[:, None, 0]
        Y = p[:, None, 1] + ts[None] * n[:, None, 1]
        c = _bil(imgf, X.ravel(), Y.ravel()).reshape(X.shape + (3,))
        g = np.linalg.norm(np.gradient(c, 0.25, axis=1), axis=-1)  # colour change per px along the normal
        j = np.clip(np.argmax(g[:, 1:-1], 1) + 1, 1, len(ts) - 2)
        i = np.arange(len(p))
        g0, g1, g2 = g[i, j - 1], g[i, j], g[i, j + 1]
        den = g0 - 2 * g1 + g2
        off = np.where(den < 0, 0.5 * (g0 - g2) / np.where(den < 0, den, -1.0), 0.0)
        s0 = ts[j] + np.clip(off, -0.5, 0.5) * 0.25
        P = p + s0[:, None] * n
        # an edge there: the colour 2 px each side differs beyond chance
        cin = _bil(imgf, P[:, 0] - 2 * n[:, 0], P[:, 1] - 2 * n[:, 1])
        cout = _bil(imgf, P[:, 0] + 2 * n[:, 0], P[:, 1] + 2 * n[:, 1])
        has = ((cin - cout) ** 2).sum(1) / (2 * unit) > lev
        var = np.where(has, unit / np.maximum(g1, 1e-6) ** 2, np.inf)
        # normals from the boundary points over MIN_RUN px (h points each side), not across points without an edge
        h = max(MIN_RUN // (2 * stride), 1)
        L = len(P)
        Nb = n.copy()
        for k_ in range(L):
            if not has[k_]:
                continue
            lo_, hi_ = k_, k_
            for d in range(1, h + 1):
                if has[(k_ - d) % L]:
                    lo_ = k_ - d
                else:
                    break
            for d in range(1, h + 1):
                if has[(k_ + d) % L]:
                    hi_ = k_ + d
                else:
                    break
            if hi_ - lo_ >= 2:
                tv = P[hi_ % L] - P[lo_ % L]
                nv = np.array([tv[1], -tv[0]]) / max(np.linalg.norm(tv), 1e-9)
                Nb[k_] = nv if nv @ n[k_] >= 0 else -nv
        ins = np.mean([_bil(imgf, P[:, 0] - d * Nb[:, 0], P[:, 1] - d * Nb[:, 1]) for d in (2.0, 3.0, 4.0)], 0)
        hw = max(MIN_RUN // stride, 1)
        ii = (np.arange(L)[:, None] + np.arange(-hw, hw + 1)[None]) % L
        win = ins[ii]
        tex = ((win - win.mean(1, keepdims=True)) ** 2).sum(-1).mean(1) / 3.0
        out[int(q)] = dict(P=P, N=Nb, var=var, nb=nb, mu=mu, C=C, ok=has, a=ins, tex=tex, unit=float(unit))
    return out


def _corner_cuts(P, W):
    th = _turns(P, W)
    r = th - 0.5 * (np.roll(th, W) + np.roll(th, -W))
    r = (r + np.pi) % (2 * np.pi) - np.pi
    sd = max(1.4826 * np.median(np.abs(r - np.median(r))), QUANT_SD)
    a = np.abs(r)
    return (a / sd > Z_ALPHA) & (a >= np.roll(a, 1)) & (a >= np.roll(a, -1))


def cut_edges(O, stride=2, min_run=MIN_RUN, by_neighbour=True):
    """Edges of each outline: cut at corners (and where the neighbour changes, for the order later); each edge's
    run extended past its ends into the outline until its position along its weakest direction is fixed to
    SD_ALONG (user: a straight edge takes in part of its neighbours round the corner). -> list of dict(q, ix (core),
    ex (extended), nb)"""
    W = max(min_run // stride, 2)
    edges = []
    for q, o in O.items():
        P, N, var, nb, ok = o["P"], o["N"], o["var"], o["nb"], o["ok"]
        L = len(P)
        if L < 2 * W:
            continue
        cut = _corner_cuts(P, W)
        if by_neighbour:
            cut |= nb != np.roll(nb, 1)
        if not cut.any():
            cut[0] = True
        st = np.flatnonzero(cut)
        for a, b in zip(st, np.r_[st[1:], st[0] + L]):
            ix = np.arange(a, b) % L
            if len(ix) * stride < min_run:
                continue
            lo_, hi_ = a, b  # extended run [lo_, hi_)

            def sd_along(lo_, hi_):
                jj = np.arange(lo_, hi_) % L
                jj = jj[ok[jj]]
                if len(jj) < 3:
                    return np.inf
                w = 1.0 / np.maximum(var[jj], 1e-6) * (stride / B_CORR_R8)
                I = (N[jj].T * w) @ N[jj]
                ev = np.linalg.eigvalsh(I)
                return 1.0 / np.sqrt(max(ev[0], 1e-12))

            sd = sd_along(lo_, hi_)
            side = 0
            while sd > SD_ALONG and hi_ - lo_ < L:
                if side == 0:
                    lo_ -= 1
                else:
                    hi_ += 1
                side ^= 1
                sd = sd_along(lo_, hi_)
            ex = np.arange(lo_, hi_) % L
            edges.append(dict(q=q, ix=ix, ex=ex, nb=int(nb[ix[len(ix) // 2]]), sd_along=sd))
    return edges


NEAR_RASTER = os.environ.get("R8_RASTER", "1") == "1"
R8_BATCH = os.environ.get("R8_BATCH", "1") == "1"  # (2026-11-16, speed) batched explain/refine in piece_parts, chance_share
TOPALL = os.environ.get("R8_TOPALL", "1") == "1"  # (user, 2026-11-16) match_whole: the best starts over all then outlines
SYS_R8 = 0.288  # px: the boundary points' noise beyond their own (calibrated, seeds 300-306, gradient-peak points, 2026-11-15: still background 0.206 (r8_sys.py), moving targets 0.288 (r8_sys_moving.py); which pieces move is not known before matching, so the larger)
B_CORR_R8 = 3.75  # px: as edge_vel7.B_CORR (neighbouring boundary points are not independent)


def _kabsch(A, B, w=None):
    """Rigid motion (R, t) with R A + t ~ B (rows are points), weighted."""
    w = np.ones(len(A)) if w is None else w
    ca = (A * w[:, None]).sum(0) / w.sum(); cb = (B * w[:, None]).sum(0) / w.sum()
    Hm = ((A - ca) * w[:, None]).T @ (B - cb)
    U_, _, Vt = np.linalg.svd(Hm)
    d = np.sign(np.linalg.det(Vt.T @ U_.T))
    R = Vt.T @ np.diag([1, d]) @ U_.T
    return R, cb - R @ ca


def _kabsch_batch(A, B):
    """Many alignments at once: A, B (m, k, 2) -> angle (m,), t (m, 2) with R(angle) A + t ~ B (equal weights)."""
    ca, cb = A.mean(1), B.mean(1)
    a, b = A - ca[:, None], B - cb[:, None]
    s = (a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]).sum(1)
    c = (a * b).sum((1, 2))
    ang = np.arctan2(s, c)
    cs, sn = np.cos(ang), np.sin(ang)
    Ra = np.stack([cs * ca[:, 0] - sn * ca[:, 1], sn * ca[:, 0] + cs * ca[:, 1]], 1)
    return ang, cb - Ra


def match_stage(Pn, Nn, Vn, T, starts, wmax, umax, alpha):
    """Align the now run Pn (k, 2; normals Nn, variances Vn) to then outlines: for each (then outline index o,
    start s): then points T[o]['P'][s + i] (i = 0..k-1, wrapping), Kabsch, then point-to-line residuals along the
    now normals (the then point nearest along the run). Kept: |turn| <= wmax, |shift| <= umax, residual chi within
    chance (independent samples per B_CORR_R8 px). -> list of (chi, o, s, angle, t, per-point normal shifts u)"""
    k = len(Pn)
    res = []
    lim = _chi2(alpha, max(int(round(k * 2 / B_CORR_R8)) - 3, 1))
    for o, ss in starts:
        Tp = T[o]["P"]
        L = len(Tp)
        if L < k or not len(ss):
            continue
        ss = np.asarray(ss)
        idx = (ss[:, None] + np.arange(k)[None]) % L
        B = Tp[idx]  # (m, k, 2) then points
        ang, t = _kabsch_batch(B, np.broadcast_to(Pn, B.shape))  # R B + t ~ Pn
        ok = (np.abs(ang) <= wmax + 0.2) & (np.linalg.norm((Pn[None] - B).mean(1), axis=1) <= umax + k)  # loose: refined below
        if not ok.any():
            continue
        B, ang, t, ss = B[ok], ang[ok], t[ok], ss[ok]
        # point-to-line refinement of every start (the arc-length pairing is only a start: pixel chains step 1 or
        # 1.4 px, so the pairing drifts along the run): each now point against the nearest aligned then point, the
        # rigid motion's 3 numbers by weighted least squares on the normal residuals, a few rounds, all starts at once
        m = len(ss)
        win = (ss[:, None] + np.arange(-k // 2, k + k // 2)[None]) % L
        Bw = Tp[win]  # (m, w, 2)
        a_, t_ = ang.copy(), t.copy()
        W = 1.0 / Vn
        sw = np.sqrt(W)
        for _ in range(5):
            cs, sn = np.cos(a_), np.sin(a_)
            Q = np.stack([cs[:, None] * Bw[..., 0] - sn[:, None] * Bw[..., 1], sn[:, None] * Bw[..., 0] + cs[:, None] * Bw[..., 1]], -1) + t_[:, None]
            jn = np.argmin(((Pn[None, :, None] - Q[:, None]) ** 2).sum(-1), 2)  # (m, k)
            q = np.take_along_axis(Q, jn[..., None], 1)
            rr = ((Pn[None] - q) * Nn[None]).sum(-1)
            c0 = q.mean(1)
            rot = Nn[None, :, 0] * -(q[..., 1] - c0[:, None, 1]) + Nn[None, :, 1] * (q[..., 0] - c0[:, None, 0])
            J = np.stack([np.broadcast_to(Nn[None, :, 0], rot.shape), np.broadcast_to(Nn[None, :, 1], rot.shape), rot], -1) * sw[None, :, None]
            A = np.einsum("mki,mkj->mij", J, J) + np.eye(3)[None] * 1e-9
            g = np.einsum("mki,mk->mi", J, rr * sw[None])
            dx = np.linalg.solve(A, g[..., None])[..., 0]
            cd, sd = np.cos(dx[:, 2]), np.sin(dx[:, 2])
            Rc0 = np.stack([cd * c0[:, 0] - sd * c0[:, 1], sd * c0[:, 0] + cd * c0[:, 1]], 1)
            # new map: x -> R(dθ)(R x + t - c0) + c0 + d
            t_ = np.stack([cd * t_[:, 0] - sd * t_[:, 1], sd * t_[:, 0] + cd * t_[:, 1]], 1) - Rc0 + c0 + dx[:, :2]
            a_ = a_ + dx[:, 2]
            if np.abs(dx).max() < 1e-3:
                break
        cs, sn = np.cos(a_), np.sin(a_)
        Q = np.stack([cs[:, None] * Bw[..., 0] - sn[:, None] * Bw[..., 1], sn[:, None] * Bw[..., 0] + cs[:, None] * Bw[..., 1]], -1) + t_[:, None]
        jn = np.argmin(((Pn[None, :, None] - Q[:, None]) ** 2).sum(-1), 2)
        q = np.take_along_axis(Q, jn[..., None], 1)
        rr = ((Pn[None] - q) * Nn[None]).sum(-1)
        ch = (rr ** 2 * W[None]).sum(1) * (2 / B_CORR_R8)
        Bm = np.take_along_axis(Bw, jn[..., None], 1)  # matched then points, unrotated
        mshift = (Pn[None] - Bm).mean(1)
        for g in np.flatnonzero((ch <= lim) & (np.abs(a_) <= wmax) & (np.linalg.norm(mshift, axis=1) <= umax)):
            u = ((Pn - Bm[g]) * Nn).sum(1)  # measured normal shift now - then
            res.append((float(ch[g]), o, int(ss[g]), float(a_[g]), t_[g].copy(), u))
    return res


def match_edges3(On, Ot, H, edges, umax, alpha, wmax=W_TURN, kmax=int(os.environ.get("R8_KMAX", str(KMAX)))):
    """Three-stage matching (see above) of the now edges `edges` (cut_edges of On) against the frame before's
    outlines Ot (its own pixels; carried into this frame by H: the camera removed). Colour: a then outline is a
    candidate only if its piece's colour matches this piece's (means within chi2(alpha, 3) of the summed
    covariances). Each edge gets 'm' (matches: v (shift at its middle), w (turn), P, N, u, var, stage)."""
    # then outlines in this frame's coordinates
    T = {}
    for q, o in Ot.items():
        Pm = o["P"]
        w = H[2, 0] * Pm[:, 0] + H[2, 1] * Pm[:, 1] + H[2, 2]
        Pt = np.stack([(H[0, 0] * Pm[:, 0] + H[0, 1] * Pm[:, 1] + H[0, 2]) / w, (H[1, 0] * Pm[:, 0] + H[1, 1] * Pm[:, 1] + H[1, 2]) / w], 1)
        T[q] = dict(P=Pt, mu=o["mu"], C=o["C"], cen=Pt.mean(0), rad=np.linalg.norm(Pt - Pt.mean(0), axis=1).max())
    lev = _chi2(alpha, 3)
    for e in edges:
        o = On[e["q"]]
        ex = e["ex"][o["ok"][e["ex"]]]
        e["m"] = []
        if len(ex) < 3:
            continue
        Pn, Nn, Vn = o["P"][ex], o["N"][ex], o["var"][ex] + 2 * SYS_R8 ** 2
        cen = Pn.mean(0)
        e["c"] = Pn[: max(len(Pn), 1)].mean(0)
        same = []
        for qt, tt in T.items():
            if np.linalg.norm(tt["cen"] - cen) > umax + tt["rad"] + np.linalg.norm(Pn - cen, axis=1).max():
                continue
            d = o["mu"] - tt["mu"]
            if d @ np.linalg.solve(o["C"] + tt["C"], d) <= lev:
                same.append(qt)
        found = []
        for stage in (1, 2, 3):
            if stage == 1:
                # end to end: the then outlines' own edges of similar length (their corners as starts)
                starts = []
                for qt in same:
                    Tp = T[qt]["P"]
                    if len(Tp) < 2 * 4:
                        continue
                    cc = np.flatnonzero(_corner_cuts(Tp, max(MIN_RUN // 2, 2)))
                    starts.append((qt, cc))
            elif stage == 2:
                starts = [(qt, np.arange(len(T[qt]["P"]))) for qt in same]
            else:
                starts = [(qt, np.arange(len(T[qt]["P"]))) for qt in T if qt not in same and np.linalg.norm(T[qt]["cen"] - cen) <= umax + T[qt]["rad"] + 40]
            # for stage 1 the run starts at the edge's own first point: align the core start to then corners
            if stage == 1:
                off = int(np.flatnonzero(ex == e["ix"][0])[0]) if (ex == e["ix"][0]).any() else 0
                starts = [(qt, (cc - off)) for qt, cc in starts]
            r = match_stage(Pn, Nn, Vn, T, starts, wmax, umax, alpha)
            if r:
                found += [(c_, st_, stage, ang, t, u) for c_, st_, _, ang, t, u in [(x[0], x[2], x[1], x[3], x[4], x[5]) for x in r]]
                if os.environ.get("R8_ALLSTAGES", "0") != "1":
                    break
        found.sort(key=lambda x: x[0])
        kept = []
        for chi, s_, stage, ang, t, u in found:
            # shift at the edge's middle under this rigid motion: R c + t - c
            cs, sn = np.cos(ang), np.sin(ang)
            v = np.array([cs * cen[0] - sn * cen[1], sn * cen[0] + cs * cen[1]]) + t - cen
            if any(np.hypot(*(v - m["v"])) < ESEP and abs(ang - m["w"]) * 10 < ESEP for m in kept):
                continue
            kept.append(dict(v=v, w=ang, t=np.asarray(t, float), P=Pn, N=Nn, u=u, var=Vn, stage=stage, chi=chi))
            if len(kept) >= kmax:
                break
        e["m"] = kept
    return edges


def _then_outlines(Ot, H):
    T = {}
    for q, o in Ot.items():
        Pm = o["P"]
        w = H[2, 0] * Pm[:, 0] + H[2, 1] * Pm[:, 1] + H[2, 2]
        Pt = np.stack([(H[0, 0] * Pm[:, 0] + H[0, 1] * Pm[:, 1] + H[0, 2]) / w, (H[1, 0] * Pm[:, 0] + H[1, 1] * Pm[:, 1] + H[1, 2]) / w], 1)
        T[q] = dict(P=Pt[o["ok"]], mu=o["mu"], C=o["C"], cen=Pt.mean(0), rad=np.linalg.norm(Pt - Pt.mean(0), axis=1).max())
    return T


def _nearest_idx(cache, Tp, Pn, w, t):
    """Index of the point of Tp nearest each of Pn after the motion x -> R(w) x + t is applied to Tp: Pn carried back
    by the motion's inverse into Tp's own coordinates, then a raster of Tp's points labelled by nearest point
    (distance transform with labels), built once per Tp (kept in `cache`)."""
    if NEAR_RASTER:
        if "_ras" not in cache:
            lo = np.floor(Tp.min(0)).astype(int) - 2
            hi = np.ceil(Tp.max(0)).astype(int) + 3
            img = np.ones((hi[1] - lo[1], hi[0] - lo[0]), np.uint8)
            ij = np.round(Tp - lo).astype(int)
            img[ij[:, 1], ij[:, 0]] = 0
            _, lbl = cv2.distanceTransformWithLabels(img, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
            lut = np.zeros(lbl.max() + 1, int)
            lut[lbl[ij[:, 1], ij[:, 0]]] = np.arange(len(Tp))
            cache["_ras"] = (lo, lbl, lut)
        lo, lbl, lut = cache["_ras"]
        Rm = np.array([[np.cos(w), -np.sin(w)], [np.sin(w), np.cos(w)]])
        Pb = (Pn - t) @ Rm
        ij = np.round(Pb - lo).astype(int)
        ij[:, 0] = np.clip(ij[:, 0], 0, lbl.shape[1] - 1); ij[:, 1] = np.clip(ij[:, 1], 0, lbl.shape[0] - 1)
        return lut[lbl[ij[:, 1], ij[:, 0]]]
    Q = Tp @ np.array([[np.cos(w), np.sin(w)], [-np.sin(w), np.cos(w)]]) + t
    return np.concatenate([np.argmin(((Pn[i:i + 256, None] - Q[None]) ** 2).sum(-1), 1) for i in range(0, len(Pn), 256)])


def _gn_step_batch(Nn, W, q, rr, inl):
    """One point-to-line Gauss-Newton step for S motions at once (as the lstsq step in refine_rigid2 / match_whole,
    by its normal equations): q (S, K, 2) matched points, rr (S, K) residuals, inl (S, K) points used. -> c0 (S, 2),
    dx (S, 3)"""
    m = inl.astype(float)
    c0 = (q * m[..., None]).sum(1) / np.maximum(m.sum(1), 1)[:, None]
    rot = Nn[None, :, 0] * -(q[..., 1] - c0[:, None, 1]) + Nn[None, :, 1] * (q[..., 0] - c0[:, None, 0])
    J = np.stack([np.broadcast_to(Nn[None, :, 0], rot.shape), np.broadcast_to(Nn[None, :, 1], rot.shape), rot], -1)  # (S, K, 3)
    w_ = m * W[None]
    A = np.einsum("ski,skj,sk->sij", J, J, w_)
    b = np.einsum("ski,sk,sk->si", J, rr, w_)
    dx = np.linalg.solve(A + 1e-12 * np.eye(3)[None], b[..., None])[..., 0]
    return c0, dx


def _apply_step(w, t, c0, dx):
    cd, sd = np.cos(dx[:, 2]), np.sin(dx[:, 2])
    t2 = np.stack([cd * t[:, 0] - sd * t[:, 1], sd * t[:, 0] + cd * t[:, 1]], 1) - np.stack([cd * c0[:, 0] - sd * c0[:, 1], sd * c0[:, 0] + cd * c0[:, 1]], 1) + c0 + dx[:, :2]
    return w + dx[:, 2], t2


def _raster_P(cache, Tp):
    if "_ras" not in cache:
        _nearest_idx(cache, Tp, Tp[:1], 0.0, np.zeros(2))
    return cache["_ras"]


def match_whole(o, T, umax, alpha, wmax=W_TURN, top=5):
    """(user, 2026-11-15) the whole outline matched in parallel with the edges, to set the tone: this piece's whole
    outline (points o['P'][ok]) against each then outline of its colour, from any start, the points paired by their
    share of the outline's length (the two outlines may differ in length: a part hidden or revealed). Closed-form rigid
    alignment per start (all starts at once), then robust point-to-line refinement of the best `top` starts: points
    whose normal residual is beyond chi2(alpha, 1) are left out (hidden, deformed: not this motion's) and the motion
    solved again. Ranked by the points explained. -> list of dict(R angle w, t, explained (bool per ok point), n_in,
    chi, then piece)"""
    lev = _chi2(alpha, 3)
    lim1 = _chi2(alpha, 1)
    ok = o["ok"]
    Pn, Nn, Vn = o["P"][ok], o["N"][ok], o["var"][ok] + 2 * SYS_R8 ** 2
    K = len(Pn)
    if K < 6:
        return []
    cen = Pn.mean(0)
    rad = np.linalg.norm(Pn - cen, axis=1).max()
    out = []
    W = 1.0 / Vn
    # (user, 2026-11-16, speed) every then outline's starts scored first; the best `top` over all of them refined
    # (R8_TOPALL=1), not the best `top` of each outline (most of those were dropped: KMAX kept)
    plan = []
    for qt, tt in T.items():
        if np.linalg.norm(tt["cen"] - cen) > umax + rad + tt["rad"]:
            continue
        d = o["mu"] - tt["mu"]
        if d @ np.linalg.solve(o["C"] + tt["C"], d) > lev:
            continue
        Tp = tt["P"]
        L = len(Tp)
        if L < 6:
            continue
        if not NB:
            ss = np.arange(L)
            idx = (ss[:, None] + np.round(np.arange(K) * L / K).astype(int)[None]) % L
            B = Tp[idx]
        if NB:
            import r8_nb
            ang, t, nin = r8_nb.score_starts(np.ascontiguousarray(Tp, float), np.ascontiguousarray(Pn, float), np.ascontiguousarray(Nn, float), np.ascontiguousarray(W, float), float(lim1))
        else:
            ang, t = _kabsch_batch(B, np.broadcast_to(Pn, B.shape))
            cs, sn = np.cos(ang), np.sin(ang)
            RB = np.stack([cs[:, None] * B[..., 0] - sn[:, None] * B[..., 1], sn[:, None] * B[..., 0] + cs[:, None] * B[..., 1]], -1) + t[:, None]
            r = ((Pn[None] - RB) * Nn[None]).sum(-1)
            nin = ((r ** 2 * W[None]) <= lim1).sum(1)
        okm = (np.abs(ang) <= wmax + 0.2)
        gs = [g for g in np.argsort(-np.where(okm, nin, -1))[:top] if okm[g]]
        plan.append([qt, tt, Tp, ang, t, gs, nin])
    if TOPALL and plan:
        allc = sorted(((int(pl[6][g]), i, g) for i, pl in enumerate(plan) for g in pl[5]), key=lambda c: -c[0])[:top]
        keep = {}
        for _, i, g in allc:
            keep.setdefault(i, []).append(g)
        plan = [pl[:5] + [keep[i], pl[6]] for i, pl in enumerate(plan) if i in keep]
    for qt, tt, Tp, ang, t, gs, nin in plan:
        if NB and gs:
            import r8_nb
            lo_, lbl_, lut_ = _raster_P(tt, Tp)
            if "_img" not in tt:
                tt["_img"] = (lut_[lbl_].astype(np.int64).ravel(), np.asarray(lo_, float), np.array(lbl_.shape, np.int64))
            im_, lof_, sh_ = tt["_img"]
            A_, T_ = r8_nb.icp(np.ascontiguousarray(Tp, float), im_, lof_, sh_, np.ascontiguousarray(Pn, float), np.ascontiguousarray(Nn, float), np.ascontiguousarray(W, float), float(lim1),
                               np.array([float(ang[g]) for g in gs]), np.array([t[g] for g in gs], float).reshape(-1, 2), 8)
            res_ = [(float(A_[k_]), T_[k_].copy()) for k_ in range(len(gs))]
        elif R8_BATCH and gs:
            # (2026-11-16, speed, exact) the chosen starts refined in lockstep, each as below
            A_ = np.array([float(ang[g]) for g in gs]); T_ = np.array([t[g].copy() for g in gs])
            lo_, lbl_, lut_ = _raster_P(tt, Tp)
            act = np.ones(len(gs), bool)
            for _ in range(8):
                ia = np.flatnonzero(act)
                if not len(ia):
                    break
                c_, s_ = np.cos(A_[ia]), np.sin(A_[ia])
                Rb = np.stack([np.stack([c_, -s_], -1), np.stack([s_, c_], -1)], -2)
                Pb = np.einsum("ski,sij->skj", Pn[None] - T_[ia][:, None], Rb)
                ij = np.round(Pb - lo_).astype(int)
                ij[..., 0] = np.clip(ij[..., 0], 0, lbl_.shape[1] - 1); ij[..., 1] = np.clip(ij[..., 1], 0, lbl_.shape[0] - 1)
                JN = lut_[lbl_[ij[..., 1], ij[..., 0]]]
                c_, s_ = np.cos(A_[ia]), np.sin(A_[ia])
                q = np.einsum("skj,sij->ski", Tp[JN], Rb) + T_[ia][:, None]
                rr = ((Pn[None] - q) * Nn[None]).sum(-1)
                inl = rr ** 2 * W[None] <= lim1
                few = inl.sum(1) < 6
                act[ia[few]] = False
                ib = ia[~few]
                if not len(ib):
                    continue
                c0, dx = _gn_step_batch(Nn, W, q[~few], rr[~few], inl[~few])
                A_[ib], T_[ib] = _apply_step(A_[ib], T_[ib], c0, dx)
                act[ib[np.abs(dx).max(1) < 1e-3]] = False
            res_ = [(float(A_[k_]), T_[k_].copy()) for k_ in range(len(gs))]
        else:
            res_ = None
        for k_, g in enumerate(gs):
            if res_ is not None:
                a_, t_ = res_[k_]
            else:
                a_, t_ = float(ang[g]), t[g].copy()
                for _ in range(8):
                    # nearest then point for each now point (2026-11-16, speed: lookup raster, as explain_ordered)
                    jn = _nearest_idx(tt, Tp, Pn, a_, t_)
                    q = Tp[jn] @ np.array([[np.cos(a_), np.sin(a_)], [-np.sin(a_), np.cos(a_)]]) + t_
                    rr = ((Pn - q) * Nn).sum(1)
                    inl = rr ** 2 * W <= lim1
                    if inl.sum() < 6:
                        break
                    c0 = q[inl].mean(0)
                    rot = Nn[:, 0] * -(q[:, 1] - c0[1]) + Nn[:, 1] * (q[:, 0] - c0[0])
                    J = np.stack([Nn[:, 0], Nn[:, 1], rot], 1)[inl] * np.sqrt(W[inl])[:, None]
                    dx = np.linalg.lstsq(J, rr[inl] * np.sqrt(W[inl]), rcond=None)[0]
                    cd, sd = np.cos(dx[2]), np.sin(dx[2])
                    t_ = np.array([cd * t_[0] - sd * t_[1], sd * t_[0] + cd * t_[1]]) - np.array([cd * c0[0] - sd * c0[1], sd * c0[0] + cd * c0[1]]) + c0 + dx[:2]
                    a_ += dx[2]
                    if np.abs(dx).max() < 1e-3:
                        break
            Q = Tp @ np.array([[np.cos(a_), np.sin(a_)], [-np.sin(a_), np.cos(a_)]]) + t_
            jn = _nearest_idx(tt, Tp, Pn, a_, t_)
            rr = ((Pn - Q[jn]) * Nn).sum(1)
            inl = rr ** 2 * W <= lim1
            shift = (np.array([[np.cos(a_), -np.sin(a_)], [np.sin(a_), np.cos(a_)]]) @ cen + t_) - cen
            if abs(a_) > wmax or np.linalg.norm(shift) > umax or inl.sum() < 6:
                continue
            if any(abs(a_ - m["w"]) * rad < ESEP and np.linalg.norm(shift - m["v"]) < ESEP for m in out):
                continue
            out.append(dict(w=a_, t=t_, v=shift, cen=cen, explained=inl, n_in=int(inl.sum()), K=K, chi=float((rr[inl] ** 2 * W[inl]).sum()), then=qt))
    out.sort(key=lambda m: -m["n_in"])
    return out[:KMAX]


def rigid_to_affine(m, c0):
    """A rigid motion (angle w, t: x -> R x + t, then -> now) as the affine displacement now - then about c0, in
    _rows' order (v, M row-major): d(x_now) ~ (I - R^-1)(x_now - c0) + (c0 - R^-1 (c0 - t)) (small-motion form for
    the shifts measured at now points)."""
    w, t = m["w"], m["t"]
    Ri = np.array([[np.cos(w), np.sin(w)], [-np.sin(w), np.cos(w)]])  # R^-1
    v = c0 - Ri @ (c0 - t)
    M = np.eye(2) - Ri
    return np.r_[v, M.ravel()]



# ---- (user, 2026-11-15) the whole outline's consistency decides: every start (the whole-outline matches and each
# edge's matches, as a rigid motion of the whole piece) is judged by how many of the piece's outline points it
# explains against the frame before's outlines of the piece's colour (point to line, within chi2(alpha, 1)), refined
# on the points it explains; the motion explaining most of the outline is the piece's. ----
def _nearest_resid(Pn, Nn, Q):
    jn = np.concatenate([np.argmin(((Pn[i:i + 256, None] - Q[None]) ** 2).sum(-1), 1) for i in range(0, len(Pn), 256)])
    return ((Pn - Q[jn]) * Nn).sum(1), jn


def _apply(w, t, X):
    return X @ np.array([[np.cos(w), np.sin(w)], [-np.sin(w), np.cos(w)]]) + t


def refine_rigid(Pn, Nn, Vn, Tp, w, t, alpha, iters=8):
    """Robust point-to-line refinement of the rigid motion (then -> now) on the points it explains. -> w, t, inliers,
    normal residuals"""
    lim1 = _chi2(alpha, 1)
    W = 1.0 / Vn
    for _ in range(iters):
        Q = _apply(w, t, Tp)
        rr, jn = _nearest_resid(Pn, Nn, Q)
        inl = rr ** 2 * W <= lim1
        if inl.sum() < 6:
            break
        q = Q[jn]
        c0 = q[inl].mean(0)
        rot = Nn[:, 0] * -(q[:, 1] - c0[1]) + Nn[:, 1] * (q[:, 0] - c0[0])
        J = np.stack([Nn[:, 0], Nn[:, 1], rot], 1)[inl] * np.sqrt(W[inl])[:, None]
        dx = np.linalg.lstsq(J, rr[inl] * np.sqrt(W[inl]), rcond=None)[0]
        cd, sd = np.cos(dx[2]), np.sin(dx[2])
        t = np.array([cd * t[0] - sd * t[1], sd * t[0] + cd * t[1]]) - np.array([cd * c0[0] - sd * c0[1], sd * c0[0] + cd * c0[1]]) + c0 + dx[:2]
        w += dx[2]
        if np.abs(dx).max() < 1e-3:
            break
    rr, jn = _nearest_resid(Pn, Nn, _apply(w, t, Tp))
    return w, t, rr ** 2 * W <= lim1, rr


def colour_targets(o, T, umax, alpha):
    """The frame before's outline points of pieces of this piece's colour within reach (this frame's coordinates)."""
    lev = _chi2(alpha, 3)
    P = o["P"][o["ok"]]
    cen = P.mean(0); rad = np.linalg.norm(P - cen, axis=1).max()
    pts = []
    for qt, tt in T.items():
        if np.linalg.norm(tt["cen"] - cen) > umax + rad + tt["rad"]:
            continue
        d = o["mu"] - tt["mu"]
        if d @ np.linalg.solve(o["C"] + tt["C"], d) <= lev:
            pts.append(tt["P"])
    return np.concatenate(pts) if pts else np.zeros((0, 2))


def piece_motion_whole(o, Tp, starts, alpha, umax, wmax=W_TURN, top=8):
    """starts: list of (w, t). Each scored by the outline points it explains, the best `top` refined; the one
    explaining most points kept. -> dict(w, t, inl (over ok points), n_in, K, shift at the middle) or None"""
    ok = o["ok"]
    Pn, Nn, Vn = o["P"][ok], o["N"][ok], o["var"][ok] + 2 * SYS_R8 ** 2
    if len(Pn) < 6 or len(Tp) < 6 or not starts:
        return None
    lim1 = _chi2(alpha, 1)
    W = 1.0 / Vn
    sc = []
    for w, t in starts:
        rr, _ = _nearest_resid(Pn, Nn, _apply(w, t, Tp))
        sc.append(int((rr ** 2 * W <= lim1).sum()))
    best = None
    cen = Pn.mean(0)
    for i in np.argsort(sc)[::-1][:top]:
        w, t, inl, rr = refine_rigid(Pn, Nn, Vn, Tp, float(starts[i][0]), np.array(starts[i][1], float), alpha)
        shift = (np.array([[np.cos(w), -np.sin(w)], [np.sin(w), np.cos(w)]]) @ cen + t) - cen
        if abs(w) > wmax or np.linalg.norm(shift) > umax:
            continue
        if best is None or inl.sum() > best["n_in"]:
            best = dict(w=w, t=t, inl=inl, n_in=int(inl.sum()), K=len(Pn), v=shift, cen=cen, rr=rr)
    return best


def explained_by(o, sel, Tp, w, t, alpha):
    """Of the piece o's ok points `sel` (bool over all points), which a rigid motion explains against targets Tp."""
    ok = o["ok"] & sel
    if not ok.any() or len(Tp) == 0:
        return np.zeros(0, bool)
    rr, _ = _nearest_resid(o["P"][ok], o["N"][ok], _apply(w, t, Tp))
    return rr ** 2 / (o["var"][ok] + 2 * SYS_R8 ** 2) <= _chi2(alpha, 1)


def order_whole(lab, On, T, edges, whole, alpha, umax, min_area=30):
    """Each piece's motion (piece_motion_whole, starts: its whole-outline matches and its edges' matches); pairs: A's
    points facing B and B's facing A (the shared boundary) against A's motion with A's colour targets and against
    B's motion with B's colour targets: the boundary moves with the one in front (unexplained within chance by A's
    and beyond chance by B's -> A in front; binomial(n, alpha) as before). -> (motions, pairs)"""
    M, TG = {}, {}
    for q, o in On.items():
        Tp = colour_targets(o, T, umax, alpha)
        TG[q] = Tp
        starts = [(m["w"], m["t"]) for m in whole.get(q, [])]
        starts += [(m["w"], m["t"]) for e in edges if e["q"] == q for m in e["m"]]
        M[q] = piece_motion_whole(o, Tp, starts, alpha, umax)
    pairs = []
    for A, B in adjacent_pairs(lab, min_area):
        d = dict(a=A, b=B, front=None, why="", kA=0, kB=0, n=0, pts=np.zeros((0, 2)))
        pairs.append(d)
        if A not in On or B not in On:
            d["why"] = "no outline"; continue
        fa = On[A]["nb"] == B
        fb = On[B]["nb"] == A
        d["pts"] = np.concatenate([On[A]["P"][fa & On[A]["ok"]], On[B]["P"][fb & On[B]["ok"]]])
        n = len(d["pts"]); d["n"] = n
        if n < 2:
            d["why"] = "shared edge not seen"; continue
        if M.get(A) is None or M.get(B) is None:
            d["why"] = "a motion unknown"; continue
        # each side's shared points against each motion, with that motion's piece's colour targets
        eA = np.r_[explained_by(On[A], fa, TG[A], M[A]["w"], M[A]["t"], alpha), explained_by(On[B], fb, TG[A], M[A]["w"], M[A]["t"], alpha)]
        eB = np.r_[explained_by(On[A], fa, TG[B], M[B]["w"], M[B]["t"], alpha), explained_by(On[B], fb, TG[B], M[B]["w"], M[B]["t"], alpha)]
        uA, uB = int((~eA).sum()), int((~eB).sum())
        d["kA"], d["kB"] = uA, uB
        okA = _binom_tail(uA, n, alpha) > alpha
        okB = _binom_tail(uB, n, alpha) > alpha
        if okA and not okB:
            d["front"] = A
        elif okB and not okA:
            d["front"] = B
        else:
            d["why"] = ("each moves with itself" if okA and okB else "neither moves with itself") + f" ({uA}/{len(eA)}, {uB}/{len(eB)} unexplained)"
    return M, pairs


# ---- (user, 2026-11-15) what counts as "explained", corrected:
#  1. in order along ONE outline: consecutive points of this frame's outline match consecutive, forward points of one
#     of the frame before's outlines (runs of at least MIN_RUN px); no point picks its own nearest boundary;
#  2. the boundary passes there: the shortest distance from the point to the frame before's outline (the polyline
#     of its points) within the noise at ALPHA;
#  3. same direction: the frame before's normal there, turned by the motion's turn, agrees with this point's normal
#     within their noise (the chain's turn quantization QUANT_SD as its floor) at ALPHA; the inside of the frame
#     before's boundary is the piece's colour (the targets are outlines of pieces of its colour) and its outside
#     differs (a boundary point exists only where the colour leaves the piece's: frame_outlines);
#  4. unique: the best motion must explain beyond chance more than the best clearly different one. ----
def then_targets(o, Ot, H, umax, alpha, memo=None):
    """The frame before's outlines of pieces of this piece's colour within reach, in this frame's coordinates, each
    with its normals (re-estimated on the carried points, outward as before) and variances."""
    lev = _chi2(alpha, 3)
    P = o["P"][o["ok"]]
    if not len(P):
        return []  # no usable outline point: nothing to match (unknown)
    cen = P.mean(0); rad = np.linalg.norm(P - cen, axis=1).max()
    out = []
    for qt, ot in Ot.items():
        d = o["mu"] - ot["mu"]
        if d @ np.linalg.solve(o["C"] + ot["C"], d) > lev:
            continue
        Pm = ot["P"]
        w = H[2, 0] * Pm[:, 0] + H[2, 1] * Pm[:, 1] + H[2, 2]
        Pt = np.stack([(H[0, 0] * Pm[:, 0] + H[0, 1] * Pm[:, 1] + H[0, 2]) / w, (H[1, 0] * Pm[:, 0] + H[1, 1] * Pm[:, 1] + H[1, 2]) / w], 1)
        c = Pt.mean(0)
        if np.linalg.norm(c - cen) > umax + rad + np.linalg.norm(Pt - c, axis=1).max():
            continue
        k = ot["ok"]
        if k.sum() < 4:
            continue
        if memo is not None and qt in memo:
            # (2026-11-16, speed, exact) the same then outline for every piece of the frame: carried once, its lookup
            # raster (explain_ordered) built once
            out.append(memo[qt])
            continue
        # normals carried by H's local linear part: a point 1 px along the boundary carried with it
        Tg0 = np.stack([-ot["N"][:, 1], ot["N"][:, 0]], 1)
        Pm2 = Pm + Tg0
        w2 = H[2, 0] * Pm2[:, 0] + H[2, 1] * Pm2[:, 1] + H[2, 2]
        Pt2 = np.stack([(H[0, 0] * Pm2[:, 0] + H[0, 1] * Pm2[:, 1] + H[0, 2]) / w2, (H[1, 0] * Pm2[:, 0] + H[1, 1] * Pm2[:, 1] + H[1, 2]) / w2], 1)
        tv = Pt2 - Pt
        Nt = np.stack([tv[:, 1], -tv[:, 0]], 1) / np.maximum(np.linalg.norm(tv, axis=1, keepdims=True), 1e-9)
        Nt = np.where(((Nt * ot["N"]).sum(1) < 0)[:, None], -Nt, Nt)
        Pt, Nt, Vt = Pt[k], Nt[k], ot["var"][k]
        out.append(dict(q=qt, P=Pt, N=Nt, var=Vt + 2 * SYS_R8 ** 2, a=ot["a"][k], tex=ot["tex"][k]))
        if memo is not None:
            memo[qt] = out[-1]
    return out


def explain_ordered(Pn, Nn, Vn, targets, w, t, alpha, stride=2, col=None):
    """Which of the ordered, closed run of points Pn (normals Nn, variances Vn) a rigid motion (then -> now: x -> R x +
    t) explains against the targets, by 1-3 above. -> explained (bool), foot (matched point on the then outline,
    this frame's coordinates, carried), signed residual along this point's normal"""
    lim1 = _chi2(alpha, 1)
    K = len(Pn)
    best = np.full(K, np.inf); tid = np.full(K, -1); pos = np.zeros(K); foot = np.zeros((K, 2)); passed = np.zeros(K, bool)
    Rm = np.array([[np.cos(w), -np.sin(w)], [np.sin(w), np.cos(w)]])
    plo, phi, vmax = Pn.min(0), Pn.max(0), float(Vn.max()) if K else 0.0
    for ti, tg in enumerate(targets):
        Q = tg["P"] @ Rm.T + t
        # (2026-11-16, speed, exact) no point can pass the distance test against a target whose carried points all lie
        # farther than the test's widest reach from this outline's box
        reach = np.sqrt(lim1 * (vmax + float(tg["var"].max())))
        if (Q.min(0) > phi + reach).any() or (Q.max(0) < plo - reach).any():
            continue
        NQ = tg["N"] @ Rm.T
        L = len(Q)
        if NEAR_RASTER:
            # (2026-11-15, speed) nearest target point by lookup: this frame's points carried back by the motion's
            # inverse into the target's own coordinates; a raster of the target's points, each pixel labelled with
            # its nearest point (distance transform with labels), built once per target
            if "_ras" not in tg:
                lo = np.floor(tg["P"].min(0)).astype(int) - 2
                hi = np.ceil(tg["P"].max(0)).astype(int) + 3
                img = np.ones((hi[1] - lo[1], hi[0] - lo[0]), np.uint8)
                ij = np.round(tg["P"] - lo).astype(int)
                img[ij[:, 1], ij[:, 0]] = 0
                _, lbl = cv2.distanceTransformWithLabels(img, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
                lut = np.zeros(lbl.max() + 1, int)
                lut[lbl[ij[:, 1], ij[:, 0]]] = np.arange(L)
                tg["_ras"] = (lo, lbl, lut)
            lo, lbl, lut = tg["_ras"]
            Pb = (Pn - t) @ Rm  # R^T (p - t)
            ij = np.round(Pb - lo).astype(int)
            ij[:, 0] = np.clip(ij[:, 0], 0, lbl.shape[1] - 1); ij[:, 1] = np.clip(ij[:, 1], 0, lbl.shape[0] - 1)
            j = lut[lbl[ij[:, 1], ij[:, 0]]]
        else:
            j = np.concatenate([np.argmin(((Pn[i:i + 256, None] - Q[None]) ** 2).sum(-1), 1) for i in range(0, K, 256)])
        # shortest distance to the two segments at the nearest vertex
        dbest = np.full(K, np.inf); fbest = np.zeros((K, 2)); pbest = np.zeros(K)
        for dj in (-1, 0):
            a = Q[(j + dj) % L]; b = Q[(j + dj + 1) % L]
            ab = b - a
            s = np.clip(((Pn - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-12), 0, 1)
            fp = a + s[:, None] * ab
            dd = np.linalg.norm(Pn - fp, axis=1)
            better = dd < dbest
            dbest = np.where(better, dd, dbest); fbest[better] = fp[better]; pbest = np.where(better, (j + dj) % L + s, pbest)
        vt = tg["var"][j]
        okd = dbest ** 2 <= lim1 * (Vn + vt)
        cosang = np.clip((Nn * NQ[j]).sum(1), -1, 1)
        dth = np.arccos(cosang)
        sth2 = 2 * (Vn + vt) / (MIN_RUN ** 2) + 2 * QUANT_SD ** 2  # each normal: chord of MIN_RUN px; the chain's floor
        okt = dth ** 2 <= lim1 * sth2
        ok = okd & okt
        if col is not None:
            # (user, 2026-11-15) the inside colour there matches this point's own inside colour (not merely the
            # piece's colour range): each a 3 px mean (noise unit/3 per channel each) plus both local spreads; the
            # light unchanged, or changed as round the piece (gain: the still majority within 15 px)
            An, Tn, unit_, gains = col
            sv = Tn + tg["tex"][j] + 2 * unit_ / 3
            okc = np.zeros(K, bool)
            for g_ in gains:
                okc |= ((An - g_ * tg["a"][j]) ** 2).sum(1) / sv <= _chi2(alpha, 3)
            ok &= okc
        take = ok & (dbest < best)
        best[take] = dbest[take]; tid[take] = ti; pos[take] = pbest[take]; foot[take] = fbest[take]; passed |= ok
    # 1: in order along one outline: link i -> i+1 when both on the same outline and the position moves forward a
    # little (one step here ~ stride px there: 0 to 3 steps, half a step back for noise)
    # (2026-11-16, speed) vectorized, same rule
    tid2 = np.roll(tid, -1)
    same = (tid >= 0) & (tid == tid2)
    Ls = np.array([len(tg["P"]) for tg in targets] + [1], float)[np.where(tid >= 0, tid, len(targets))]
    adv = np.mod(np.roll(pos, -1) - pos, Ls)
    adv = np.where(adv > Ls / 2, adv - Ls, adv)
    link = same & (adv >= -0.5) & (adv <= 3.0)
    expl = np.zeros(K, bool)
    minpts = max(int(np.ceil(MIN_RUN / stride)), 2)
    # runs of linked points
    if link.all():
        expl[:] = tid >= 0
    else:
        start = int(np.flatnonzero(~link)[0]) + 1
        i = 0
        while i < K:
            s0 = (start + i) % K
            n = 1
            while n < K and link[(s0 + n - 1) % K]:
                n += 1
            if n >= minpts:
                expl[(s0 + np.arange(n)) % K] = True
            i += n
    expl &= tid >= 0
    r = ((Pn - foot) * Nn).sum(1)
    return expl, foot, r


def refine_rigid2(Pn, Nn, Vn, targets, w, t, alpha, iters=8, col=None):
    """Refinement on the explained points (explain_ordered), point to line along this point's normal."""
    W = 1.0 / Vn
    for _ in range(iters):
        ex, q, rr = explain_ordered(Pn, Nn, Vn, targets, w, t, alpha, col=col)
        if ex.sum() < 6:
            break
        c0 = q[ex].mean(0)
        rot = Nn[:, 0] * -(q[:, 1] - c0[1]) + Nn[:, 1] * (q[:, 0] - c0[0])
        J = np.stack([Nn[:, 0], Nn[:, 1], rot], 1)[ex] * np.sqrt(W[ex])[:, None]
        dx = np.linalg.lstsq(J, rr[ex] * np.sqrt(W[ex]), rcond=None)[0]
        cd, sd = np.cos(dx[2]), np.sin(dx[2])
        t = np.array([cd * t[0] - sd * t[1], sd * t[0] + cd * t[1]]) - np.array([cd * c0[0] - sd * c0[1], sd * c0[0] + cd * c0[1]]) + c0 + dx[:2]
        w += dx[2]
        if np.abs(dx).max() < 1e-3:
            break
    ex, q, rr = explain_ordered(Pn, Nn, Vn, targets, w, t, alpha, col=col)
    return w, t, ex


def _col(o, ok, gain):
    return (o["a"][ok], o["tex"][ok], o["unit"], [np.ones(3)] + ([np.asarray(gain, float)] if gain is not None else []))


def piece_motion_whole2(o, targets, starts, alpha, umax, wmax=W_TURN, top=8, gain=None):
    """starts (w, t); each scored by explain_ordered, the best `top` refined; the best kept only if unique: against
    the best clearly different one (shift at the middle 2 px apart, or the turn moving the farthest point 2 px),
    the points one explains and the other does not, split beyond chance at alpha (sign test). -> dict (with
    'unique', 'second') or None"""
    ok = o["ok"]
    Pn, Nn, Vn = o["P"][ok], o["N"][ok], o["var"][ok] + 2 * SYS_R8 ** 2
    if len(Pn) < 6 or not targets or not starts:
        return None
    col = _col(o, ok, gain)
    sc = [int(explain_ordered(Pn, Nn, Vn, targets, float(w), np.asarray(t, float), alpha, col=col)[0].sum()) for w, t in starts]
    cen = Pn.mean(0); rad = max(np.linalg.norm(Pn - cen, axis=1).max(), 1.0)
    res = []
    for i in np.argsort(sc)[::-1][:top]:
        w, t, ex = refine_rigid2(Pn, Nn, Vn, targets, float(starts[i][0]), np.array(starts[i][1], float), alpha, col=col)
        shift = (np.array([[np.cos(w), -np.sin(w)], [np.sin(w), np.cos(w)]]) @ cen + t) - cen
        if abs(w) > wmax or np.linalg.norm(shift) > umax:
            continue
        res.append(dict(w=w, t=t, inl=ex, n_in=int(ex.sum()), K=len(Pn), v=shift, cen=cen))
    if not res:
        return None
    res.sort(key=lambda m: -m["n_in"])
    best = res[0]
    other = [m for m in res[1:] if np.linalg.norm(m["v"] - best["v"]) >= ESEP or abs(m["w"] - best["w"]) * rad >= ESEP]
    best["unique"], best["second"] = True, None
    if other:
        sec = other[0]
        k1 = int((best["inl"] & ~sec["inl"]).sum()); k2 = int((sec["inl"] & ~best["inl"]).sum())
        best["second"] = dict(v=sec["v"], w=sec["w"], n_in=sec["n_in"], k1=k1, k2=k2)
        best["unique"] = k1 > k2 and _binom_two_sided(k1, k2) <= alpha
    if best["n_in"] < 6:
        best["unique"] = False
    return best


def explained_by2(o, sel, targets, m, alpha, flip=False, gain=None):
    """Of the piece's ok points `sel`, which the motion m explains (explain_ordered over the selected points as one
    run, in the outline's order). flip: the points are the neighbour's side of the shared boundary, tested against
    this piece's outlines: their normals point into this piece, so turned round, and the run reversed (this piece's
    outline runs the other way along the shared boundary)."""
    ok = o["ok"] & sel
    if not ok.any() or not targets:
        return np.zeros(int(ok.sum()), bool)
    P, N, V = o["P"][ok], o["N"][ok], o["var"][ok] + 2 * SYS_R8 ** 2
    col = _col(o, ok, gain)
    if flip:
        P, N, V = P[::-1], -N[::-1], V[::-1]
        col = (col[0][::-1], col[1][::-1], col[2], col[3])
    ex, _, _ = explain_ordered(P, N, V, targets, m["w"], m["t"], alpha, col=col)
    return ex[::-1] if flip else ex


def order_whole2(lab, On, Ot, H, edges, whole, alpha, umax, min_area=30, gains=None):
    """As order_whole with explain_ordered and the uniqueness test (a motion not unique is not used). gains: {piece:
    the light's change round it (piece_gain)}."""
    gains = gains or {}
    M, TG = {}, {}
    for q, o in On.items():
        TG[q] = then_targets(o, Ot, H, umax, alpha)
        starts = [(m["w"], m["t"]) for m in whole.get(q, [])]
        starts += [(m["w"], m["t"]) for e in edges if e["q"] == q for m in e["m"]]
        M[q] = piece_motion_whole2(o, TG[q], starts, alpha, umax, gain=gains.get(q))
    use = {q: m for q, m in M.items() if m is not None and m["unique"]}
    pairs = []
    for A, B in adjacent_pairs(lab, min_area):
        d = dict(a=A, b=B, front=None, why="", kA=0, kB=0, n=0, pts=np.zeros((0, 2)))
        pairs.append(d)
        if A not in On or B not in On:
            d["why"] = "no outline"; continue
        fa = On[A]["nb"] == B
        fb = On[B]["nb"] == A
        d["pts"] = np.concatenate([On[A]["P"][fa & On[A]["ok"]], On[B]["P"][fb & On[B]["ok"]]])
        n = len(d["pts"]); d["n"] = n
        if n < 2:
            d["why"] = "shared edge not seen"; continue
        if A not in use or B not in use:
            d["why"] = "a motion unknown or not unique"; continue
        # the shared boundary under each piece's motion: A's points against A's colour targets, B's points against
        # B's, each side's points tested on its own outline's order (explain_ordered runs over the whole outline)
        # (2026-11-15) each side's OWN boundary points under its own motion: the side in front owns the boundary and
        # its points there move with it; the side behind ends where the front one covers it, so its points there move
        # with the front one, not with itself. (The two sides' boundary points lie 1-2 px apart across the blurred
        # step: one side's points cannot be tested on the other's outline.)
        eA = explained_by2(On[A], fa, TG[A], use[A], alpha, gain=gains.get(A))
        eB = explained_by2(On[B], fb, TG[B], use[B], alpha, gain=gains.get(B))
        uA, uB = int((~eA).sum()), int((~eB).sum())
        d["kA"], d["kB"] = uA, uB
        okA = len(eA) > 0 and _binom_tail(uA, len(eA), alpha) > alpha
        okB = len(eB) > 0 and _binom_tail(uB, len(eB), alpha) > alpha
        if okA and not okB:
            d["front"] = A
        elif okB and not okA:
            d["front"] = B
        else:
            d["why"] = ("each moves with itself" if okA and okB else "neither moves with itself") + f" ({uA}/{len(eA)}, {uB}/{len(eB)} unexplained)"
    return M, pairs



def merge_unmatched_lines(lab, img, unit, On, Ot, H, M, alpha, umax, gains=None, min_area=30):
    """(user, 2026-11-15) a dividing line between two pieces that the frame before does not have is light and shade
    (the line across a head between its lit and its dark half), not an object's edge: the two pieces become one.
    For neighbouring pieces A, B of one colour (means within chi2(alpha, 3) of their summed covariances): the
    merged piece's outline and its motion (starts: its whole-outline matches and A's and B's motions). The line goes
    when (1) that motion is unique (the merged outline moves as one), and (2) the dividing line (A's points facing B,
    B's facing A, in its frame's coordinates) is not explained by it beyond chance (binomial(n, alpha)). A piece
    without a motion start keeps its line (unknown is not evidence). An occluding edge has its counterpart under
    the front piece's motion, and the two pieces then move differently: it stays.
    -> (new labels, list of merges (A, B, why))"""
    gains = gains or {}
    lev = _chi2(alpha, 3)
    lab = lab.copy()
    merges = []
    for A, B in adjacent_pairs(lab, min_area):
        if A not in On or B not in On or (lab == A).sum() == 0 or (lab == B).sum() == 0:
            continue
        d = On[A]["mu"] - On[B]["mu"]
        if d @ np.linalg.solve(On[A]["C"] + On[B]["C"], d) > lev:
            continue
        lab2 = lab.copy(); lab2[lab2 == B] = A
        O2 = frame_outlines(lab2, img, unit, alpha, only=[A]).get(A)
        if O2 is None:
            continue
        T = _then_outlines(Ot, H)
        tg = then_targets(O2, Ot, H, umax, alpha)
        starts = [(m["w"], m["t"]) for m in match_whole(O2, T, umax, alpha)]
        starts += [(M[q]["w"], M[q]["t"]) for q in (A, B) if M.get(q) is not None]
        if not starts:
            continue
        g = gains.get(A)
        m = piece_motion_whole2(O2, tg, starts, alpha, umax, gain=g)
        if m is None or not m["unique"]:
            merges.append((A, B, "kept: the merged outline's motion not unique"))
            continue
        fa, fb = On[A]["nb"] == B, On[B]["nb"] == A
        e = np.r_[explained_by2(On[A], fa, tg, m, alpha, gain=g), explained_by2(On[B], fb, tg, m, alpha, gain=g)]
        if len(e) < 2:
            continue
        u = int((~e).sum())
        if _binom_tail(u, len(e), alpha) <= alpha:
            lab = lab2
            merges.append((A, B, f"merged: the line not in the frame before ({u}/{len(e)} unexplained), merged outline {m['n_in']}/{m['K']} unique"))
        else:
            merges.append((A, B, f"kept: the line is in the frame before ({u}/{len(e)} unexplained)"))
    return lab, merges


# ---- (user, 2026-11-15) a piece's outline in parts, each with its own motion: the motion explaining most of the
# outline first; then, among the points still unexplained, the next; and so on. Each part's motion must be unique
# on its own stretch (against the best clearly different motion, counted on that stretch's points: a motion that
# slides along the same edges explains the same points and fails; another part's motion explains other points and
# does not compete there). A part whose motion is the neighbour's across it (the neighbour's motion explains it)
# is the neighbour's edge: the neighbour covers this piece there. ----
def chance_share(o, targets, alpha, umax, wmax=W_TURN, gain=None, nr=30, seed=0):
    """The share of this outline a motion drawn evenly over the searched range explains by chance (mean over nr
    draws). -> list of shares (one per draw)"""
    ok = o["ok"]
    Pn, Nn, Vn = o["P"][ok], o["N"][ok], o["var"][ok] + 2 * SYS_R8 ** 2
    if len(Pn) < 6 or not targets:
        return []
    col = _col(o, ok, gain)
    cen = Pn.mean(0)
    rng = np.random.default_rng(seed)
    out = []
    mot = []
    for _ in range(nr):
        ang = rng.uniform(-wmax, wmax)
        r_ = umax * np.sqrt(rng.uniform()); th_ = rng.uniform(0, 2 * np.pi)
        v_ = np.array([r_ * np.cos(th_), r_ * np.sin(th_)])
        Rr = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
        if R8_BATCH:
            mot.append((ang, cen + v_ - Rr @ cen))
        else:
            out.append(float(explain_ordered(Pn, Nn, Vn, targets, ang, cen + v_ - Rr @ cen, alpha, col=col)[0].mean()))
    if R8_BATCH and mot:
        ex = explain_ordered_batch(Pn, Nn, Vn, targets, [m[0] for m in mot], [m[1] for m in mot], alpha, col=col)[0]
        out = [float(e.mean()) for e in ex]
    return out


def piece_parts(o, targets, starts, alpha, umax, wmax=W_TURN, gain=None, top=12, pch=None):
    ok = o["ok"]
    Pn, Nn, Vn = o["P"][ok], o["N"][ok], o["var"][ok] + 2 * SYS_R8 ** 2
    K = len(Pn)
    if K < 6 or not targets or not starts:
        return []
    col = _col(o, ok, gain)
    if R8_BATCH:
        sc = [int(e.sum()) for e in explain_ordered_batch(Pn, Nn, Vn, targets, [float(w) for w, _ in starts], [np.asarray(t, float) for _, t in starts], alpha, col=col)[0]]
    else:
        sc = [int(explain_ordered(Pn, Nn, Vn, targets, float(w), np.asarray(t, float), alpha, col=col)[0].sum()) for w, t in starts]
    cen = Pn.mean(0); rad = max(np.linalg.norm(Pn - cen, axis=1).max(), 1.0)
    cands = []
    sel = list(np.argsort(sc)[::-1][:top])
    if R8_BATCH:
        bw, bt, bex = refine_rigid2_batch(Pn, Nn, Vn, targets, [float(starts[i][0]) for i in sel], [np.array(starts[i][1], float) for i in sel], alpha, col=col)
    for k_, i in enumerate(sel):
        if R8_BATCH:
            w, t, ex = float(bw[k_]), bt[k_].copy(), bex[k_]
        else:
            w, t, ex = refine_rigid2(Pn, Nn, Vn, targets, float(starts[i][0]), np.array(starts[i][1], float), alpha, col=col)
        shift = (np.array([[np.cos(w), -np.sin(w)], [np.sin(w), np.cos(w)]]) @ cen + t) - cen
        if abs(w) > wmax or np.linalg.norm(shift) > umax or ex.sum() < 2:
            continue
        if any(np.linalg.norm(shift - c["v"]) < 0.5 and abs(w - c["w"]) * rad < 0.5 for c in cands):
            continue
        cands.append(dict(w=w, t=t, ex=ex, v=shift))
    # (2026-11-15) chance: how much of this outline a motion explains by chance here (the frame before's boundaries
    # near it, their directions and colours): the mean share explained by motions drawn evenly over the searched
    # range (shift within umax, turn within wmax; a fixed draw), points independent per B_CORR_R8 px
    NR = 30
    if pch is None:
        shares = chance_share(o, targets, alpha, umax, wmax, gain, nr=NR)
        pch = float(np.clip(np.mean(shares) if shares else 1.0, 1.0 / (NR * K), 1.0))
    else:
        # (2026-11-16, speed) the frame's chance share, estimated once over all its pieces (pooled draws)
        pch = float(np.clip(pch, 1.0 / (NR * K), 1.0))
    f_ind = 2.0 / B_CORR_R8
    n_tried = max(len(starts), 1)
    free = np.ones(K, bool)
    parts = []
    minpts = max(int(np.ceil(MIN_RUN / 2)), 2)
    while True:
        best = None
        for c in cands:
            k = int((c["ex"] & free).sum())
            if k >= minpts and (best is None or k > best[0]):
                best = (k, c)
        if best is None:
            break
        k, c = best
        seg = c["ex"] & free
        rivals = [r for r in cands if r is not c and (np.linalg.norm(r["v"] - c["v"]) >= ESEP or abs(r["w"] - c["w"]) * rad >= ESEP)]
        uniq, info = True, None
        if rivals:
            r = max(rivals, key=lambda r: int((r["ex"] & seg).sum()))
            # on this part's stretch: the points it explains and the rival does not, against the rival's own there
            # (the rival's points on the same stretch of outline: the part's points and the gaps between them)
            idx = np.flatnonzero(seg)
            span = np.zeros(K, bool)
            span[idx.min(): idx.max() + 1] = True
            k1 = int((seg & ~r["ex"]).sum()); k2 = int((r["ex"] & span & free & ~c["ex"]).sum())
            uniq = k1 > k2 and _binom_two_sided(k1, k2) <= alpha
            info = dict(v=r["v"], w=r["w"], k1=k1, k2=k2)
        # beyond chance: its points (independent samples) against the chance share over the free points
        k_ind = int(np.floor(seg.sum() * f_ind)); n_ind = max(int(np.ceil(free.sum() * f_ind)), 1)
        sup = _binom_tail(k_ind, n_ind, pch)
        real = sup <= alpha / n_tried
        parts.append(dict(w=c["w"], t=c["t"], v=c["v"], pts=seg, n=int(seg.sum()), unique=uniq and real, distinct=uniq, real=real, chance=sup, pch=pch, rival=info))
        free &= ~seg
        if not (uniq and real):
            break  # the rest cannot be told apart, or is chance: no further parts claimed
    return parts


def parts_order(lab, On, Ot, H, edges, whole, alpha, umax, min_area=30, gains=None):
    """Each piece's parts (piece_parts); a part's owner: the piece itself, or the neighbour across it when the
    neighbour's main (unique) motion explains that part's points (then the neighbour covers it there). Pairs (A, B):
    A's points facing B explained by one of A's own parts vs B's own parts (each side's own points), as before."""
    gains = gains or {}
    PT, TG, OK = {}, {}, {}
    for q, o in On.items():
        TG[q] = then_targets(o, Ot, H, umax, alpha)
        starts = [(m["w"], m["t"]) for m in whole.get(q, [])]
        starts += [(m["w"], m["t"]) for e in edges if e["q"] == q for m in e["m"]]
        PT[q] = piece_parts(o, TG[q], starts, alpha, umax, gain=gains.get(q))
        OK[q] = np.flatnonzero(o["ok"])
    main = {q: p[0] for q, p in PT.items() if p and p[0]["unique"]}
    # owner of each part
    for q, parts in PT.items():
        o = On[q]
        nb_ok = o["nb"][o["ok"]]
        for k, pr in enumerate(parts):
            pr["owner"] = q
            if k == 0 or not pr["unique"]:
                continue
            nbs, cnt = np.unique(nb_ok[pr["pts"]], return_counts=True)
            for nb in nbs[np.argsort(-cnt)]:
                if nb <= 0 or nb not in main:
                    continue
                m = main[nb]
                # the neighbour's motion carries this part's points onto this piece's outline before?
                sel = pr["pts"]
                args = (o["P"][o["ok"]][sel], o["N"][o["ok"]][sel], o["var"][o["ok"]][sel] + 2 * SYS_R8 ** 2, TG[q])
                cl = (o["a"][o["ok"]][sel], o["tex"][o["ok"]][sel], o["unit"], _col(o, o["ok"], gains.get(q))[3])
                exn = explain_ordered(*args, m["w"], m["t"], alpha, col=cl)[0]
                exo = explain_ordered(*args, pr["w"], pr["t"], alpha, col=cl)[0]
                # the same motion as the neighbour's: on these points the part's own motion does not beat the
                # neighbour's beyond chance (sign test on the points one explains and the other does not)
                k1 = int((exo & ~exn).sum()); k2 = int((exn & ~exo).sum())
                if exn.sum() > 0 and not (k1 > k2 and _binom_two_sided(k1, k2) <= alpha):
                    pr["owner"] = int(nb)
                    break
    pairs = []
    for A, B in adjacent_pairs(lab, min_area):
        d = dict(a=A, b=B, front=None, why="", kA=0, kB=0, n=0, pts=np.zeros((0, 2)))
        pairs.append(d)
        if A not in On or B not in On:
            d["why"] = "no outline"; continue
        if A not in main or B not in main:
            d["why"] = "a motion unknown or not unique"
            d["pts"] = np.concatenate([On[A]["P"][(On[A]["nb"] == B) & On[A]["ok"]], On[B]["P"][(On[B]["nb"] == A) & On[B]["ok"]]])
            continue
        mA, mB = main[A], main[B]

        def disp(m, P):
            Ri = np.array([[np.cos(m["w"]), np.sin(m["w"])], [-np.sin(m["w"]), np.cos(m["w"])]])
            return P - (P - m["t"]) @ Ri.T  # now - then at P

        res = {}
        for X, Y in ((A, B), (B, A)):
            o = On[X]
            okx = o["ok"]
            face = (o["nb"] == Y)[okx]
            # (2026-11-15) only where the two motions differ across the boundary (their normal shifts differ beyond
            # the point's noise at alpha): where both move it the same way along its normal (a boundary parallel to
            # their relative motion) it cannot tell whose it is
            P_, N_, V_ = o["P"][okx], o["N"][okx], o["var"][okx] + 2 * SYS_R8 ** 2
            dd = ((disp(mA, P_) - disp(mB, P_)) * N_).sum(1)
            info = dd ** 2 > _chi2(alpha, 1) * 2 * V_
            own = np.zeros(len(face), bool); other = np.zeros(len(face), bool)
            for pr in PT.get(X, []):
                if not pr["unique"]:
                    continue
                if pr["owner"] == X:
                    own |= pr["pts"]
                elif pr["owner"] == Y:
                    other |= pr["pts"]
            f_ = face & info
            res[X] = (int((f_ & own).sum()), int((f_ & other).sum()), int(f_.sum()))
        d["pts"] = np.concatenate([On[A]["P"][(On[A]["nb"] == B) & On[A]["ok"]], On[B]["P"][(On[B]["nb"] == A) & On[B]["ok"]]])
        (oa, xa, na), (ob, xb, nb_) = res[A], res[B]
        d["n"] = na + nb_
        d["kA"], d["kB"] = (oa, xa, na), (ob, xb, nb_)
        if na + nb_ == 0:
            d["why"] = "the two motions do not differ across the boundary"; continue
        # evidence for A in front: A's side moves with A (oa), B's side moves with A (xb); for B: ob, xa. Each
        # boundary point is one vote; the side with more beyond chance (sign test at alpha) is in front
        va, vb = oa + xb, ob + xa
        if va + vb == 0:
            d["why"] = f"boundary explained by neither motion ({na}+{nb_} informative points)"; continue
        if _binom_two_sided(va, vb) <= alpha:
            d["front"] = A if va > vb else B
        else:
            d["why"] = f"votes {va} for {A}, {vb} for {B}: within chance"
    return PT, pairs


# ---- (user, 2026-11-15) still with parallax. After the ground's motion H a still point off the ground keeps a
# displacement from the camera's translation at its own depth: its point in the frame before lies on the line of
# the points it would have at every depth along its ray, and on that line only on the side of depths nearer than
# where its ray meets the ground (a thing standing on the floor is in front of the floor behind it), or of any
# finite depth when the ray does not meet the ground. A piece is still when its main motion puts its points in the
# frame before so, within their noise, all but chance (binomial(n, alpha)). Only a unique main motion is tested. ----
def still_by_depth(o, m, K, Rc, tc, nrm, hgt, H, alpha, g0=None, return_depth=False):
    """o: this frame's outline; m: its main part (w, t, pts over ok points); Rc, tc: the camera's motion (then ->
    now: X_now = Rc X_then + tc); nrm, hgt: the ground plane in the frame before's camera (n . X = hgt); H the
    ground's image motion (then -> now). -> (still, n points, n not fitting)"""
    ok = o["ok"]
    P = o["P"][ok][m["pts"]]
    V = o["var"][ok][m["pts"]] + 2 * SYS_R8 ** 2
    if len(P) < 3:
        return False, len(P), len(P)
    Ri = np.array([[np.cos(m["w"]), np.sin(m["w"])], [-np.sin(m["w"]), np.cos(m["w"])]])
    q = (P - m["t"]) @ Ri.T  # where the motion puts them in the frame before (this frame's coordinates, after H)
    Hi = np.linalg.inv(H)
    qh = np.c_[q, np.ones(len(q))] @ Hi.T
    q_raw = qh[:, :2] / qh[:, 2:3]  # the frame before's own pixels
    Ki = np.linalg.inv(K)
    ray = np.c_[P, np.ones(len(P))] @ Ki.T  # z = 1
    RtT = Rc.T
    # depth where the ray meets the ground: n . Rc^T (Z ray - tc) = hgt
    a = (ray @ RtT.T) @ nrm
    b = hgt + (RtT @ tc) @ nrm
    Zf = np.where(a * b > 0, b / np.where(a == 0, 1e-12, a), np.inf)

    def proj(Z):
        X = np.where(np.isfinite(Z)[:, None], Z[:, None] * ray, ray * 1e6) - tc[None]
        Xt = X @ RtT.T
        x = Xt @ K.T
        return x[:, :2] / x[:, 2:3]

    far = proj(Zf)
    near = proj(np.where(np.isfinite(Zf), 0.5 * Zf, 1e3 * np.ones(len(Zf))))
    if g0 is not None:
        # (2026-11-15) the ground as actually seen (its shared motion g0, after H) sets where the ground behind each
        # point was; the sensors' camera motion only gives the direction of the parallax line. Work in the
        # coordinates after H: the ground point behind p then = g0^-1(p); the line's direction: the sensors' far ->
        # near, carried by H
        def toH(x):
            xh = np.c_[x, np.ones(len(x))] @ H.T
            return xh[:, :2] / xh[:, 2:3]
        R0i = np.array([[np.cos(g0["w"]), np.sin(g0["w"])], [-np.sin(g0["w"]), np.cos(g0["w"])]])
        farH = (P - g0["t"]) @ R0i.T
        dvec = toH(near) - toH(far)
        far, q_raw = farH, q
    else:
        dvec = near - far
    L = np.linalg.norm(dvec, axis=1)
    u = dvec / np.maximum(L, 1e-9)[:, None]
    r = q_raw - far
    along = (r * u).sum(1)
    across = r[:, 0] * u[:, 1] - r[:, 1] * u[:, 0]
    lim1 = _chi2(alpha, 1)
    ok_ = (across ** 2 <= lim1 * V) & (along >= -np.sqrt(lim1 * V))
    # no translation (L ~ 0): the line shrinks to a point: the whole residual within the noise
    tiny = L < 1e-6
    ok_ = np.where(tiny, (r ** 2).sum(1) <= lim1 * V, ok_)
    k = int((~ok_).sum())
    still = _binom_tail(k, len(P), alpha) > alpha
    if not return_depth:
        return still, len(P), k
    # (user, 2026-11-15, several frames) the depth this still reading implies: along the line the parallax grows
    # with the inverse depth rho from 1/Z_ground (0 when the ray misses the ground): rho_i = rho_far + along_i /
    # (dParallax/drho); combined over the points that fit, weighted by their noise
    rho_far = np.where(np.isfinite(Zf), 1.0 / np.where(np.isfinite(Zf), Zf, 1.0), 0.0)
    rho_near = np.where(np.isfinite(Zf), 2.0 / np.where(np.isfinite(Zf), Zf, 1.0), 1e-3)
    kk = L / np.maximum(rho_near - rho_far, 1e-12)  # px per unit inverse depth
    use = ok_ & (kk > 1e-9)
    dep = None
    if use.sum() >= 3:
        rho_i = rho_far[use] + np.maximum(along[use], 0) / kk[use]
        w_i = kk[use] ** 2 / V[use]
        rho = float((rho_i * w_i).sum() / w_i.sum())
        dep = dict(rho=rho, sd=float(np.sqrt(B_CORR_R8 / 2 / w_i.sum())), ray=ray[use].mean(0))
    return still, len(P), k, dep


def depth_consistent(dep, prev, Rc, tc, alpha):
    """(user, 2026-11-15) a still reading this frame against the same piece's still reading in the frame before: a
    still thing's depth changes only with the camera's motion. This frame's point (inverse depth rho along the
    piece's mean ray) carried into the frame before's camera (X_then = Rc^T (X_now - tc)) gives the inverse depth it
    must have had there; within chance at alpha of the one read then?"""
    Z = 1.0 / max(dep["rho"], 1e-9)
    X = Z * dep["ray"]
    Xp = Rc.T @ (X - tc)
    rho_pred = 1.0 / max(Xp[2], 1e-9)
    d = rho_pred - prev["rho"]
    return d * d <= _chi2(alpha, 1) * (dep["sd"] ** 2 + prev["sd"] ** 2)


# ---- (2026-11-16, speed) edge_regions.merge_flat, the same result, faster: each boundary cell's band worked out in
# a window round the cell instead of over the whole frame; the line pixels' fill by a 3x3 max/min. edge_regions
# itself is left as it is (v5-v7 use it). ----
def boundary_contrast_fast(lab, soft, unit):
    h, w = lab.shape
    ker = np.ones((3, 3), np.uint8)
    FB, FC = ER.FLAT_BAND, ER.FLAT_CELL
    band = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * FB + 1,) * 2)
    out = {}
    ids = [int(q) for q in np.unique(lab) if q > 0]
    near = {q: cv2.dilate((lab == q).astype(np.uint8), ker, iterations=2) > 0 for q in ids}
    var = unit / 2.0 * ME.CORR_LEN ** 2
    for a in ids:
        ys, xs = np.nonzero(near[a])
        cand = set(int(x) for x in np.unique(lab[ys, xs]) if x > a)
        for b in cand:
            zone = near[a] & near[b]
            zy, zx = np.nonzero(zone)
            if not len(zy):
                continue
            best = None
            cells = (zy // FC) * (w // FC + 1) + zx // FC
            for c in np.unique(cells):
                k = cells == c
                y0, y1 = max(int(zy[k].min()) - FB, 0), min(int(zy[k].max()) + FB + 1, h)
                x0, x1 = max(int(zx[k].min()) - FB, 0), min(int(zx[k].max()) + FB + 1, w)
                cz = np.zeros((y1 - y0, x1 - x0), np.uint8)
                cz[zy[k] - y0, zx[k] - x0] = 1
                reach = cv2.dilate(cz, band, borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
                lw = lab[y0:y1, x0:x1]
                ma, mb = reach & (lw == a), reach & (lw == b)
                na, nb = int(ma.sum()), int(mb.sum())
                if min(na, nb) < ER.MIN_TEST:
                    continue
                sw = soft[y0:y1, x0:x1]
                d = sw[ma].mean(0) - sw[mb].mean(0)
                ch = float((d ** 2).sum() / (var * (1.0 / na + 1.0 / nb)))
                best = ch if best is None else max(best, ch)
            out[(a, b)] = best
    return out


def merge_flat_fast(lab, soft, unit):
    chi = boundary_contrast_fast(lab, soft, unit)
    lim = _chi2(ME.ALPHA, 3)
    edge_pairs = {p for p, c in chi.items() if c is None or c > lim}
    BLEED, MIN_EDGE = 4, 8
    k3 = np.ones((3, 3), np.uint8)
    near = {}

    def nr(q):
        if q not in near:
            near[q] = cv2.dilate((lab == q).astype(np.uint8), k3, iterations=2) > 0
        return near[q]

    for (a, b), c in list(chi.items()):
        if c is None or c > lim:
            continue
        ma, mb = lab == a, lab == b
        sq = a if ma.sum() <= mb.sum() else b
        ms = ma if sq == a else mb
        dt = cv2.distanceTransform(np.pad(ms.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
        if 2 * float(dt.max()) >= 2 * BLEED:
            continue
        contact = nr(a) & nr(b)
        if (contact & (ma | mb | (lab == -1))).sum() / 2.0 >= MIN_EDGE:
            continue
        rest = nr(sq) & ~ms & ~contact
        strong = np.zeros_like(rest)
        for (x, y) in edge_pairs:
            if sq in (x, y) and chi[(x, y)] is not None:
                strong |= nr(y if x == sq else x)
        if (rest & strong).sum() >= 0.95 * max(rest.sum(), 1):
            edge_pairs.add((a, b))
            chi[(a, b)] = np.inf
    group = {int(q): {int(q)} for q in np.unique(lab) if q > 0}
    for (a, b), c in sorted(((k, v) for k, v in chi.items() if v is not None), key=lambda kv: kv[1]):
        if c > lim or group[a] is group[b]:
            continue
        ga, gb = group[a], group[b]
        if any((min(x, y), max(x, y)) in edge_pairs for x in ga for y in gb):
            continue
        ga |= gb
        for q in gb:
            group[q] = ga
    lut_max = max(int(lab.max()), 0) + 1
    remap = np.arange(lut_max)
    for q, g in group.items():
        remap[q] = min(g)
    out = lab.copy()
    pos = lab > 0
    out[pos] = remap[lab[pos]]
    # a watershed line pixel whose labelled neighbours (3x3) are all one piece: inside now
    big = np.int32(1 << 30)
    o32 = out.astype(np.int32)
    hi = cv2.dilate(np.where(o32 > 0, o32, 0).astype(np.float32), k3, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    lo = cv2.erode(np.where(o32 > 0, o32, big).astype(np.float32), k3, borderType=cv2.BORDER_CONSTANT, borderValue=float(big))
    fill = (lab == -1) & (hi > 0) & (hi == lo)
    out[fill] = hi[fill].astype(out.dtype)
    return out


def pieces_fast(noisy, soft, unit):
    """pieces(), the same result, faster (merge_flat_fast)."""
    lab = ER.partition(noisy, ER.noise_edges(soft), ER.MIN_TEST)
    lab, _ = remove_flat_lines(lab, soft, unit)
    return merge_flat_fast(lab, soft, unit)


# ---- (2026-11-16, speed, exact) the same tests for several motions of one outline at once: explain_ordered and
# refine_rigid2 for S motions in one call (each motion's arithmetic as in the single versions), so the many small
# calls per piece (tile floors: ~100 pieces a frame) cost one call per step. ----
def _raster(tg):
    if "_ras" not in tg:
        P = tg["P"]
        lo = np.floor(P.min(0)).astype(int) - 2
        hi = np.ceil(P.max(0)).astype(int) + 3
        img = np.ones((hi[1] - lo[1], hi[0] - lo[0]), np.uint8)
        ij = np.round(P - lo).astype(int)
        img[ij[:, 1], ij[:, 0]] = 0
        _, lbl = cv2.distanceTransformWithLabels(img, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        lut = np.zeros(lbl.max() + 1, int)
        lut[lbl[ij[:, 1], ij[:, 0]]] = np.arange(len(P))
        tg["_ras"] = (lo, lbl, lut)
    return tg["_ras"]


def _runs(link, tid, K, minpts):
    expl = np.zeros(K, bool)
    if link.all():
        expl[:] = tid >= 0
        return expl
    start = int(np.flatnonzero(~link)[0]) + 1
    order = (start + np.arange(K)) % K
    lk = link[order]
    g = np.concatenate([[0], np.cumsum(~lk[:-1])])
    cnt = np.bincount(g)
    expl[order] = cnt[g] >= minpts
    return expl & (tid >= 0)


def explain_ordered_batch(Pn, Nn, Vn, targets, ws, ts, alpha, stride=2, col=None):
    """explain_ordered for motions ws (S,), ts (S, 2) at once -> expl (S, K), foot (S, K, 2), r (S, K). Per target only
    the (motion, point) pairs within the distance test's widest reach of the carried target's box are computed (no
    other pair can pass the distance test): exact."""
    lim1 = _chi2(alpha, 1)
    ws = np.asarray(ws, float); ts = np.asarray(ts, float).reshape(-1, 2)
    S, K = len(ws), len(Pn)
    if NB:
        import r8_nb
        pk = r8_nb.pack(targets, _raster)
        if col is not None:
            An, Tn, unit_, gains = col
            G = np.ascontiguousarray(np.stack([np.asarray(g_, float) for g_ in gains]))
            args = (np.ascontiguousarray(An, float), np.ascontiguousarray(Tn, float), float(unit_), G, True)
        else:
            args = (np.zeros((K, 3)), np.zeros(K), 0.0, np.ones((1, 3)), False)
        return r8_nb._explain(np.ascontiguousarray(Pn, float), np.ascontiguousarray(Nn, float), np.ascontiguousarray(Vn, float), *args, *pk,
                              np.ascontiguousarray(ws), np.ascontiguousarray(ts), float(lim1), float(_chi2(alpha, 3)), float(MIN_RUN), float(QUANT_SD),
                              int(max(int(np.ceil(MIN_RUN / stride)), 2)))
    best = np.full((S, K), np.inf); tid = np.full((S, K), -1); pos = np.zeros((S, K)); foot = np.zeros((S, K, 2))
    cs, sn = np.cos(ws), np.sin(ws)
    Rm = np.stack([np.stack([cs, -sn], -1), np.stack([sn, cs], -1)], -2)  # (S, 2, 2)
    if col is not None:
        An, Tn, unit_, gains = col
        lev3 = _chi2(alpha, 3)
    for ti, tg in enumerate(targets):
        P = tg["P"]
        Q = np.einsum("lj,sij->sli", P, Rm) + ts[:, None]  # (S, L, 2): R P + t
        reach = np.sqrt(lim1 * (Vn[None] + float(tg["var"].max())))[..., None]  # (1, K, 1)
        qlo, qhi = Q.min(1)[:, None], Q.max(1)[:, None]  # (S, 1, 2)
        near = ((Pn[None] >= qlo - reach) & (Pn[None] <= qhi + reach)).all(-1)  # (S, K)
        si, ki = np.nonzero(near)
        if not len(si):
            continue
        NQ = np.einsum("lj,sij->sli", tg["N"], Rm)
        L = len(P)
        lo, lbl, lut = _raster(tg)
        p_ = Pn[ki]; v_ = Vn[ki]; n_ = Nn[ki]
        Pb = np.einsum("ni,nij->nj", p_ - ts[si], Rm[si])  # R^T (p - t)
        ij = np.round(Pb - lo).astype(int)
        ij[:, 0] = np.clip(ij[:, 0], 0, lbl.shape[1] - 1); ij[:, 1] = np.clip(ij[:, 1], 0, lbl.shape[0] - 1)
        j = lut[lbl[ij[:, 1], ij[:, 0]]]
        dbest = np.full(len(si), np.inf); fbest = np.zeros((len(si), 2)); pbest = np.zeros(len(si))
        for dj in (-1, 0):
            a = Q[si, (j + dj) % L]; b = Q[si, (j + dj + 1) % L]
            ab = b - a
            s_ = np.clip(((p_ - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-12), 0, 1)
            fp = a + s_[:, None] * ab
            dd = np.linalg.norm(p_ - fp, axis=1)
            better = dd < dbest
            dbest = np.where(better, dd, dbest); fbest[better] = fp[better]; pbest = np.where(better, (j + dj) % L + s_, pbest)
        vt = tg["var"][j]
        okd = dbest ** 2 <= lim1 * (v_ + vt)
        cosang = np.clip((n_ * NQ[si, j]).sum(1), -1, 1)
        dth = np.arccos(cosang)
        sth2 = 2 * (v_ + vt) / (MIN_RUN ** 2) + 2 * QUANT_SD ** 2
        ok = okd & (dth ** 2 <= lim1 * sth2)
        if col is not None:
            sv = Tn[ki] + tg["tex"][j] + 2 * unit_ / 3
            okc = np.zeros(len(si), bool)
            ta = tg["a"][j]; an = An[ki]
            for g_ in gains:
                okc |= ((an - g_ * ta) ** 2).sum(1) / sv <= lev3
            ok &= okc
        take = ok & (dbest < best[si, ki])
        st, kt = si[take], ki[take]
        best[st, kt] = dbest[take]; tid[st, kt] = ti; pos[st, kt] = pbest[take]; foot[st, kt] = fbest[take]
    Lt = np.array([len(tg["P"]) for tg in targets] + [1], float)
    minpts = max(int(np.ceil(MIN_RUN / stride)), 2)
    expl = np.zeros((S, K), bool)
    for s_ in range(S):
        td = tid[s_]
        same = (td >= 0) & (td == np.roll(td, -1))
        Ls = Lt[np.where(td >= 0, td, len(targets))]
        adv = np.mod(np.roll(pos[s_], -1) - pos[s_], Ls)
        adv = np.where(adv > Ls / 2, adv - Ls, adv)
        expl[s_] = _runs(same & (adv >= -0.5) & (adv <= 3.0), td, K, minpts)
    r = ((Pn[None] - foot) * Nn[None]).sum(-1)
    return expl, foot, r


def refine_rigid2_batch(Pn, Nn, Vn, targets, ws, ts, alpha, iters=8, col=None):
    """refine_rigid2 for S starts in lockstep (each start's steps and stopping as in refine_rigid2)."""
    W = 1.0 / Vn
    ws = np.array(ws, float); ts = np.array(ts, float).reshape(-1, 2)
    act = np.ones(len(ws), bool)
    for _ in range(iters):
        if not act.any():
            break
        ia = np.flatnonzero(act)
        ex, q, rr = explain_ordered_batch(Pn, Nn, Vn, targets, ws[ia], ts[ia], alpha, col=col)
        few = ex.sum(1) < 6
        act[ia[few]] = False
        ib = ia[~few]
        if not len(ib):
            continue
        c0, dx = _gn_step_batch(Nn, W, q[~few], rr[~few], ex[~few])
        ws[ib], ts[ib] = _apply_step(ws[ib], ts[ib], c0, dx)
        act[ib[np.abs(dx).max(1) < 1e-3]] = False
    ex, _, _ = explain_ordered_batch(Pn, Nn, Vn, targets, ws, ts, alpha, col=col)
    return ws, ts, ex
