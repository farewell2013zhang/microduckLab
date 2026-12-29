"""(2026-11-16, speed) numba kernels for regions8: explain_ordered_batch compiled, the same steps per (motion, point,
target) as the numpy version (regions8.explain_ordered_batch): nearest target point by the target's lookup raster,
shortest distance to the two segments there, distance / direction / inside-colour tests, then the ordered runs."""
import numpy as np
from numba import njit


@njit(cache=True)
def _explain(Pn, Nn, Vn, An, Tn, unit_, gains, use_col, TP, TN, TV, TA, TT, toff, rimg, roff, rshape, rlo,
             ws, ts, lim1, lev3, minrun, quant_sd, minpts):
    S = ws.shape[0]; K = Pn.shape[0]; NT = toff.shape[0] - 1
    expl = np.zeros((S, K), np.bool_)
    foot = np.zeros((S, K, 2))
    rres = np.zeros((S, K))
    vmax = 0.0
    for k in range(K):
        if Vn[k] > vmax:
            vmax = Vn[k]
    for s in range(S):
        c = np.cos(ws[s]); sn = np.sin(ws[s])
        R00 = c; R01 = -sn; R10 = sn; R11 = c
        tx = ts[s, 0]; ty = ts[s, 1]
        best = np.full(K, np.inf)
        tid = np.full(K, -1)
        pos = np.zeros(K)
        for ti in range(NT):
            o0 = toff[ti]; o1 = toff[ti + 1]; L = o1 - o0
            # carried target box, its widest var
            qx0 = np.inf; qy0 = np.inf; qx1 = -np.inf; qy1 = -np.inf; tvmax = 0.0
            for l in range(o0, o1):
                qx = R00 * TP[l, 0] + R01 * TP[l, 1] + tx
                qy = R10 * TP[l, 0] + R11 * TP[l, 1] + ty
                if qx < qx0: qx0 = qx
                if qx > qx1: qx1 = qx
                if qy < qy0: qy0 = qy
                if qy > qy1: qy1 = qy
                if TV[l] > tvmax: tvmax = TV[l]
            h = rshape[ti, 0]; w = rshape[ti, 1]
            for k in range(K):
                reach = np.sqrt(lim1 * (Vn[k] + tvmax))
                px = Pn[k, 0]; py = Pn[k, 1]
                if px < qx0 - reach or px > qx1 + reach or py < qy0 - reach or py > qy1 + reach:
                    continue
                # R^T (p - t)
                dx_ = px - tx; dy_ = py - ty
                bx = dx_ * R00 + dy_ * R10
                by = dx_ * R01 + dy_ * R11
                ix = int(np.rint(bx - rlo[ti, 0])); iy = int(np.rint(by - rlo[ti, 1]))
                if ix < 0: ix = 0
                if ix > w - 1: ix = w - 1
                if iy < 0: iy = 0
                if iy > h - 1: iy = h - 1
                j = rimg[roff[ti] + iy * w + ix]
                dbest = np.inf; fx = 0.0; fy = 0.0; pb = 0.0
                for dj in (-1, 0):
                    ia = (j + dj) % L; ib = (j + dj + 1) % L
                    ax = R00 * TP[o0 + ia, 0] + R01 * TP[o0 + ia, 1] + tx
                    ay = R10 * TP[o0 + ia, 0] + R11 * TP[o0 + ia, 1] + ty
                    bbx = R00 * TP[o0 + ib, 0] + R01 * TP[o0 + ib, 1] + tx
                    bby = R10 * TP[o0 + ib, 0] + R11 * TP[o0 + ib, 1] + ty
                    abx = bbx - ax; aby = bby - ay
                    den = abx * abx + aby * aby
                    if den < 1e-12: den = 1e-12
                    sp = ((px - ax) * abx + (py - ay) * aby) / den
                    if sp < 0.0: sp = 0.0
                    if sp > 1.0: sp = 1.0
                    fpx = ax + sp * abx; fpy = ay + sp * aby
                    ddx = px - fpx; ddy = py - fpy
                    dd = np.sqrt(ddx * ddx + ddy * ddy)
                    if dd < dbest:
                        dbest = dd; fx = fpx; fy = fpy; pb = ia + sp
                vt = TV[o0 + j]
                if not (dbest * dbest <= lim1 * (Vn[k] + vt)):
                    continue
                nqx = R00 * TN[o0 + j, 0] + R01 * TN[o0 + j, 1]
                nqy = R10 * TN[o0 + j, 0] + R11 * TN[o0 + j, 1]
                ca = Nn[k, 0] * nqx + Nn[k, 1] * nqy
                if ca < -1.0: ca = -1.0
                if ca > 1.0: ca = 1.0
                dth = np.arccos(ca)
                sth2 = 2 * (Vn[k] + vt) / (minrun ** 2) + 2 * quant_sd ** 2
                if not (dth * dth <= lim1 * sth2):
                    continue
                if use_col:
                    sv0 = Tn[k] + TT[o0 + j] + 2 * unit_ / 3
                    okc = False
                    for g in range(gains.shape[0]):
                        e = 0.0
                        for ch in range(3):
                            d_ = An[k, ch] - gains[g, ch] * TA[o0 + j, ch]
                            e += d_ * d_
                        if e / sv0 <= lev3:
                            okc = True
                    if not okc:
                        continue
                if dbest < best[k]:
                    best[k] = dbest; tid[k] = ti; pos[k] = pb; foot[s, k, 0] = fx; foot[s, k, 1] = fy
        # ordered runs
        link = np.zeros(K, np.bool_)
        allk = True
        for i in range(K):
            i2 = (i + 1) % K
            if tid[i] >= 0 and tid[i] == tid[i2]:
                Lf = float(toff[tid[i] + 1] - toff[tid[i]])
                adv = (pos[i2] - pos[i]) % Lf
                if adv > Lf / 2:
                    adv -= Lf
                link[i] = adv >= -0.5 and adv <= 3.0
            if not link[i]:
                allk = False
        if allk:
            for i in range(K):
                expl[s, i] = tid[i] >= 0
        else:
            start = 0
            for i in range(K):
                if not link[i]:
                    start = i + 1
                    break
            i = 0
            while i < K:
                s0 = (start + i) % K
                n = 1
                while n < K and link[(s0 + n - 1) % K]:
                    n += 1
                if n >= minpts:
                    for m in range(n):
                        idx = (s0 + m) % K
                        expl[s, idx] = tid[idx] >= 0
                i += n
        for k in range(K):
            rres[s, k] = (Pn[k, 0] - foot[s, k, 0]) * Nn[k, 0] + (Pn[k, 1] - foot[s, k, 1]) * Nn[k, 1]
    return expl, foot, rres


_PACK = {}


def pack(targets, raster):
    """The targets as flat arrays (kept per list while it lives)."""
    key = id(targets)
    hit = _PACK.get(key)
    if hit is not None and hit[0] is targets:
        return hit[1]
    toff = np.zeros(len(targets) + 1, np.int64)
    for i, tg in enumerate(targets):
        toff[i + 1] = toff[i] + len(tg["P"])
    cat = lambda k, d: np.ascontiguousarray(np.concatenate([np.asarray(tg[k], float).reshape(len(tg["P"]), -1) for tg in targets]).reshape((-1,) + d)) if targets else np.zeros((0,) + d)
    TP, TN, TV, TA, TT = cat("P", (2,)), cat("N", (2,)), cat("var", ()), cat("a", (3,)), cat("tex", ())
    imgs, roff, rshape, rlo = [], np.zeros(len(targets) + 1, np.int64), np.zeros((len(targets), 2), np.int64), np.zeros((len(targets), 2))
    for i, tg in enumerate(targets):
        lo, lbl, lut = raster(tg)
        im = lut[lbl].astype(np.int64).ravel()
        imgs.append(im); roff[i + 1] = roff[i] + len(im); rshape[i] = lbl.shape; rlo[i] = lo
    rimg = np.concatenate(imgs) if imgs else np.zeros(0, np.int64)
    out = (TP, TN, TV, TA, TT, toff, rimg, roff, rshape, rlo)
    if len(_PACK) > 4096:
        _PACK.clear()
    _PACK[key] = (targets, out)
    return out


@njit(cache=True)
def score_starts(Tp, Pn, Nn, W, lim1):
    """match_whole's closed-form alignment from every start s (then point s + round(i L / K) paired with now point i),
    each start's points within chi2(alpha, 1) along the now normals. -> angle (L,), t (L, 2), n_in (L,)"""
    L = Tp.shape[0]; K = Pn.shape[0]
    ang = np.zeros(L); t = np.zeros((L, 2)); nin = np.zeros(L, np.int64)
    off = np.empty(K, np.int64)
    for i in range(K):
        off[i] = int(np.rint(i * L / K))
    cbx = 0.0; cby = 0.0
    for i in range(K):
        cbx += Pn[i, 0]; cby += Pn[i, 1]
    cbx /= K; cby /= K
    for s in range(L):
        cax = 0.0; cay = 0.0
        for i in range(K):
            j = (s + off[i]) % L
            cax += Tp[j, 0]; cay += Tp[j, 1]
        cax /= K; cay /= K
        sn_ = 0.0; cs_ = 0.0
        for i in range(K):
            j = (s + off[i]) % L
            ax = Tp[j, 0] - cax; ay = Tp[j, 1] - cay
            bx = Pn[i, 0] - cbx; by = Pn[i, 1] - cby
            sn_ += ax * by - ay * bx
            cs_ += ax * bx + ay * by
        a = np.arctan2(sn_, cs_)
        c = np.cos(a); sn = np.sin(a)
        tx = cbx - (c * cax - sn * cay); ty = cby - (sn * cax + c * cay)
        ang[s] = a; t[s, 0] = tx; t[s, 1] = ty
        n = 0
        for i in range(K):
            j = (s + off[i]) % L
            qx = c * Tp[j, 0] - sn * Tp[j, 1] + tx
            qy = sn * Tp[j, 0] + c * Tp[j, 1] + ty
            r = (Pn[i, 0] - qx) * Nn[i, 0] + (Pn[i, 1] - qy) * Nn[i, 1]
            if r * r * W[i] <= lim1:
                n += 1
        nin[s] = n
    return ang, t, nin


@njit(cache=True)
def _solve3(A, b):
    M = A.copy(); v = b.copy()
    for c in range(3):
        p = c
        for r in range(c + 1, 3):
            if abs(M[r, c]) > abs(M[p, c]):
                p = r
        if p != c:
            for k in range(3):
                tmp = M[c, k]; M[c, k] = M[p, k]; M[p, k] = tmp
            tmp = v[c]; v[c] = v[p]; v[p] = tmp
        for r in range(c + 1, 3):
            f = M[r, c] / M[c, c]
            for k in range(c, 3):
                M[r, k] -= f * M[c, k]
            v[r] -= f * v[c]
    x = np.zeros(3)
    for c in range(2, -1, -1):
        s = v[c]
        for k in range(c + 1, 3):
            s -= M[c, k] * x[k]
        x[c] = s / M[c, c]
    return x


@njit(cache=True)
def icp(Tp, img, lo, shape, Pn, Nn, W, lim1, A0, T0, iters):
    """match_whole's robust point-to-line refinement for several starts on one then outline (nearest then point by
    the lookup raster; points within chi2(alpha, 1) used; one Gauss-Newton step per round; stop at < 1e-3 or < 6
    points). -> angles, ts"""
    S = A0.shape[0]; K = Pn.shape[0]; h = shape[0]; w = shape[1]
    A = A0.copy(); T = T0.copy()
    qx = np.zeros(K); qy = np.zeros(K); rr = np.zeros(K); inl = np.zeros(K, np.bool_)
    for s in range(S):
        for it in range(iters):
            c = np.cos(A[s]); sn = np.sin(A[s]); tx = T[s, 0]; ty = T[s, 1]
            n = 0; c0x = 0.0; c0y = 0.0
            for k in range(K):
                dx_ = Pn[k, 0] - tx; dy_ = Pn[k, 1] - ty
                bx = dx_ * c + dy_ * sn; by = -dx_ * sn + dy_ * c  # R^T (p - t)
                ix = int(np.rint(bx - lo[0])); iy = int(np.rint(by - lo[1]))
                if ix < 0: ix = 0
                if ix > w - 1: ix = w - 1
                if iy < 0: iy = 0
                if iy > h - 1: iy = h - 1
                j = img[iy * w + ix]
                qx[k] = c * Tp[j, 0] - sn * Tp[j, 1] + tx
                qy[k] = sn * Tp[j, 0] + c * Tp[j, 1] + ty
                rr[k] = (Pn[k, 0] - qx[k]) * Nn[k, 0] + (Pn[k, 1] - qy[k]) * Nn[k, 1]
                inl[k] = rr[k] * rr[k] * W[k] <= lim1
                if inl[k]:
                    n += 1; c0x += qx[k]; c0y += qy[k]
            if n < 6:
                break
            c0x /= n; c0y /= n
            M = np.zeros((3, 3)); b = np.zeros(3)
            for k in range(K):
                if not inl[k]:
                    continue
                j0 = Nn[k, 0]; j1 = Nn[k, 1]; j2 = Nn[k, 0] * -(qy[k] - c0y) + Nn[k, 1] * (qx[k] - c0x)
                ww = W[k]
                M[0, 0] += ww * j0 * j0; M[0, 1] += ww * j0 * j1; M[0, 2] += ww * j0 * j2
                M[1, 1] += ww * j1 * j1; M[1, 2] += ww * j1 * j2; M[2, 2] += ww * j2 * j2
                b[0] += ww * j0 * rr[k]; b[1] += ww * j1 * rr[k]; b[2] += ww * j2 * rr[k]
            M[1, 0] = M[0, 1]; M[2, 0] = M[0, 2]; M[2, 1] = M[1, 2]
            for d in range(3):
                M[d, d] += 1e-12
            dx = _solve3(M, b)
            cd = np.cos(dx[2]); sd = np.sin(dx[2])
            T[s, 0] = cd * tx - sd * ty - (cd * c0x - sd * c0y) + c0x + dx[0]
            T[s, 1] = sd * tx + cd * ty - (sd * c0x + cd * c0y) + c0y + dx[1]
            A[s] += dx[2]
            if max(abs(dx[0]), abs(dx[1]), abs(dx[2])) < 1e-3:
                break
    return A, T


@njit(cache=True)
def line_pairs(lab, ys, xs):
    """line_test's per-pixel part: the two most common pieces (> 0) in the 5x5 (ties: the smaller id, as np.unique's
    sorted order with a stable sort), the normal from the first's pixels towards the second's. -> A, B, nx, ny, ok"""
    h, w = lab.shape; n = ys.shape[0]
    A = np.full(n, -1, np.int64); B = np.full(n, -1, np.int64); nx = np.zeros(n); ny = np.zeros(n); ok = np.zeros(n, np.bool_)
    vals = np.zeros(25, np.int64); cnts = np.zeros(25, np.int64)
    for i in range(n):
        y = ys[i]; x = xs[i]
        y0 = max(y - 2, 0); y1 = min(y + 3, h); x0 = max(x - 2, 0); x1 = min(x + 3, w)
        nv = 0
        for yy in range(y0, y1):
            for xx in range(x0, x1):
                q = lab[yy, xx]
                if q <= 0:
                    continue
                found = False
                for k in range(nv):
                    if vals[k] == q:
                        cnts[k] += 1; found = True; break
                if not found:
                    vals[nv] = q; cnts[nv] = 1; nv += 1
        if nv < 2:
            continue
        # first: most votes, ties the smaller id; second: of the rest, likewise
        b1 = -1
        for k in range(nv):
            if b1 < 0 or cnts[k] > cnts[b1] or (cnts[k] == cnts[b1] and vals[k] < vals[b1]):
                b1 = k
        b2 = -1
        for k in range(nv):
            if k == b1:
                continue
            if b2 < 0 or cnts[k] > cnts[b2] or (cnts[k] == cnts[b2] and vals[k] < vals[b2]):
                b2 = k
        a = min(vals[b1], vals[b2]); b = max(vals[b1], vals[b2])
        sax = 0.0; say = 0.0; na = 0; sbx = 0.0; sby = 0.0; nb = 0
        for yy in range(y0, y1):
            for xx in range(x0, x1):
                q = lab[yy, xx]
                if q == a:
                    sax += xx; say += yy; na += 1
                elif q == b:
                    sbx += xx; sby += yy; nb += 1
        dx = sbx / nb - sax / na; dy = sby / nb - say / na
        L = np.sqrt(dx * dx + dy * dy)
        if L < 1e-6:
            continue
        A[i] = a; B[i] = b; nx[i] = dx / L; ny[i] = dy / L; ok[i] = True
    return A, B, nx, ny, ok


@njit(cache=True)
def absorb_lines(out):
    """A line pixel (-1) whose labelled (> 0) 3x3 neighbours are all one piece: inside it (in raster order, as
    remove_flat_lines' loop: earlier changes seen by later pixels)."""
    h, w = out.shape
    ys = []; xs = []
    for y in range(h):
        for x in range(w):
            if out[y, x] == -1:
                ys.append(y); xs.append(x)
    for i in range(len(ys)):
        y = ys[i]; x = xs[i]
        v = 0; one = True; any_ = False
        for yy in range(max(y - 1, 0), min(y + 2, h)):
            for xx in range(max(x - 1, 0), min(x + 2, w)):
                q = out[yy, xx]
                if q > 0:
                    if not any_:
                        v = q; any_ = True
                    elif q != v:
                        one = False
        if any_ and one:
            out[y, x] = v
    return out
