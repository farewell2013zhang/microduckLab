"""t69/tex69.py: TEXTURE-STATISTICS REGION SEGMENTATION (design 055 §119, user logic 2026-12-29: grass = one texture, bird interior = one
texture, not many fragments).

Region identity comes from local STATISTICS, not pixel colour:
- features per px: colour bin (per-clip Lab palette, seeded k-means, KP colours) + gradient bin (flat / 6 orientations x weak, strong;
  thresholds from the frame's own noise sigma). Window histograms h_s(p) for s in SC (box filters on one-hot channels = integral hists).
- descriptor space: u = [sqrt(0.5 p_colour), sqrt(0.5 p_grad)] (unit norm); distance D = Hellinger = ||uA - uB|| / sqrt(2) in [0, 1].
- fine colour pieces = 8-connected components of the palette index map (the 'fragments').
- per piece the STATIONARY scale s*: the smallest s of 0 (own px) / SC whose descriptor no longer changes when the window doubles
  (D(d_s, d_next) <= STAT x the piece's sampling floor or the minimum over s). Small uniform objects stay at s = 0 (their own scale).
- hierarchical merging (heap, smallest D first) of adjacent regions A, B. Each region keeps W, sum w u, sum w |u|^2, so its own spread
  nu (= the same surface's repeatability over its whole area, texture-noise-baseline rule) and its sampling floor fl = sqrt(BE / (8 n))
  are exact and O(1). Merge only if
     D(A, B) <= KM x max(nu_A, nu_B, fl_A, fl_B)            (the two sides differ by no more than the surface's own variability)
     nu(A u B) <= KG x max(nu_A, nu_B, fl_A, fl_B)          (stop when the merged statistics become clearly mixed)
     small vs large (w_A < SMF w_B): D(A, B_local) <= KM x max(nu_A, fl_A, fl_Bl, nu_Bl): B_local = B's pieces adjacent to A
     (a small uniform object is compared with its own surroundings, not swallowed by a coarse heterogeneous background).
- temporal consistency (prev = previous frame's labels warped by the camera rotation): a merge whose ratio D / threshold is uncertain
  (UNC0..UNC1) is decided by the previous frame: allowed only if both regions came mostly from the same previous region.
- cover / reveal (cover_reveal): band px around an object region classified object-like / background-like by small-window statistics in
  frame g and in the rotation-warped frame k; switches against the same classification's switch rate on the static background band far
  away (noise baseline) = own-motion evidence even without translation.
"""
import numpy as np, cv2, heapq
P = dict(KP=20, SC=(1, 2, 4, 8), NO=6, KM=3.0, KG=1.5, STAT=1.0, BE=8.0, SMF=0.1, UNC0=0.67, UNC1=1.5, GT=6.0, GS=4.0, MINP=1, MINA=6)
_PAL = {}


def palette(clip, frames=None):
    """per-clip Lab palette (seeded k-means on px of 3 frames) -> comparable colour bins across frames of the clip."""
    if clip.tag in _PAL: return _PAL[clip.tag]
    fs = frames or sorted({0, clip.n // 2, clip.n - 1})
    X = np.vstack([cv2.cvtColor(clip.img(f), cv2.COLOR_BGR2LAB).reshape(-1, 3)[::7] for f in fs]).astype(np.float32)
    cv2.setRNGSeed(4321)
    _, _, c = cv2.kmeans(X, P['KP'], None, (cv2.TERM_CRITERIA_MAX_ITER + cv2.TERM_CRITERIA_EPS, 20, 0.5), 2, cv2.KMEANS_PP_CENTERS)
    _PAL[clip.tag] = c; return c


def features(img, pal):
    """colour index (palette), gradient index (0 flat, 1..NO weak, NO+1..2NO strong); noise sigma from |L - median3(L)|."""
    Lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32); h, w = Lab.shape[:2]
    X = cv2.GaussianBlur(Lab, (3, 3), 0.7).reshape(-1, 3)
    ci = np.argmin(((X[:, None, :] - pal[None]) ** 2).sum(-1), 1).reshape(h, w).astype(np.int32)
    L = Lab[..., 0]; sig = 1.4826 * float(np.median(np.abs(L - cv2.medianBlur(L.astype(np.uint8), 3).astype(np.float32)))) + 0.5
    gx = cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(L, cv2.CV_32F, 0, 1, ksize=3); m = np.hypot(gx, gy)
    t1 = P['GT'] * sig; t2 = P['GS'] * t1
    o = (np.floor((np.arctan2(gy, gx) % np.pi) / np.pi * P['NO']).astype(np.int32)) % P['NO']
    gi = np.where(m < t1, 0, np.where(m < t2, 1 + o, 1 + P['NO'] + o)).astype(np.int32)
    return ci, gi, Lab


def onehot(ci, gi, nc):
    ng = 1 + 2 * P['NO']; h, w = ci.shape
    F = np.zeros((h, w, nc + ng), np.float32)
    F[np.arange(h)[:, None], np.arange(w)[None], ci] = 1; F[np.arange(h)[:, None], np.arange(w)[None], nc + gi] = 1
    return F


def tou(hc, hg):
    """normalised colour / gradient histograms (rows) -> sqrt descriptor (unit norm)."""
    hc = hc / np.maximum(hc.sum(-1, keepdims=True), 1e-9); hg = hg / np.maximum(hg.sum(-1, keepdims=True), 1e-9)
    return np.sqrt(0.5 * np.concatenate([hc, hg], -1))


def dist(u, v): return float(np.linalg.norm(u - v) / np.sqrt(2))
def floor_(n): return float(np.sqrt(P['BE'] / (8.0 * max(n, 1.0))))


def pieces(ci):
    """fine colour pieces = 8-connected components of each palette index."""
    lab = np.zeros(ci.shape, np.int32); n = 0
    for k in np.unique(ci):
        nk, lk = cv2.connectedComponents((ci == k).astype(np.uint8), connectivity=8)
        msk = lk > 0; lab[msk] = lk[msk] + n; n += nk - 1
    return lab - 1, n


def mask_desc(F, m, nc):
    """s = 0 descriptor of a set of px (object model / candidate)."""
    X = F[m]; return tou(X[:, :nc].sum(0), X[:, nc:].sum(0)), int(m.sum())


def segment(img, pal, prev=None, info=None):
    """returns dict(lab (region label map), plab (piece labels), u (region descriptors), nu, w, F, nc, n).
    Statistics per px = window histogram descriptor U_s(p) at the piece's stationary scale; region = sums over its px (W, S1, S2), so the
    region mean u and its own spread nu (same-surface repeatability over the whole region) are exact. Merging in rounds (vectorised):
    every region merges at most once per round with its best admissible neighbour (smallest D first)."""
    nc = len(pal); ci, gi, Lab = features(img, pal); F = onehot(ci, gi, nc); h, w = ci.shape
    pl, npc = pieces(ci); flat = pl.ravel(); cnt = np.bincount(flat, minlength=npc).astype(np.float64); dim = F.shape[2]
    Us = []; S1s = []; S2s = []
    for s in P['SC']:
        Fs = cv2.boxFilter(F, -1, (2 * s + 1, 2 * s + 1), normalize=True, borderType=cv2.BORDER_REFLECT)
        U = tou(Fs[..., :nc], Fs[..., nc:]).reshape(-1, dim).astype(np.float32); Us.append(U)
        S1s.append(np.stack([np.bincount(flat, weights=U[:, j], minlength=npc) for j in range(dim)], 1))
        S2s.append(np.bincount(flat, weights=(U ** 2).sum(1), minlength=npc))
    ns = len(P['SC']); c_ = np.maximum(cnt, 1)[:, None]
    M = [S1s[i] / c_ for i in range(ns)]
    NU = [np.sqrt(np.maximum(0.5 * (S2s[i] / c_[:, 0] - (M[i] ** 2).sum(1)), 0)) for i in range(ns)]
    big = cnt >= 25
    fl0 = float(np.percentile(NU[0][big], 25)) if big.sum() >= 5 else 0.05      # noise level of the most uniform surfaces of the frame
    dd = np.stack([np.linalg.norm(M[i] - M[i + 1], axis=1) / np.sqrt(2) for i in range(ns - 1)], 1)
    nn = np.stack([np.maximum(NU[i], fl0) for i in range(ns - 1)], 1)
    ok = dd <= P['STAT'] * nn
    sel = np.where(ok.any(1), np.argmax(ok, 1), np.argmin(dd / nn, 1)) if npc else np.zeros(0, int)
    Upix = np.zeros((h * w, dim), np.float32); sp = sel[flat]
    for i in range(ns): Upix[sp == i] = Us[i][sp == i]
    Wt = cnt.copy(); S1 = np.stack([S1s[sel[i]][i] for i in range(npc)]) if npc else np.zeros((0, dim)); S2 = np.array([S2s[sel[i]][i] for i in range(npc)])
    NEF = np.maximum(cnt / np.array([(2 * P['SC'][sel[i]] + 1) ** 2 for i in range(npc)]), 1.0) if npc else np.zeros(0)   # effective independent samples
    SI = cnt * np.array([NU[sel[i]][i] for i in range(npc)]) ** 2      # intrinsic (within-piece, per-px window) variance sums
    pa = np.concatenate([pl[:, :-1].ravel(), pl[:-1, :].ravel(), pl[:-1, :-1].ravel(), pl[:-1, 1:].ravel()])
    pb = np.concatenate([pl[:, 1:].ravel(), pl[1:, :].ravel(), pl[1:, 1:].ravel(), pl[1:, :-1].ravel()])
    k = pa != pb; e = np.unique(np.stack([np.minimum(pa[k], pb[k]), np.maximum(pa[k], pb[k])], 1), axis=0)
    par = np.arange(npc)
    PVc = None
    if prev is not None:
        pv = prev.ravel(); okp = pv >= 0; PVc = np.full(npc, -1)
        if okp.any():
            key = flat[okp].astype(np.int64) * 1000003 + pv[okp]; uk, uc = np.unique(key, return_counts=True)
            a_, b_ = uk // 1000003, uk % 1000003; o = np.lexsort((uc, a_)); last = np.r_[a_[o][1:] != a_[o][:-1], True]
            A_, B_, C_ = a_[o][last], b_[o][last], uc[o][last]; good = C_ >= 0.5 * cnt[A_]; PVc[A_[good]] = B_[good]
    PVw = {} if PVc is None else {i: {int(PVc[i]): cnt[i]} for i in range(npc) if PVc[i] >= 0}
    nref = dict(thr=0, mix=0, local=0, prev=0, prevok=0); nmerge = 0; rounds = 0
    def nu_of(W_, S1_, S2_): return np.sqrt(np.maximum(0.5 * (S2_ / W_ - ((S1_ / W_[..., None]) ** 2).sum(-1)), 0))
    while True:
        rounds += 1
        r = par.copy()
        for _ in range(64):
            r2 = par[r]
            if (r2 == r).all(): break
            r = r2
        par = r
        ea, eb = r[e[:, 0]], r[e[:, 1]]; kk = ea != eb
        if not kk.any(): break
        E = np.unique(np.stack([np.minimum(ea[kk], eb[kk]), np.maximum(ea[kk], eb[kk])], 1), axis=0); a, b = E[:, 0], E[:, 1]
        ma, mb = S1[a] / Wt[a, None], S1[b] / Wt[b, None]; D = np.linalg.norm(ma - mb, axis=1) / np.sqrt(2)
        nia, nib = np.sqrt(SI[a] / Wt[a]), np.sqrt(SI[b] / Wt[b]); base = np.maximum(np.maximum(nia, nib), fl0)
        nu2 = nu_of(Wt[a] + Wt[b], S1[a] + S1[b], S2[a] + S2[b]); ni2 = np.maximum(np.sqrt((SI[a] + SI[b]) / (Wt[a] + Wt[b])), fl0)
        ratio = D / (P['KM'] * np.sqrt(np.maximum(nia, fl0) ** 2 / NEF[a] + np.maximum(nib, fl0) ** 2 / NEF[b]))   # two-sample test
        okm = (ratio <= 1) & (nu2 <= P['KG'] * ni2)     # merged spread must be explained by the surface's own (within-piece) variability
        nref['thr'] += int((ratio > 1).sum()); nref['mix'] += int(((ratio <= 1) & ~okm).sum())
        if PVc is not None:
            unc = (ratio >= P['UNC0']) & (ratio <= P['UNC1']) & (nu2 <= P['KG'] * P['UNC1'] * ni2)
            for j in np.nonzero(unc)[0]:
                pa_, pb_ = PVw.get(a[j]), PVw.get(b[j])
                if not pa_ or not pb_: continue
                same = max(pa_, key=pa_.get) == max(pb_, key=pb_.get)
                if okm[j] and not same: okm[j] = False; nref['prev'] += 1
                elif not okm[j] and same and ratio[j] > 1: okm[j] = True; nref['prevok'] += 1
        order = np.argsort(D); used = set(); lab = None; nm = 0
        for j in order:
            if not okm[j]: continue
            x, y = int(a[j]), int(b[j])
            if x in used or y in used: continue
            sm, lg = (x, y) if Wt[x] < Wt[y] else (y, x)
            if Wt[sm] < P['SMF'] * Wt[lg]:
                # small vs large: compare the small region with the large region's px in a ring around it (its own surroundings)
                if lab is None: lab = r[pl]
                ms = lab == sm; ys, xs = np.nonzero(ms); y0, y1, x0, x1 = max(0, ys.min() - 4), min(h, ys.max() + 5), max(0, xs.min() - 4), min(w, xs.max() + 5)
                rg = (cv2.dilate(ms[y0:y1, x0:x1].astype(np.uint8), np.ones((7, 7), np.uint8)) > 0) & (lab[y0:y1, x0:x1] == lg)
                if rg.sum() >= 4:
                    Ur = Upix.reshape(h, w, dim)[y0:y1, x0:x1][rg]; ml = Ur.mean(0); nul = float(np.sqrt(max(0.5 * ((Ur ** 2).sum(1).mean() - (ml ** 2).sum()), 0)))
                    if np.linalg.norm(S1[sm] / Wt[sm] - ml) / np.sqrt(2) > P['KM'] * max(float(np.sqrt(SI[sm] / Wt[sm])), nul, fl0):
                        nref['local'] += 1; continue
            par[y] = x; Wt[x] += Wt[y]; S1[x] += S1[y]; S2[x] += S2[y]; SI[x] += SI[y]; NEF[x] += NEF[y]; used.add(x); used.add(y); nm += 1
            if PVc is not None and y in PVw:
                d_ = PVw.setdefault(x, {})
                for q, v in PVw.pop(y).items(): d_[q] = d_.get(q, 0) + v
        nmerge += nm
        if nm == 0: break
    # too small to tell (< MINA px): attached to the most similar adjacent region (statistics cannot decide; not an object of its own)
    r = par.copy()
    for _ in range(64):
        r2 = par[r]
        if (r2 == r).all(): break
        r = r2
    par = r; nsm = 0
    for x in np.nonzero((Wt < P['MINA']) & (np.arange(npc) == par))[0]:
        cand = set(par[e[e[:, 0] == x, 1]]) | set(par[e[e[:, 1] == x, 0]]); cand.discard(x)
        cand = [c for c in cand if par[c] == c and c != x]
        if not cand: continue
        y = min(cand, key=lambda c: np.linalg.norm(S1[x] / Wt[x] - S1[c] / Wt[c]))
        par[par == x] = y; Wt[y] += Wt[x]; S1[y] += S1[x]; S2[y] += S2[x]; SI[y] += SI[x]; NEF[y] += NEF[x]; nsm += 1
    ur, rl = np.unique(par, return_inverse=True); lab = rl[pl]
    u = S1[ur] / Wt[ur, None]; nu = nu_of(Wt[ur], S1[ur], S2[ur])
    if info is not None: info.update(nsmall=nsm, npieces=int(npc), nregions=int(len(ur)), nmerge=nmerge, rounds=rounds, refused=nref, fl0=round(fl0, 3), scale_hist=np.bincount(sel, minlength=ns).tolist())
    return dict(lab=lab, plab=pl, u=u, nu=nu, w=Wt[ur], F=F, nc=nc, n=len(ur), npc=npc, Upix=Upix.reshape(h, w, dim))


def snap(S, mg, frac=0.5, keep=0.5):
    """one-object snap: union of the regions lying mostly (>= frac) inside the held shape (dilated 1 px); px of the held mask in regions
    mostly outside (adjacent surfaces: floor band, contact shadow, grass) are dropped. Never grows beyond the dilated shape. Result < keep x
    the mask -> the mask unchanged (the regions cannot tell)."""
    lab = S['lab']; md = cv2.dilate(mg.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    ins = np.bincount(lab[md], minlength=S['n']); tot = np.bincount(lab.ravel(), minlength=S['n'])
    good = ins >= frac * np.maximum(tot, 1)
    out = good[lab] & md
    if out.sum() < keep * mg.sum(): return mg, 0
    n2, lb2, st2, _ = cv2.connectedComponentsWithStats(out.astype(np.uint8), 8)
    if n2 > 2: out = lb2 == 1 + int(np.argmax(st2[1:, 4]))
    return out, int((mg & ~out).sum())


def small_desc(F, nc, s=2):
    Fs = cv2.boxFilter(F, -1, (2 * s + 1, 2 * s + 1), normalize=True, borderType=cv2.BORDER_REFLECT)
    return tou(Fs[..., :nc], Fs[..., nc:])


def cover_reveal(Fg, Fk, nc, om, valid, rin=2, rout=4, rfar=(10, 16), mins=8, shk=0.0):
    """item 6: band px around object mask om (frame g) labelled object-like vs background-like by small-window statistics in g and in the
    rotation-warped frame k (Fk = one-hot features of k warped to g, valid = warp support); switches in the band vs the switch rate of a
    far background band (same classification; static background = noise baseline). Returns (verdict, detail)."""
    if om.sum() < 6: return 'unknown', 'small'
    Ug = small_desc(Fg, nc); Uk = small_desc(Fk, nc)
    uo, _ = mask_desc(Fg, cv2.erode(om.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0 if om.sum() > 30 else om, nc)
    K = lambda r: np.ones((2 * r + 1, 2 * r + 1), np.uint8)
    di = lambda r: cv2.dilate(om.astype(np.uint8), K(r)) > 0
    band = (di(rout) & ~(cv2.erode(om.astype(np.uint8), K(rin)) > 0)) & valid
    far = (di(rfar[1]) & ~di(rfar[0])) & valid
    bgm = far
    if bgm.sum() < 10: return 'unknown', 'no background'
    ub = Ug[bgm].mean(0); ub = ub / max(np.linalg.norm(ub), 1e-9)
    def cls(U, m): return np.linalg.norm(U[m] - uo, axis=1) < np.linalg.norm(U[m] - ub, axis=1)
    sb = (cls(Ug, band) != cls(Uk, band)).sum(); nbd = band.sum()
    sf = (cls(Ug, far) != cls(Uk, far)).mean() if far.sum() else 0.0
    rate = sb / max(nbd, 1)
    sh = 0.0
    if shk > 0:
        # registration-tolerance baseline (dev r2): switch rate of the same band when frame g is only shifted by 1 px (what a 1 px warp /
        # parallax error alone produces at this boundary); own motion must exceed shk x this
        c0 = cls(Ug, band)
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            sh = max(sh, float((cls(np.roll(Ug, (dy, dx), (0, 1)), band) != c0).mean()) if nbd else 0.0)
    v = 'moving' if sb >= mins and rate > max(3 * sf, shk * sh) + 0.05 else 'unknown'
    return v, f'switch {sb}/{nbd} {rate:.2f} far {sf:.2f} sh {sh:.2f}'
