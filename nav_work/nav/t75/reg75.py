"""t75/reg75.py: SINGLE-FRAME BIG REGION HYPOTHESES (design 055 §125, user rule 2026-12-30: a human separates the outline from interior
texture in one frame, because interior texture is the same kind of colour boundaries and distributions repeating inside one big
outlined region).

Input: half-res BGR frame + per-clip palette. Steps (all once per frame, whole image, half res):
1. atoms = tex69 texture-statistics regions (fine).
2. LARGE-SCALE texture descriptor field U_L(p) (colour palette + gradient-orientation histograms, box windows of half size L = LS half px,
   clearly larger than the texture element; Hellinger geometry as tex69). Stationarity map G(p) = Hellinger(U_L(p - d), U_L(p + d)) (max
   over x / y, d = L): low inside one texture, high where the window crosses an outline.
3. CORE atoms (median G over the atom <= GC, or the atom itself is big): descriptor = mean U_L over its px, spread = its own repeatability.
   Cores merge greedily (smallest distance first, group statistics updated) when the large-scale descriptors agree within KH x the
   surfaces' own spread (texture-noise baseline) - interior texture edges vanish because both sides see the same statistics.
   GOOD CONTINUATION veto: a shared boundary that is long (>= LC half px and >= CF x the smaller group's equivalent diameter) and strong
   (median colour contrast across it >= CT x the frame's edge-contrast median) is kept as an outline even when the statistics agree
   (camouflage: same texture, but a long smooth contour). Short interior edges that end inside a region never veto.
4. MIXED atoms (near outlines): joined to the adjacent group whose own-px colour / gradient histogram in a local ring around the atom best
   explains the atom's own histogram (Hellinger <= KA), i.e. the atom's colours repeat inside that region; else they stay alone.
5. Border ownership (diagnostic + cue): for every group boundary, T-junction count = atom boundaries of the OTHER side that end on it, and
   side consistency = spread of U_L sampled along each side; the side with the consistent texture and no line endings owns the contour.
Returns dict(hyp (label map), nh, atoms (tex69 S), own (per boundary pair owner info), U, G)."""
import numpy as np, cv2, sys
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
sys.path.insert(0, f'{N}/t69')
import tex69 as TX
RP = dict(LS=4, GC=1.0, KH=1.0, KG=1.25, HF=0.25, SL=8.0, SAB=4.0, SS=4.0, SE=2.0, SO=1.0, LC=14, CF=0.6, CT=2.0, KA=0.45, RING=4, MINA=6, BIG=150)


def _hell(a, b): return np.linalg.norm(a - b, axis=-1) / np.sqrt(2)


def hyp(img, pal, prev=None):
    S = TX.segment(np.ascontiguousarray(img), pal, prev=prev)
    lab = S['lab']; n = S['n']; F = S['F']; nc = S['nc']; h, w = lab.shape; dim = F.shape[2]
    L = RP['LS']
    # continuous window statistics at a scale clearly larger than the texture element (Gaussian sigma L half px):
    # mean Lab, std Lab, structure tensor (gradient energy + orientation) -> per-px feature f(p), each dim in frame-robust units
    Lab0 = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32); Lb = cv2.GaussianBlur(Lab0, (0, 0), 0.8)
    gxl = cv2.Sobel(Lb[..., 0], cv2.CV_32F, 1, 0, ksize=3) / 8; gyl = cv2.Sobel(Lb[..., 0], cv2.CV_32F, 0, 1, ksize=3) / 8
    bl = lambda x: cv2.GaussianBlur(x, (0, 0), L, borderType=cv2.BORDER_REFLECT)
    mu = bl(Lb); sd = np.sqrt(np.maximum(bl(Lb * Lb) - mu * mu, 0))
    jxx, jyy, jxy = bl(gxl * gxl), bl(gyl * gyl), bl(gxl * gyl)
    en = np.sqrt(jxx + jyy); c2 = (jxx - jyy) / np.maximum(jxx + jyy, 1e-3); s2 = 2 * jxy / np.maximum(jxx + jyy, 1e-3)
    Fc = np.concatenate([mu, sd, en[..., None], (c2 * np.minimum(en, 4) / 4)[..., None], (s2 * np.minimum(en, 4) / 4)[..., None]], -1)
    sc = np.array([RP['SL'], RP['SAB'], RP['SAB'], RP['SS'], RP['SS'], RP['SS'], RP['SE'], RP['SO'], RP['SO']], np.float32)
    U = (Fc / sc).astype(np.float32); dim = U.shape[2]
    Up = np.pad(U, ((L, L), (L, L), (0, 0)), mode='edge')
    nrm = lambda a, b: np.linalg.norm(a - b, axis=-1)
    G = np.maximum(nrm(Up[L:L + h, 2 * L:2 * L + w], Up[L:L + h, 0:w]), nrm(Up[2 * L:2 * L + h, L:L + w], Up[0:h, L:L + w]))
    flat = lab.ravel(); cnt = np.bincount(flat, minlength=n).astype(np.float64)
    Uf = U.reshape(-1, dim)
    S1 = np.stack([np.bincount(flat, weights=Uf[:, j], minlength=n) for j in range(dim)], 1)
    S2 = np.bincount(flat, weights=(Uf ** 2).sum(1), minlength=n)
    Gm = np.array([np.median(G.ravel()[flat == r]) if cnt[r] else 9.0 for r in range(n)])
    core = (Gm <= RP['GC']) | (cnt >= RP['BIG'])
    # own-px histograms (s = 0) per atom for the mixed-atom step
    dimF = F.shape[2]; F0 = F.reshape(-1, dimF); H0 = np.stack([np.bincount(flat, weights=F0[:, j], minlength=n) for j in range(dimF)], 1)
    # adjacency + boundary contrast per atom pair
    Lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    pa = np.concatenate([lab[:, :-1].ravel(), lab[:-1, :].ravel()]); pb = np.concatenate([lab[:, 1:].ravel(), lab[1:, :].ravel()])
    ca = np.concatenate([Lab[:, :-1].reshape(-1, 3), Lab[:-1, :].reshape(-1, 3)]); cb = np.concatenate([Lab[:, 1:].reshape(-1, 3), Lab[1:, :].reshape(-1, 3)])
    k = pa != pb; ea = np.minimum(pa[k], pb[k]); eb = np.maximum(pa[k], pb[k]); dc = np.linalg.norm(ca[k] - cb[k], axis=1)
    key = ea.astype(np.int64) * 100000 + eb
    uk, inv, ec = np.unique(key, return_inverse=True, return_counts=True)
    emed = np.array([np.median(dc[inv == i]) for i in range(len(uk))]) if len(uk) else np.zeros(0)
    E = np.stack([uk // 100000, uk % 100000], 1) if len(uk) else np.zeros((0, 2), int)
    cmed = float(np.median(dc)) if len(dc) else 1.0
    # ---- 3. core merging (greedy, group stats)
    par = np.arange(n)
    def fd(a):
        while par[a] != a: par[a] = par[par[a]]; a = par[a]
        return a
    W_ = cnt.copy(); S1g = S1.copy(); S2g = S2.copy()
    def mstat(g): m = S1g[g] / max(W_[g], 1); return m, float(np.sqrt(max(S2g[g] / max(W_[g], 1) - (m ** 2).sum(), 0) / dim))
    def mspread(W, S1_, S2_): m = S1_ / W; return float(np.sqrt(max(S2_ / W - (m ** 2).sum(), 0) / dim))
    blen = {}; bcon = {}
    for (a, b), c_, m_ in zip(E, ec, emed): blen[(int(a), int(b))] = int(c_); bcon[(int(a), int(b))] = float(m_)
    veto = dict(cont=0, stat=0)
    if len(E):
        cand = [(i, int(a), int(b)) for i, (a, b) in enumerate(E) if core[a] and core[b]]
        dd = [float(np.linalg.norm(S1[a] / cnt[a] - S1[b] / cnt[b])) for _, a, b in cand]
        order = np.argsort(dd)
        # group boundary length / contrast bookkeeping: recomputed lazily from the atom-pair table
        for j in order:
            _, a, b = cand[j]; ra, rb = fd(a), fd(b)
            if ra == rb: continue
            ma, sa = mstat(ra); mb, sb = mstat(rb)
            d = float(np.linalg.norm(ma - mb)) / np.sqrt(dim); base = max(sa, sb, RP['HF'])
            sm_ = mspread(W_[ra] + W_[rb], S1g[ra] + S1g[rb], S2g[ra] + S2g[rb])
            if d > RP['KH'] * base or sm_ > RP['KG'] * base: veto['stat'] += 1; continue
            # good-continuation veto over the whole current group boundary between ra and rb
            ln = 0; cs = []
            for q, c_ in blen.items():
                r0, r1 = fd(q[0]), fd(q[1])
                if (r0 == ra and r1 == rb) or (r0 == rb and r1 == ra): ln += c_; cs += [bcon[q]] * c_
            dmin = 2 * np.sqrt(min(W_[ra], W_[rb]) / np.pi)
            if ln >= RP['LC'] and ln >= RP['CF'] * dmin and np.median(cs) >= RP['CT'] * cmed:
                veto['cont'] += 1; continue
            par[rb] = ra; W_[ra] += W_[rb]; S1g[ra] += S1g[rb]; S2g[ra] += S2g[rb]
    # ---- 4. mixed atoms -> best adjacent group by own-px histogram in a local ring
    roots = np.array([fd(x) for x in range(n)])
    glab = roots[lab]; nmix = 0; k5 = np.ones((2 * RP['RING'] + 1, 2 * RP['RING'] + 1), np.uint8)
    for x in np.nonzero(~core)[0]:
        if roots[x] != x: continue
        nb = set()
        for (a, b) in blen:
            if a == x: nb.add(int(roots[b]))
            elif b == x: nb.add(int(roots[a]))
        nb.discard(x)
        if not nb: continue
        ms = lab == x; ys, xs = np.nonzero(ms)
        y0, y1, x0, x1 = max(0, ys.min() - RP['RING']), min(h, ys.max() + RP['RING'] + 1), max(0, xs.min() - RP['RING']), min(w, xs.max() + RP['RING'] + 1)
        ring = cv2.dilate(ms[y0:y1, x0:x1].astype(np.uint8), k5) > 0
        ua = TX.tou(H0[x, :nc], H0[x, nc:]); best = (9.0, None)
        for g_ in nb:
            rg = ring & (glab[y0:y1, x0:x1] == g_)
            if rg.sum() < 4: continue
            X = F[y0:y1, x0:x1][rg]; ub = TX.tou(X[:, :nc].sum(0), X[:, nc:].sum(0)); d = float(_hell(ua, ub))
            if d < best[0]: best = (d, g_)
        if best[1] is not None and best[0] <= RP['KA']:
            roots[roots == x] = best[1]; glab[ms] = best[1]; nmix += 1
    ur, hl = np.unique(roots, return_inverse=True); hypl = hl[lab].astype(np.int32); nh = len(ur)
    # ---- 5. border ownership per hypothesis pair (T-junctions: atom boundaries of one side ending on the shared contour)
    own = {}
    hp = np.concatenate([hypl[:, :-1].ravel(), hypl[:-1, :].ravel()]); hq = np.concatenate([hypl[:, 1:].ravel(), hypl[1:, :].ravel()])
    ab = (pa != pb)   # atom boundary px pairs
    hk = hp != hq
    if hk.any():
        A_ = np.minimum(hp[hk], hq[hk]); B_ = np.maximum(hp[hk], hq[hk]); kk = A_.astype(np.int64) * 10000 + B_
        u2, c2 = np.unique(kk, return_counts=True)
        # interior atom boundaries touching the contour: atom-boundary px pairs inside one hypothesis adjacent to a hypothesis boundary
        hb = np.zeros((h, w), bool); hb[:, :-1] |= hypl[:, :-1] != hypl[:, 1:]; hb[:, 1:] |= hypl[:, :-1] != hypl[:, 1:]
        hb[:-1] |= hypl[:-1] != hypl[1:]; hb[1:] |= hypl[:-1] != hypl[1:]
        ib = np.zeros((h, w), bool); m1 = (lab[:, :-1] != lab[:, 1:]) & (hypl[:, :-1] == hypl[:, 1:]); ib[:, :-1] |= m1; ib[:, 1:] |= m1
        m2 = (lab[:-1] != lab[1:]) & (hypl[:-1] == hypl[1:]); ib[:-1] |= m2; ib[1:] |= m2
        tj = ib & cv2.dilate(hb.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ~hb
        tjc = np.bincount(hypl[tj], minlength=nh)
        for kk_, c_ in zip(u2, c2):
            a, b = int(kk_ // 10000), int(kk_ % 10000)
            own[(a, b)] = dict(len=int(c_), tj=(int(tjc[a]), int(tjc[b])))
    info = dict(natoms=int(n), ncore=int(core.sum()), nh=int(nh), nmix=nmix, veto=veto)
    return dict(hyp=hypl, nh=nh, atoms=S, own=own, U=U, G=G, info=info, core=core)
