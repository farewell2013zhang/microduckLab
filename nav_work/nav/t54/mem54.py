"""t54/mem54.py: STATIC SCENE DEPTH MEMORY (design 055 §100, T54 phase 1). Offline, CPU, no NN, no monocular depth.

Assume static. Every processed frame r gives a per-pixel inverse-depth OBSERVATION from multi-frame motion parallax with the known (emulated,
pose45 'e') ego motion: the same normal-flow series as the detector (core51.frame_rel: 20 lags +-1..30 frames, sensor rotation pre-warp +
per-lag rotation residual) BUT on the normal flow BEFORE the image rotation-residual fit (D0: that fit absorbs the parallax, gains
biased to ~0; found in the first phase-1 run), with the sensor rotation error in the tolerance; the same exact static model u_k = rho S_k / (1 + rho Tz_k) and tolerance tau as con53.maps. The cost curve
over the gain grid gives rho_o and an interval (chi^2 <= min + DCHI). Only STATIC-CONSISTENT and INFORMATIVE pixels are observations
(no contradiction, mean z^2 <= ZOK, >= NVMIN valid lags on both sides, one contiguous narrow interval).
Memory = world points (pose45 'e' world frame; its yaw drift is why points are re-anchored on every fused observation and forgotten when not
refreshed): X, depth std sd, n (independent consistent observations, >= DTIND s apart), tf, tl, nbad.
Update per observation pixel against the memory's front-most point at that pixel (z-buffer):
  consistent  -> Kalman fusion in the current view's inverse depth; point re-anchored on the current pixel ray;
  FARTHER (see-through: the memory surface is gone; all obs in 3x3 farther) -> nbad += 1, deleted at NBAD (moved object forgotten);
  NEARER (something in front: new occluder or mover) -> new candidate, the memory point is kept (occluded, not contradicted);
  no memory   -> new candidate.
Candidates become CONFIRMED with n >= NC over >= TSPAN s; unconfirmed after TCAND s -> deleted (a mover never stays consistent at one
world place; a mover that STOPS becomes static memory and is forgotten by see-through when it leaves). Points not refreshed for TF s ->
deleted. Points of one pixel consistent with the front-most one are merged into it.
Render (prior for frame r): confirmed points z-buffered; per pixel interval [lo, hi] = min/max of (rho -+ 2 sigma) over the
neighbourhood (radius by age: misalignment from pose drift) -> known / unknown (NaN). Depth (occlusion) edge = hi/lo spread of the
front-most rho in the neighbourhood > EDGER.
Free space: rays of observations carve 5 cm voxels (last time seen free); free_at() tells whether a 3D point lies in space seen empty
(evidence that something NEW is there) or not (unknown). Unknown is never evidence."""
import sys, numpy as np, cv2
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
sys.path[:0] = [f'{N}/seg44', f'{N}/t53/e51']
import ref46 as M, core51 as C
H, W = M.H, M.W; KH = M.KH; KI = np.linalg.inv(KH)
XX, YY = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
MP = dict(RHOMAX=12.5, NG=56, KAP=0.3, TRUNC=3.0, ZC=3.0, DMIN=2.0, MINV=4, NVMIN=8, NSIDE=2, ZOK=1.0, DCHI=4.0, RELO=0.6, ABSO=0.12,
          SFLOOR=0.05, SMFLOOR=0.04, KC=2.5, NC=3, TSPAN=0.5, DTIND=0.25, TCAND=4.0, TF=30.0, NBAD=2, AGEB=(5.0, 15.0), AGER=(1, 2, 4),
          EDGER=1.5, VOX=0.05, BND=((-9, 9), (-9, 9), (-0.3, 2.7)), TFREE=30.0, ROT0=0.2, JIT=0.003, CARVE=1500, NMAX=400000)


def grid():
    return np.concatenate([[0.0], np.geomspace(0.03, MP['RHOMAX'], MP['NG'] - 1)]).astype(np.float32)


def tz_of(clip, F):
    return np.array([float((clip.rel(F['r'], int(k))[0].T @ clip.rel(F['r'], int(k))[1])[2]) for k in F['ks']], np.float32)


_RC = M.rot_correct
def _rc_keep(F, iters=4):
    F['D0'] = F['D'].copy(); _RC(F, iters)   # D0 = normal flow BEFORE the per-lag rotation residual fit (that fit absorbs parallax)


def build_F(clip, r, cache=None):
    M.rot_correct = _rc_keep
    try: F = C.frame_rel(clip, r, C.raw(clip, r, cache, False), cache)
    finally: M.rot_correct = _RC
    F['sig'] = M.P['SIG0'] + M.P['SIGK'] * np.sqrt(np.abs(np.asarray(F['lag'], np.float32)))
    return F


def rot_noise(clip, F):
    """per-lag std (half px) of the SENSOR rotation error between r and k (pose45 'e': play 0.2 deg AR(1), encoder 0.088 deg, stamp
    jitter 2 ms x turn rate), both frames: sqrt(2) x sqrt(ROT0^2 + (JIT x |w|)^2) deg x f"""
    w = np.abs(clip.Z['we']); r = F['r']; ks = np.asarray(F['ks'])
    d2 = MP['ROT0'] ** 2 + (MP['JIT'] * w[r]) ** 2 + MP['ROT0'] ** 2 + (MP['JIT'] * w[ks]) ** 2
    return (np.sqrt(d2) * np.pi / 180 * KH[0, 0]).astype(np.float32)


def cost(clip, F, raw=False):
    """con53.maps cost curve (same model / tolerance / truncation) on textured px with >= MINV valid lags.
    Returns dict ys xs C (G,P) nv D S Vp base2 Tz lag and T53n's neighbour-allowed gain range (con53 rule d)."""
    G = grid(); V = F['V']
    sel = F['tex'] & (V.sum(0) >= MP['MINV']); ys, xs = np.nonzero(sel); P = len(xs)
    D = F['D0' if raw else 'D'][:, ys, xs].astype(np.float32); S = F['S'][:, ys, xs].astype(np.float32); Vp = V[:, ys, xs]
    FMp = F['FM'][:, ys, xs].astype(np.float32); sig = np.asarray(F['sig'], np.float32); Tz = tz_of(clip, F)
    if raw: sig = np.sqrt(sig ** 2 + rot_noise(clip, F) ** 2)   # no image rotation fit: sensor rotation error is in the tolerance
    base2 = sig[:, None] ** 2 + (M.P['REL'] * FMp) ** 2; nv = np.maximum(Vp.sum(0), 1)
    Cc = np.empty((len(G), P), np.float32)
    for gi, g in enumerate(G):
        den = 1.0 + g * Tz[:, None]; mdl = np.where(den > 0.05, g * S / np.maximum(den, 0.05), 1e4)
        z2 = np.minimum((D - mdl) ** 2 / (base2 + (MP['KAP'] * mdl) ** 2), MP['TRUNC'] ** 2)
        Cc[gi] = (z2 * Vp).sum(0) / nv
    gfree = np.argmin(Cc, 0); rho_f = G[gfree]
    R = 4; kr = np.ones((2 * R + 1, 2 * R + 1), np.uint8); kr[R - 1:R + 2, R - 1:R + 2] = 0; big = np.float32(1e6)
    mx = np.full((H, W), -big, np.float32); mx[ys, xs] = rho_f; mn = np.full((H, W), big, np.float32); mn[ys, xs] = rho_f
    nmax = cv2.dilate(mx, kr)[ys, xs]; nmin = cv2.erode(mn, kr)[ys, xs]; has = nmax > -big / 2
    lo = np.where(has, nmin / 1.5, 0.0); hi = np.where(has, nmax * 1.5, MP['RHOMAX']); lo = np.where(has & (nmin <= G[1]), 0.0, lo)
    return dict(ys=ys, xs=xs, C=Cc, nv=nv, D=D, S=S, Vp=Vp, base2=base2, Tz=Tz, lag=np.asarray(F['lag']), gfree=gfree,
                nlo=np.clip(lo, 0, MP['RHOMAX']).astype(np.float32), nhi=np.clip(hi, 0, MP['RHOMAX']).astype(np.float32))


def residual_flags(CC, rho):
    """con53 contradiction flag (one sign beyond ZC tau and DMIN on >= 3 lags of one side reaching |lag| >= 4, glitch excluded) for gain rho"""
    D, S, Vp, Tz, lag = CC['D'], CC['S'], CC['Vp'], CC['Tz'], CC['lag']
    den = 1.0 + rho[None] * Tz[:, None]; mdl = np.where(den > 0.05, rho[None] * S / np.maximum(den, 0.05), 1e4)
    tau = np.sqrt(CC['base2'] + (MP['KAP'] * mdl) ** 2); e = np.where(Vp, D - mdl, 0.0)
    big_ = Vp & (np.abs(e) >= MP['ZC'] * tau) & (np.abs(e) >= MP['DMIN']); sres = {}
    for sd in (-1, 1):
        js = np.nonzero(np.sign(lag) == sd)[0]
        if not len(js): sres[sd] = np.zeros(len(rho), np.int8); continue
        pos = big_[js] & (e[js] > 0); neg = big_[js] & (e[js] < 0); npos, nneg = pos.sum(0), neg.sum(0)
        far = np.abs(lag[js])[:, None] >= 4; fp, fn = (pos & far).any(0), (neg & far).any(0)
        sres[sd] = np.where((npos >= 3) & fp & (nneg <= 0.25 * npos), 1, np.where((nneg >= 3) & fn & (npos <= 0.25 * nneg), -1, 0)).astype(np.int8)
    return ((sres[-1] != 0) | (sres[1] != 0)) & ~((sres[-1] != 0) & (sres[-1] == sres[1]))


def observe(clip, F, CC=None):
    """per-pixel static inverse-depth observations: dict ys xs rho sig lo hi (informative, static-consistent px only) + CC"""
    CC = CC or cost(clip, F, raw=True); G = grid(); Cc, nv = CC['C'], CC['nv']
    chi = Cc * nv[None]; cmin = chi.min(0); ok = chi <= cmin[None] + MP['DCHI']
    gi = np.arange(len(G))[:, None]
    ilo = np.where(ok, gi, 999).min(0); ihi = np.where(ok, gi, -1).max(0)
    contig = ok.sum(0) == (ihi - ilo + 1)
    rho = G[CC['gfree']]; lo = G[ilo]; hi = G[ihi]
    lag = CC['lag']; Vp = CC['Vp']
    nb = Vp[lag < 0].sum(0); na = Vp[lag > 0].sum(0)
    con = residual_flags(CC, rho)
    good = (~con & (cmin / nv <= MP['ZOK']) & (nv >= MP['NVMIN']) & (np.minimum(nb, na) >= MP['NSIDE']) & contig
            & (hi - lo <= np.maximum(MP['RELO'] * rho, MP['ABSO'])) & (hi < MP['RHOMAX']))
    sig = np.maximum((hi - lo) / 4.0, MP['SFLOOR'] * rho + 0.01)
    i = np.nonzero(good)[0]
    return dict(ys=CC['ys'][i], xs=CC['xs'][i], rho=rho[i], sig=sig[i], lo=lo[i], hi=hi[i], CC=CC)


class Memory:
    def __init__(self, clip):
        self.clip = clip; self.X = np.zeros((0, 3), np.float32)
        for k in ('sd', 'n', 'tf', 'tl', 'tc', 'nbad', 'tb'): setattr(self, k, np.zeros(0, np.float32))
        (x0, x1), (y0, y1), (z0, z1) = MP['BND']; v = MP['VOX']
        self.vo = np.array([x0, y0, z0], np.float32); self.vs = np.array([round((x1 - x0) / v), round((y1 - y0) / v), round((z1 - z0) / v)])
        self.free = np.full(tuple(self.vs), -1e9, np.float32); self.stats = {}

    # ------------------------------------------------------------------ geometry
    def cam(self, r):
        return self.clip.R[r].astype(np.float32), self.clip.C[r].astype(np.float32)

    def project(self, r, idx=None):
        R, Cc = self.cam(r); X = self.X if idx is None else self.X[idx]
        Xc = (X - Cc) @ R; z = Xc[:, 2]; zz = np.maximum(z, 1e-6)
        u = KH[0, 0] * Xc[:, 0] / zz + KH[0, 2]; v = KH[1, 1] * Xc[:, 1] / zz + KH[1, 2]
        x = np.rint(u).astype(np.int32); y = np.rint(v).astype(np.int32)
        ok = (z > 0.02) & (x >= 0) & (x < W) & (y >= 0) & (y < H)
        return x, y, z, ok

    def backproject(self, r, xs, ys, rho):
        R, Cc = self.cam(r); p = np.stack([xs, ys, np.ones_like(xs)], 1).astype(np.float32) @ KI.T.astype(np.float32)
        return (p / np.maximum(rho, 1e-3)[:, None]) @ R.T + Cc

    def zbuf(self, r, sel):
        """front-most point per pixel among points sel (bool). Returns (pix flat index -> point index) arrays, rho of winners"""
        x, y, z, ok = self.project(r); i = np.nonzero(ok & sel)[0]
        if not len(i): return np.zeros(0, np.int64), np.zeros(0, np.int64), (x, y, z, ok)
        pix = y[i].astype(np.int64) * W + x[i]; o = np.lexsort((z[i], pix)); pix, i = pix[o], i[o]
        first = np.ones(len(pix), bool); first[1:] = pix[1:] != pix[:-1]
        return pix[first], i[first], (x, y, z, ok)

    def conf(self):
        return (self.n >= MP['NC']) & (self.tl - self.tf >= MP['TSPAN'])

    # ------------------------------------------------------------------ update
    def _add(self, X, sd, t):
        k = len(X)
        self.X = np.concatenate([self.X, X.astype(np.float32)]); self.sd = np.concatenate([self.sd, sd.astype(np.float32)])
        for a, v in (('n', 1.0), ('tf', t), ('tl', t), ('tc', t), ('nbad', 0.0), ('tb', -1e9)):
            setattr(self, a, np.concatenate([getattr(self, a), np.full(k, v, np.float32)]))

    def _keep(self, m):
        for a in ('X', 'sd', 'n', 'tf', 'tl', 'tc', 'nbad', 'tb'): setattr(self, a, getattr(self, a)[m])

    def update(self, r, ob):
        t = float(self.clip.T[r]); P = len(ob['rho']); st = dict(nobs=P)
        pixo = ob['ys'].astype(np.int64) * W + ob['xs']
        wp, wi, (x, y, z, ok) = self.zbuf(r, np.ones(len(self.n), bool))
        # merge duplicates: points on a winner's pixel consistent with the winner fold into it
        if len(wi):
            i_all = np.nonzero(ok)[0]; pix_all = y[i_all].astype(np.int64) * W + x[i_all]
            pos = np.searchsorted(wp, pix_all); pos = np.minimum(pos, len(wp) - 1); hit = wp[pos] == pix_all
            j = i_all[hit]; w = wi[pos[hit]]; nw = j != w
            j, w = j[nw], w[nw]
            rj, rw = 1 / z[j], 1 / z[w]; sj = self.sd[j] * rj ** 2; sw = self.sd[w] * rw ** 2
            same = np.abs(rj - rw) <= MP['KC'] * np.sqrt(sj ** 2 + sw ** 2)
            j, w = j[same], w[same]
            if len(j):
                np.maximum.at(self.n, w, self.n[j]); np.minimum.at(self.tf, w, self.tf[j])   # winner keeps the best history
                keep = np.ones(len(self.n), bool); keep[j] = False
                st['merged'] = int(len(j)); remap = np.cumsum(keep) - 1
                self._keep(keep); wi = remap[wi]
                x, y, z, ok = self.project(r)
        # associate observations with the front-most memory point of their pixel
        pos = np.searchsorted(wp, pixo) if len(wp) else np.zeros(P, np.int64); pos = np.minimum(pos, max(len(wp) - 1, 0))
        has = (len(wp) > 0) & (wp[pos] == pixo) if len(wp) else np.zeros(P, bool)
        j = np.where(has, wi[pos] if len(wi) else 0, -1)
        rm = np.where(has, 1 / np.maximum(z[np.maximum(j, 0)], 1e-6), 0.0) if len(z) else np.zeros(P)
        sm = np.where(has, np.maximum(self.sd[np.maximum(j, 0)] * rm ** 2, MP['SMFLOOR'] * rm), 1.0) if len(z) else np.ones(P)
        so = ob['sig']; ro = ob['rho']; tol = MP['KC'] * np.sqrt(so ** 2 + sm ** 2)
        cons = has & (np.abs(ro - rm) <= tol); farther = has & (ro < rm - tol); nearer = has & (ro > rm + tol)
        # see-through only if every obs in the 3x3 neighbourhood is farther (edge misalignment is not see-through)
        if farther.any():
            him = np.zeros((H, W), np.float32); him[ob['ys'], ob['xs']] = ob['hi']
            nh = cv2.dilate(him, np.ones((3, 3), np.uint8))[ob['ys'], ob['xs']]
            farther &= nh < rm - tol
            jb = np.unique(j[farther]); jb = jb[t - self.tb[jb] >= MP['DTIND']]
            self.nbad[jb] += 1; self.tb[jb] = t
        # Kalman fusion (one obs per point: the first pixel mapping to it)
        jc = np.nonzero(cons)[0]
        if len(jc):
            jj = j[jc]; u, k1 = np.unique(jj, return_index=True); jc = jc[k1]; jj = jj[k1]
            w1, w2 = 1 / so[jc] ** 2, 1 / sm[jc] ** 2; rn = (ro[jc] * w1 + rm[jc] * w2) / (w1 + w2); sn = np.sqrt(1 / (w1 + w2))
            sn = np.maximum(sn, MP['SMFLOOR'] * rn)
            self.X[jj] = self.backproject(r, ob['xs'][jc], ob['ys'][jc], rn); self.sd[jj] = sn / np.maximum(rn, 1e-3) ** 2
            ind = t - self.tc[jj] >= MP['DTIND']; self.n[jj[ind]] += 1; self.tc[jj[ind]] = t; self.tl[jj] = t
            self.nbad[jj] = np.maximum(self.nbad[jj] - 1, 0)
        st.update(cons=int(cons.sum()), farther=int(farther.sum()), nearer=int(nearer.sum()), new=int((~has).sum()))
        # new candidates: no memory point at the pixel, or something nearer than it
        nw = (~has) | nearer
        if nw.any():
            rho = ro[nw]; self._add(self.backproject(r, ob['xs'][nw], ob['ys'][nw], rho), np.maximum(so[nw], MP['SMFLOOR'] * rho) / np.maximum(rho, 1e-3) ** 2, t)
        # forget: see-through NBAD times, unconfirmed candidates after TCAND, anything not refreshed for TF
        cf = self.conf()
        keep = (self.nbad < MP['NBAD']) & (cf | (t - self.tf <= MP['TCAND'])) & (t - self.tl <= MP['TF'])
        if keep.sum() > MP['NMAX']: keep &= self.tl >= np.sort(self.tl[keep])[-MP['NMAX']]
        st['deleted'] = int((~keep).sum()); self._keep(keep)
        self.carve(r, ob, t); st['npts'] = len(self.n); st['nconf'] = int(self.conf().sum()); self.stats = st
        return st

    # ------------------------------------------------------------------ free space
    def vidx(self, X):
        v = np.floor((X - self.vo) / MP['VOX']).astype(np.int64)
        ok = (v >= 0).all(1) & (v < self.vs).all(1); return v, ok

    def carve(self, r, ob, t):
        P = len(ob['rho'])
        if not P: return
        i = np.arange(P)
        if P > MP['CARVE']: i = np.random.default_rng(r).choice(P, MP['CARVE'], replace=False)
        rho = ob['rho'][i]; d = 1 / np.maximum(rho, 1e-3); sd = ob['sig'][i] / np.maximum(rho, 1e-3) ** 2
        dend = np.minimum(d - np.maximum.reduce([3 * sd, 0.08 * d, np.full_like(d, 0.05)]), 6.0)
        R, Cc = self.cam(r); p = np.stack([ob['xs'][i], ob['ys'][i], np.ones(len(i))], 1).astype(np.float32) @ KI.T.astype(np.float32) @ R.T
        s = np.arange(0.08, 6.0, 0.04, dtype=np.float32)
        m = s[None] <= dend[:, None]; a, b = np.nonzero(m)
        X = Cc + p[a] * s[b][:, None]; v, ok = self.vidx(X); v = v[ok]
        self.free[v[:, 0], v[:, 1], v[:, 2]] = t

    def free_at(self, r, xs, ys, rho, t=None):
        """True where the 3D point (pixel, inverse depth) lies in voxels seen FREE within TFREE s (centre and its 6 neighbours)"""
        t = float(self.clip.T[r]) if t is None else t
        X = self.backproject(r, xs.astype(np.float32), ys.astype(np.float32), rho); v0, ok = self.vidx(X); res = ok.copy()
        for dv in ((0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
            v = np.clip(v0 + np.array(dv), 0, self.vs - 1); res &= t - self.free[v[:, 0], v[:, 1], v[:, 2]] <= MP['TFREE']
        return res

    # ------------------------------------------------------------------ render
    def render(self, r):
        """prior images for frame r: lo, hi (inverse depth interval, NaN = unknown), rc (front-most rho, NaN), sc (its sigma), edge (bool)"""
        t = float(self.clip.T[r]); cf = self.conf(); age = t - self.tl
        lo = np.full((H, W), np.inf, np.float32); hi = np.full((H, W), -np.inf, np.float32)
        rc = np.full((H, W), np.nan, np.float32); sc = np.full((H, W), np.nan, np.float32)
        rmax = np.full((H, W), -np.inf, np.float32); rmin = np.full((H, W), np.inf, np.float32)
        bins = [(age <= MP['AGEB'][0]), (age > MP['AGEB'][0]) & (age <= MP['AGEB'][1]), age > MP['AGEB'][1]]
        for b, rad in zip(bins, MP['AGER']):
            wp, wi, (x, y, z, ok) = self.zbuf(r, cf & b)
            if not len(wp): continue
            yy, xx = wp // W, wp % W; rr = 1 / z[wi]; ss = np.maximum(self.sd[wi] * rr ** 2, MP['SMFLOOR'] * rr)
            l = np.full((H, W), np.inf, np.float32); h = np.full((H, W), -np.inf, np.float32); l[yy, xx] = np.maximum(rr - 2 * ss, 0); h[yy, xx] = rr + 2 * ss
            k = np.ones((2 * rad + 1,) * 2, np.uint8)
            lo = np.minimum(lo, cv2.erode(l, k)); hi = np.maximum(hi, cv2.dilate(h, k))
            a = np.full((H, W), -np.inf, np.float32); a[yy, xx] = rr; bmin = np.full((H, W), np.inf, np.float32); bmin[yy, xx] = rr
            rmax = np.maximum(rmax, cv2.dilate(a, k)); rmin = np.minimum(rmin, cv2.erode(bmin, k))
            upd = np.isnan(rc[yy, xx]) | (rr > rc[yy, xx]); rc[yy[upd], xx[upd]] = rr[upd]; sc[yy[upd], xx[upd]] = ss[upd]
        known = np.isfinite(lo) & np.isfinite(hi)
        lo = np.where(known, lo, np.nan); hi = np.where(known, hi, np.nan)
        edge = known & (rmax > MP['EDGER'] * np.maximum(rmin, 0.05)) & (rmax - rmin > 0.1)
        return dict(lo=lo, hi=hi, rc=rc, sc=sc, edge=edge, known=known)
