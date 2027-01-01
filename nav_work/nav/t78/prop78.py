"""t78/prop78.py = t77/prop77.py + T78 item 1a (COV: region-level cover test, cov78.cover_test, confirms SCV scale proposals;
verdict no = all adjacent regions explained by the static law and nothing cut -> proposal flagged covrej, dropped from linking when COV=1;
lam / cov per proposal written to PLOG for hold78 GLS).
t76/prop76.py = t75/prop75.py + T76 changes (design 055 §126): no-height-limit mirror reflection test (directly below, similar width,
horizontal motion in sync, any distance); own-shadow test (below / adjacent to a mover, darker than the floor around it, texture continues
through it) and own-shadow atom stripping (OSS); lags 4 / 8 / 16 (no lag 2: uniform movers); one-sided motion (start / stop / entering view)
only with consistent long-lag growth on that side + cover / reveal of the background along the leading / trailing edge (no size-change
evidence anywhere: user 2026-12-31, only centre displacement counts); STRIDE (full-frame stage every STRIDE frames) for speed.
Original doc: t75/prop75.py SET TAG [TAG ...]: T75 detector proposals = big single-frame region hypotheses -> joint correspondence -> STRICT proposals
(design 055 §125). Env IN = detector chunk dir (t61e C12_S3+S4 format), OUT = output chunk dir (proposal objects added with ids ID0 + n),
PP = 'K=V,...', PLOG = jsonl (one line per proposal track + one 'rej' summary per tag), DBG75 = pkl of WATCH frames, WATCH = 'tag:g0-g1;...',
CANDLOG = jsonl of every candidate with its verdict (for the proposal check per false kind).

Per frame g, once for the whole image at half res:
1. REGIONS: reg75.hyp = tex69 atoms + big hypotheses (large-scale texture statistics, good-continuation veto, mixed atoms by own colours).
2. MATCHING (lags LAGS, ego rotation warp): every atom AND every big hypothesis is one column (interior px + boundary band, weighted by the
   local colour gradient; px with no gradient carry no displacement evidence and are skipped). Integer shifts [-D, D]^2, Lab distance / tau.
3. STATIC LAW per column with a depth per column (prop74), common ego residual shift per lag; joint mover law (constant image velocity
   relative to static) over all lags -> E (static - mover cost per lag), moving if E >= EM on both sides, no static lag.
4. JOINT CORRESPONDENCE: a hypothesis that moves as a whole is a candidate (its atoms may be untestable alone: textured ball); adjacent
   moving atoms / hypotheses with agreeing laws merge into one candidate (the boundaries between them are 'interior' by motion).
5. STRICT checks per candidate (all must pass; unknown is never evidence):
   a. cheap: area, border perimeter share, not a detector object, NOT A REFLECTION / OWN SHADOW of an object above it (directly below,
      x-overlap, adjacent), texture-noise baseline (E clearly above the E of same-texture atoms around it), border + periodic texture.
   b. crop matching over lags VL (+-2, +-4, +-8): static law with depth over a WIDE range (rho 0..RHOEXT incl. very near surfaces) must NOT
      explain it at any lag; the best match must be unique; the displacement relative to static must GROW with lag in one direction
      (opposite on the two sides, |d_8| > |d_4| > |d_2|) - bounded sway is rejected; constant-velocity residual small.
   c. see-through: the high-passed log luminance inside the candidate matches the static position in the other frames (a shadow / light
      change: texture continues through it) -> rejected.
6. Tracks of >= TMIN frames with a consistent direction become new detector objects (then oos72 -> dedupe -> hold72)."""
import sys, os, glob, pickle, json, time
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
sys.path.insert(0, f'{N}/t66'); sys.path.insert(0, f'{N}/t72'); sys.path.insert(0, f'{N}/t69'); sys.path.insert(0, f'{N}/t78')
import common61b as C, bg66 as BG, tex69 as TX, reg75 as RG
sys.path.insert(0, f'{N}/t78'); import cov78 as CV
import numpy as np, cv2
H, W = C.H, C.W
PP = dict(LAGS=(-8, -4, 4, 8), VL=(-16, -8, -4, 4, 8, 16), RM16=10, SLK=8, STRIDE=2, RFXC=0.15, OSH=1, OSD=0.85, OSN=0.4, OSS=1, ONE=1, CRV=0.6, ONEN=3, D=7, RSW=4, NRHO=11, RHOX=1.25, CAP=3.0, BW=0.5, MINR=8, M1=0.15, M2=0.35, M2M=0.12,
          UQ=0.25, VIS=0.8, STOL=0.5, OFF=1.5, PMIN=40, VMIN=0.375, GT=0.35, GF=0.3, BMAX=0.3, AMAX=0.15, HMAX=0.2, OVL=0.3, OVL0=2.0,
          TMIN=4, ID0=60000, BPER=0.25, TAU0=3.0, LINKD=6.0, GR0=4.0, WSEL=0.15, WMIN=4.0, VMAX=2.0, VSTEP=0.25, VS0=0.25, VUQ=0.6,
          EM=0.15, ESIDE=0.5,
          # strict
          RHOEXT=16.0, NRHOV=41, SMAX=40, RM4=5, RM8=7, ETAV=0.2, UQV=0.0, GROW=1.3, GROWA=1.5, COSD=0.6, VRES=1.0, VRESF=0.3,
          NCC0=0.6, HPS=0.02, KB=1.5, RINGF=3.0, DSIM=1.2, RFX=0.4, RFG=1e9, PERI=0.5, BTOUCH=1, TCOS=0.3, ATOMS=1,
          # T77 (design 055 §127): item 1 EIN interior-only column evidence for low-texture atoms, TL track linking by frames spanned;
          # item 2 SCV scale-as-motion in verify, HUG verified growing track not killed by the area cap, PRS periodicity of the surroundings
          EIN=0, TL=0, TSPAN=3, TN=2, TGAP=16, SCV=0, SCN=9, SCR=0.3, SCW=3, SMIN=0.04, HUG=0, HUGF=4.0, PRS=0, EMI=0.1,
          # SCV static PLANE law (parent decision 2026-12-31 option a): SPL=2 surrounding-surface homography from the image (1: pose-plane grid, failed on yard), SCC=1 old outline cover test (off)
          SPL=2, SCC=0, COV=0, PLR=17, PLL=5, PLN=600, PLF=9, PLS=1, HWIN=1.0, HMIN=30, HINL=0.3, HTH=1.0, HTHK=0.1)
for kv in [x for x in os.environ.get('PP', '').split(',') if x]:
    k, v = kv.split('=')
    if k in PP and not isinstance(PP[k], tuple): PP[k] = type(PP[k])(float(v))
WW, WH = W // 2, H // 2
ST = dict(frames=0, cols=0, hyps=0, moving=0, cands=0, props=0, tracks=0, track_frames=0, t=0.0, t_reg=0.0, t_match=0.0, t_ver=0.0)
REJ = {}
_HL = {}; _HP = {}


def half_lab(clip, f):
    k = (clip.tag, f)
    if k not in _HL:
        if len(_HL) > 30: _HL.pop(next(iter(_HL)))
        _HL[k] = cv2.resize(BG.blab(clip, f), (WW, WH), interpolation=cv2.INTER_AREA)
    return _HL[k]


def half_hp(clip, f):
    """high-passed log luminance (see-through / shadow test: multiplicative light changes cancel)"""
    k = (clip.tag, f)
    if k not in _HP:
        if len(_HP) > 30: _HP.pop(next(iter(_HP)))
        L = np.log(half_lab(clip, f)[..., 0] + 8.0); _HP[k] = (L - cv2.GaussianBlur(L, (0, 0), 2.0)).astype(np.float32)
    return _HP[k]


def adjacency(lab):
    a = np.concatenate([np.stack([lab[:, :-1].ravel(), lab[:, 1:].ravel()], 1), np.stack([lab[:-1].ravel(), lab[1:].ravel()], 1)])
    a = a[a[:, 0] != a[:, 1]]; a = np.sort(a, 1)
    if not len(a): return {}
    u, c = np.unique(a, axis=0, return_counts=True)
    return {(int(i), int(j)): int(k) for (i, j), k in zip(u, c)}


def rej(why): REJ[why] = REJ.get(why, 0) + 1


def lookup(Cc, px, py, D, tol):
    """cost at fractional grid position (min over the +-tol neighbourhood), CAP outside the grid"""
    out = np.full(px.shape, PP['CAP']); s_ = int(np.ceil(tol))
    for ddy in range(-s_, s_ + 1):
        for ddx in range(-s_, s_ + 1):
            if np.hypot(ddx, ddy) > tol + 1e-6: continue
            ix = np.rint(px).astype(int) + ddx; iy = np.rint(py).astype(int) + ddy; ok = (np.abs(ix) <= D) & (np.abs(iy) <= D)
            v = np.full(px.shape, PP['CAP']); rr = np.broadcast_to(np.arange(Cc.shape[1])[:, None], px.shape) if px.ndim == 2 else np.arange(Cc.shape[1])
            v[ok] = Cc[((iy + D) * (2 * D + 1) + (ix + D))[ok], rr[ok]]; out = np.minimum(out, v)
    return out


def warp_maps(clip, g, h, x0, y0, w_, h_, R):
    """rotation warp of frame h into g over the half-res box [x0 - R, x0 + w_ + R) x [y0 - R, y0 + h_ + R)"""
    Rr, t = clip.rel(g, h); K = C.M.KH; A = K @ Rr @ np.linalg.inv(K)
    xp, yp = np.meshgrid(np.arange(x0 - R, x0 + w_ + R), np.arange(y0 - R, y0 + h_ + R))
    pp = np.stack([2 * xp.ravel() + 0.5, 2 * yp.ravel() + 0.5, np.ones(xp.size)]); q = A @ pp
    qx = ((q[0] / q[2] - 0.5) / 2).reshape(xp.shape).astype(np.float32); qy = ((q[1] / q[2] - 0.5) / 2).reshape(xp.shape).astype(np.float32)
    return qx, qy, A, K @ t


def epi_off(A, b, cx, cy, rhos):
    """half-res offset of the static position of a point (cx, cy) at inverse depth rho, relative to rho = 0"""
    pc = np.array([2 * cx + 0.5, 2 * cy + 0.5, 1.0]); q0 = A @ pc; x0 = q0[0] / q0[2]; y0 = q0[1] / q0[2]
    q1 = q0[:, None] + rhos[None] * b[:, None]
    return np.stack([(q1[0] / q1[2] - x0) / 2, (q1[1] / q1[2] - y0) / 2], 1)


def frame_stage(clip, g, pal):
    """full-frame stage: regions, column matching, laws. Returns ctx dict or None."""
    t0 = time.time(); ST['frames'] += 1
    lags = [k for k in PP['LAGS'] if 0 <= g + k < clip.n]
    if len(lags) < 3 or not any(k < 0 for k in lags) or not any(k > 0 for k in lags): return None
    im2 = cv2.resize(clip.img(g), (WW, WH), interpolation=cv2.INTER_AREA)
    R = RG.hyp(im2, pal); lab = R['atoms']['lab']; n = R['atoms']['n']; hyp = R['hyp']; nh = R['nh']; ST['t_reg'] += time.time() - t0
    P = WH * WW; labf = lab.ravel(); hypf = hyp.ravel()
    cnt = np.bincount(labf, minlength=n).astype(np.float64); hcnt = np.bincount(hypf, minlength=nh).astype(np.float64)
    # atoms per hypothesis
    a2h = np.zeros(n, int); np.maximum.at(a2h, labf, hypf)       # atoms nest in hypotheses
    hat = np.bincount(a2h, minlength=nh)
    hcols = [j for j in range(nh) if hat[j] >= 2 and hcnt[j] <= PP['HMAX'] * P]
    ncol = n + len(hcols); colmask = [None] * ncol
    k3 = np.ones((3, 3), np.uint8)
    Lg = half_lab(clip, g); gx_ = cv2.Sobel(Lg, cv2.CV_32F, 1, 0, ksize=3) / 8; gy_ = cv2.Sobel(Lg, cv2.CV_32F, 0, 1, ksize=3) / 8
    wg = np.clip(np.sqrt((gx_ ** 2 + gy_ ** 2).sum(-1)) / PP['GR0'], 0.0, 1.0).astype(np.float32).ravel()
    selp = wg >= PP['WSEL']; pidx = np.nonzero(selp)[0]; Ps = len(pidx); pos = np.full(P, -1); pos[pidx] = np.arange(Ps)
    # columns: atoms (label lab) and big hypotheses (label hyp, only hcols); interior px weight wg, band px (4-neighbour of the column,
    # outside it) weight BW x wg; vectorised
    hmap = np.full(nh, -1); hmap[hcols] = n + np.arange(len(hcols))
    def pairs(L):
        """(px, label of a 4-neighbour with a different label) unique pairs = band membership"""
        a = []; Lp = np.pad(L, 1, constant_values=-1); c0 = Lp[1:-1, 1:-1]
        for dy_, dx_ in ((0, 1), (2, 1), (1, 0), (1, 2)):
            nb = Lp[dy_:dy_ + WH, dx_:dx_ + WW]; k = (nb != c0) & (nb >= 0); a.append(np.stack([np.nonzero(k.ravel())[0], nb[k]], 1))
        a = np.concatenate(a); return np.unique(a, axis=0) if len(a) else a
    rows = []; cols = []; vals = []
    okA = cnt[labf] >= PP['MINR']; rows.append(np.nonzero(okA)[0]); cols.append(labf[okA]); vals.append(wg[okA])
    hc = hmap[hypf]; okH = hc >= 0; rows.append(np.nonzero(okH)[0]); cols.append(hc[okH]); vals.append(wg[okH])
    pa_ = pairs(lab); kA = cnt[pa_[:, 1]] >= PP['MINR']; rows.append(pa_[kA, 0]); cols.append(pa_[kA, 1]); vals.append(PP['BW'] * wg[pa_[kA, 0]])
    ph_ = pairs(hyp); hcb = hmap[ph_[:, 1]]; kH = hcb >= 0; rows.append(ph_[kH, 0]); cols.append(hcb[kH]); vals.append(PP['BW'] * wg[ph_[kH, 0]])
    rows = np.concatenate(rows); cols = np.concatenate(cols); vals = np.concatenate(vals).astype(np.float32); ks = selp[rows]
    Mc = np.zeros((Ps, ncol), np.float32); Mc[pos[rows[ks]], cols[ks]] = vals[ks]
    if PP['EIN']:
        r0_ = np.nonzero(okA)[0]; c0_ = labf[okA]; k0_ = selp[r0_]; Mi = np.zeros((Ps, n), np.float32); Mi[pos[r0_[k0_]], c0_[k0_]] = wg[r0_[k0_]]; wi = Mi.sum(0)
    PERI_ = {}
    wc = Mc.sum(0); ST['cols'] += ncol; ST['hyps'] += len(hcols)
    ys, xs = np.mgrid[0:WH, 0:WW]
    bm = np.zeros((WH, WW), bool); bm[0] = bm[-1] = True; bm[:, 0] = bm[:, -1] = True; bmf = bm.ravel()
    cid = np.concatenate([labf, hc[okH]]); pid = np.concatenate([np.arange(P), np.nonzero(okH)[0]])
    ccnt = np.bincount(cid, minlength=ncol).astype(float); cc_ = np.maximum(ccnt, 1)
    ccx = np.bincount(cid, weights=xs.ravel()[pid], minlength=ncol) / cc_; ccy = np.bincount(cid, weights=ys.ravel()[pid], minlength=ncol) / cc_
    border = np.bincount(cid, weights=bmf[pid].astype(float), minlength=ncol) / cc_
    # perimeter share on the image border: own boundary px (a 4-neighbour outside) not on the border vs own px on the border
    eA = np.zeros(P, bool); eA[pa_[:, 0]] = True; eH = np.zeros(P, bool); eH[ph_[:, 0]] = True
    pin = np.bincount(labf[eA & ~bmf], minlength=ncol).astype(float)
    hk_ = okH & eH & ~bmf; pin += np.bincount(hc[hk_], minlength=ncol)
    pim = border * ccnt; pb = pim / np.maximum(pin + pim, 1)
    D = PP['D']; sh = np.array([(dx, dy) for dy in range(-D, D + 1) for dx in range(-D, D + 1)]); ns = len(sh)
    WP = WW + 2 * D; offs = sh[:, 1] * WP + sh[:, 0]
    base = (ys.ravel()[pidx] + D) * WP + (xs.ravel()[pidx] + D); IDX = base[None, :] + offs[:, None]
    Lgs = Lg.reshape(-1, 3)[pidx]
    rhos = np.linspace(0, PP['RHOX'] * BG.BP['RHOMAX'], PP['NRHO'])
    PER = {}; t1 = time.time()
    for k in lags:
        h = g + k; qx, qy, A, b = warp_maps(clip, g, h, 0, 0, WW, WH, D)
        off = np.stack([epi_off(A, b, ccx[c], ccy[c], rhos) for c in range(ncol)])          # ncol x nrho x 2
        Lh = half_lab(clip, h); Lb = cv2.remap(Lh, qx, qy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).reshape(-1, 3)
        ivb = ((qx >= 0) & (qx <= WW - 1) & (qy >= 0) & (qy <= WH - 1)).ravel()
        Lb3 = Lb.reshape(WH + 2 * D, WW + 2 * D, 3); DS = np.empty((ns, P), np.float32); one3 = np.ones((1, 3), np.float32)
        for i_, (dx_, dy_) in enumerate(sh):
            d_ = cv2.subtract(Lb3[D + dy_:D + dy_ + WH, D + dx_:D + dx_ + WW], Lg); DS[i_] = cv2.transform(cv2.multiply(d_, d_), one3).ravel()
        DS = np.sqrt(DS[:, pidx]); IV = ivb[IDX].astype(np.float32)
        tau = max(PP['TAU0'], 2.0 * float(np.median(DS.min(0)))) if Ps else PP['TAU0']
        DC = np.minimum(DS / tau, PP['CAP']) * IV
        Cc = DC @ Mc; Vc = IV @ Mc; Cc = Cc / np.maximum(Vc, 1e-6); vis = Vc / np.maximum(wc, 1e-6)
        Cc[vis < PP['VIS']] = PP['CAP']; Cc[:, wc < PP['WMIN']] = PP['CAP']
        PER[k] = (Cc, vis, off, tau)
        if PP['EIN']:
            Ci = DC @ Mi; Vi = IV @ Mi; Ci = Ci / np.maximum(Vi, 1e-6); Ci[(Vi / np.maximum(wi, 1e-6)) < PP['VIS']] = PP['CAP']; Ci[:, wi < PP['WMIN']] = PP['CAP']; PERI_[k] = Ci
    ST['t_match'] += time.time() - t1
    best = {k: np.argmin(PER[k][0], 0) for k in lags}
    RS = {}; uqr = {}
    for k in lags:
        Cc, vis, off, tau = PER[k]; c1 = Cc.min(0); b_ = best[k]
        far = np.hypot(sh[:, None, 0] - sh[b_][None, :, 0], sh[:, None, 1] - sh[b_][None, :, 1]) > 2.0
        cf = np.where(far, Cc, np.inf).min(0); uqr[k] = cf >= c1 + PP['UQ']
        sel = uqr[k] & (ccnt >= 20) & (vis.min(0) >= PP['VIS']) & (border < PP['BMAX']); sel[n:] = False
        bs = (np.inf, 0, 0)
        if sel.sum() >= 3:
            wr = np.minimum(ccnt[sel], 400.0)
            for sy in range(-PP['RSW'], PP['RSW'] + 1):
                for sx in range(-PP['RSW'], PP['RSW'] + 1):
                    f = lookup(Cc[:, sel], sx + off[sel, :, 0], sy + off[sel, :, 1], D, 0.0).min(1) - c1[sel]
                    v = float((np.minimum(f, 1.0) * wr).sum())
                    if v < bs[0] - 1e-9: bs = (v, sx, sy)
        RS[k] = (bs[1], bs[2])
    SC_ = {k: lookup(PER[k][0], RS[k][0] + PER[k][2][:, :, 0], RS[k][1] + PER[k][2][:, :, 1], D, PP['STOL']) for k in lags}
    js = np.argmin(sum(SC_[k] - PER[k][0].min(0)[:, None] for k in lags), 1)
    sveto = np.zeros(ncol, bool); nS = np.zeros(ncol, int)
    for k in lags:
        Cc, vis, off, tau = PER[k]; c1 = Cc.min(0); cs = SC_[k][np.arange(ncol), js]
        spx = RS[k][0] + off[np.arange(ncol), js, 0]; spy = RS[k][1] + off[np.arange(ncol), js, 1]
        dsf = np.hypot(sh[:, None, 0] - spx[None], sh[:, None, 1] - spy[None]) > PP['STOL'] + 1.5
        ca = np.where(dsf, Cc, np.inf).min(0)
        isS = (vis.min(0) >= PP['VIS']) & (cs <= c1 + PP['M1']) & (ca >= cs + PP['M2'])
        nS += isS
    sveto = nS >= 1
    vg = np.arange(-PP['VMAX'], PP['VMAX'] + 1e-6, PP['VSTEP']); VX, VY = [q.ravel() for q in np.meshgrid(vg, vg)]; vn = np.hypot(VX, VY)
    JC = {-1: np.zeros((ncol, len(VX))), 1: np.zeros((ncol, len(VX)))}; NL = {-1: 0, 1: 0}
    for k in lags:
        Cc, vis, off, tau = PER[k]; c1 = Cc.min(0)
        bx = RS[k][0] + off[np.arange(ncol), js, 0]; by = RS[k][1] + off[np.arange(ncol), js, 1]
        JC[int(np.sign(k))] += lookup(Cc, bx[:, None] + k * VX[None], by[:, None] + k * VY[None], D, 0.0) - c1[:, None]; NL[int(np.sign(k))] += 1
    JT = JC[-1] + JC[1]; nl = NL[-1] + NL[1]
    if PP['EIN']:
        JCi = {-1: np.zeros((n, len(VX))), 1: np.zeros((n, len(VX)))}
        for k in lags:
            Ci = PERI_[k]; off = PER[k][2]; bx = RS[k][0] + off[np.arange(n), js[:n], 0]; by = RS[k][1] + off[np.arange(n), js[:n], 1]
            JCi[int(np.sign(k))] += lookup(Ci, bx[:, None] + k * VX[None], by[:, None] + k * VY[None], D, 0.0) - Ci.min(0)[:, None]
        JTi = JCi[-1] + JCi[1]
    sv = vn <= PP['VS0'] + 1e-6; mvv = vn >= PP['VMIN'] - 1e-6
    Ecol = np.full(ncol, np.nan); mov = np.zeros(ncol, bool); vel = np.zeros((ncol, 2)); why = {}
    for c in range(ncol):
        if ccnt[c] < PP['MINR'] or wc[c] < PP['WMIN']: continue
        sc_ = JT[c, sv].min(); i = int(np.argmin(np.where(mvv, JT[c], np.inf))); mc_ = JT[c, i]
        E = (sc_ - mc_) / nl; Es = [(JC[s_][c, sv].min() - JC[s_][c, i]) / max(NL[s_], 1) for s_ in (-1, 1)]
        Ecol[c] = E
        if sveto[c]: why[c] = 'S'; continue
        if pb[c] > PP['BPER']: why[c] = 'border'; continue
        if E >= PP['EM'] and min(Es) >= PP['EM'] * PP['ESIDE']:
            mov[c] = True; vel[c] = (VX[i], VY[i])
        elif PP['EIN'] and c < n and wi[c] >= PP['WMIN']:
            # interior-only evidence (a low-texture atom whose outside band is static background covered / revealed by it)
            i2 = int(np.argmin(np.where(mvv, JTi[c], np.inf))); Ei = (JTi[c, sv].min() - JTi[c, i2]) / nl
            Esi = [(JCi[s_][c, sv].min() - JCi[s_][c, i2]) / max(NL[s_], 1) for s_ in (-1, 1)]
            if Ei >= PP['EMI'] and min(Esi) >= PP['EMI'] * PP['ESIDE']: mov[c] = True; vel[c] = (VX[i2], VY[i2]); Ecol[c] = max(E, Ei); why[c] = 'ein'
    ST['moving'] += int(mov.sum())
    return dict(lags=lags, R=R, lab=lab, n=n, hyp=hyp, nh=nh, hcols=hcols, ncol=ncol, cnt=cnt, ccnt=ccnt, ccx=ccx, ccy=ccy, border=border,
                pb=pb, RS=RS, js=js, rhos=rhos, Ecol=Ecol, mov=mov, vel=vel, why=why, nS=nS, wg=wg.reshape(WH, WW), a2h=a2h, t0=t0, _d=dict(JC=JC, NL=NL, sv=sv, mvv=mvv, VX=VX, VY=VY, JCi=JCi if PP['EIN'] else None, sveto=sveto))


def candidates(X):
    """joint correspondence: moving hypotheses (whole) + adjacent moving atoms / hypotheses with agreeing laws -> candidate regions
    (atom index sets)."""
    n = X['n']; lab = X['lab']; mov = X['mov']; vel = X['vel']; hcols = X['hcols']; a2h = X['a2h']
    # nodes: atoms 0..n-1 (if ATOMS) + moving hyps; a moving hyp node = all its atoms
    par = list(range(X['ncol']))
    def fd(a):
        while par[a] != a: par[a] = par[par[a]]; a = par[a]
        return a
    def agree(i, j, dist):
        dv = np.hypot(*(vel[i] - vel[j])); tol = PP['GT'] + PP['GF'] * max(np.hypot(*vel[i]), np.hypot(*vel[j])) + 0.03 * dist
        return dv <= tol
    adj = adjacency(lab)
    if PP['ATOMS']:
        for (i, j), _ in adj.items():
            if mov[i] and mov[j] and agree(i, j, np.hypot(X['ccx'][i] - X['ccx'][j], X['ccy'][i] - X['ccy'][j])): par[fd(i)] = fd(j)
    hmov = {}
    for ii, hj in enumerate(hcols):
        c = n + ii
        if mov[c]: hmov[hj] = c
    for hj, c in hmov.items():
        for r in np.nonzero(a2h == hj)[0]:
            if mov[r] and not agree(r, c, 0): continue        # an atom moving under a different law stays out (outer by motion)
            par[fd(r)] = fd(c)
    # moving hyps adjacent to each other with agreeing laws
    hadj = adjacency(X['hyp'])
    for (a, b), _ in hadj.items():
        if a in hmov and b in hmov and agree(hmov[a], hmov[b], np.hypot(X['ccx'][hmov[a]] - X['ccx'][hmov[b]], X['ccy'][hmov[a]] - X['ccy'][hmov[b]])):
            par[fd(hmov[a])] = fd(hmov[b])
    groups = {}
    for c in range(X['ncol']):
        if not mov[c]: continue
        if c < n and not PP['ATOMS'] and fd(c) == c: continue
        groups.setdefault(fd(c), []).append(c)
    out = []
    for gr in groups.values():
        atoms = set(); src = []
        for c in gr:
            if c < n: atoms.add(c); src.append(('a', c))
            else:
                hj = hcols[c - n]; src.append(('h', c))
                for r in np.nonzero(a2h == hj)[0]:
                    if not (mov[r] and not agree(r, c, 0)): atoms.add(int(r))
        if not atoms: continue
        cs = [c for c in gr if mov[c]]
        w_ = np.array([X['ccnt'][c] for c in cs]); E = float((np.array([X['Ecol'][c] for c in cs]) * w_).sum() / w_.sum())
        v = (vel[cs] * w_[:, None]).sum(0) / w_.sum()
        out.append(dict(atoms=sorted(atoms), cols=cs, src=src, E=E, v=v, hyp=any(s[0] == 'h' for s in src)))
    return out


def ring_baseline(X, m, cand_atoms):
    """texture-noise baseline: q90 of positive E of same-texture atoms in a ring around the candidate (not in it)"""
    n = X['n']; lab = X['lab']; k = m.sum(); rr = max(3, int(PP['RINGF'] * np.sqrt(k / np.pi)))
    ring = (cv2.dilate(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rr + 1, 2 * rr + 1))) > 0) & ~m
    touch = set(np.unique(lab[(cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & ~m]).tolist())
    ids, c_ = np.unique(lab[ring], return_counts=True); U = X['R']['U']
    um = U[m].mean(0); cs = set(cand_atoms); vals = []; vals_all = []
    for r, cc in zip(ids, c_):
        if r in cs or r in touch or X['cnt'][r] < PP['MINR'] or not np.isfinite(X['Ecol'][r]) or cc < 4: continue
        e_ = 0.0 if X['nS'][r] >= 1 else X['Ecol'][r]      # an atom explained static at some lag carries no motion noise
        ur = U[lab == r].mean(0)
        if np.linalg.norm(ur - um) / np.sqrt(len(um)) <= PP['DSIM']: vals.append(e_)
    v = vals
    if len(v) < 3: return 0.0, len(v)                   # too few same-texture atoms: baseline unknown (not evidence either way)
    return float(max(0.0, np.percentile(v, 90))), len(v)


def periodic(clip, g, m):
    """normalised autocorrelation of the high-passed luminance in the candidate's box: max outside radius 2 (stripes repeat)"""
    ys, xs = np.nonzero(m); y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    hp = half_hp(clip, g)[y0:y1, x0:x1] * m[y0:y1, x0:x1]
    if hp.size < 36 or hp.std() < 1e-6: return 0.0
    F = np.fft.fft2(hp - hp.mean(), s=(2 * hp.shape[0], 2 * hp.shape[1])); ac = np.real(np.fft.ifft2(F * np.conj(F))); ac /= max(ac[0, 0], 1e-9)
    ac = np.fft.fftshift(ac); cy, cx = ac.shape[0] // 2, ac.shape[1] // 2; yy, xx = np.mgrid[0:ac.shape[0], 0:ac.shape[1]]
    rr = np.hypot(yy - cy, xx - cx); ok = (rr > 2.5) & (rr < 0.5 * min(hp.shape))
    return float(ac[ok].max()) if ok.any() else 0.0


def cover_reveal(clip, g, m, res, jb, dk, k):
    """leading / trailing edge evidence at lag k: px the object leaves (m minus m shifted by d_k) must show BACKGROUND at g + k (closer to
    the ring colours around the object at g than to the object's colours), px it newly covers (m shifted by d_k minus m) must show the
    OBJECT at g + k. Static-warped positions (ego rotation + residual shift + the best static depth). Returns the mean fraction or None."""
    d = dk[k]; dx, dy = int(round(d[0])), int(round(d[1]))
    if abs(dx) + abs(dy) < 2: return None
    M_ = np.float32([[1, 0, dx], [0, 1, dy]]); ms = cv2.warpAffine(m.astype(np.uint8), M_, (WW, WH), flags=cv2.INTER_NEAREST) > 0
    rev = m & ~ms; cov = ms & ~m
    ring = (cv2.dilate(m.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0) & ~m & ~ms
    if rev.sum() < 6 or cov.sum() < 6 or ring.sum() < 10: return None
    Lg = half_lab(clip, g); mo = Lg[m].mean(0); rb = np.median(Lg[ring], 0)
    if np.linalg.norm(mo - rb) < 4.0: return None                      # object and background colours alike: cannot tell
    rs, off = res[k]['rs'], res[k]['off']; sx, sy = rs[0] + off[jb, 0], rs[1] + off[jb, 1]
    qx, qy, A, b = warp_maps(clip, g, g + k, 0, 0, WW, WH, 0); Lh = cv2.remap(half_lab(clip, g + k), qx, qy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    def at(mm):
        yy, xx = np.nonzero(mm); yy = np.clip(np.rint(yy + sy).astype(int), 0, WH - 1); xx = np.clip(np.rint(xx + sx).astype(int), 0, WW - 1); return Lh[yy, xx]
    pr = at(rev); pc = at(cov)
    fr = float((np.linalg.norm(pr - rb, axis=1) < np.linalg.norm(pr - mo, axis=1)).mean())
    fc = float((np.linalg.norm(pc - mo, axis=1) < np.linalg.norm(pc - rb, axis=1)).mean())
    return 0.5 * (fr + fc)


def verify(clip, g, X, m, cand):
    """crop matching over VL with a wide depth range + growth with lag + see-through. Returns (ok, why, info).
    Per lag the cost is evaluated at (i) every static position rs_k + parallax(rho), rho in [0, RHOEXT] (+-tol) and (ii) a mover window of
    radius RM around the predicted position rs_k + k v (v from the full-frame law), re-centred on its best point when that lies on the
    window edge (twice at most)."""
    t0 = time.time(); info = {}
    ys, xs = np.nonzero(m); mcx, mcy = float(xs.mean()), float(ys.mean())
    k3 = np.ones((3, 3), np.uint8); band = (cv2.dilate(m.astype(np.uint8), k3) > 0) & ~m
    wgt = (X['wg'] * m + PP['BW'] * X['wg'] * band); wgt[wgt < PP['WSEL'] * min(1, PP['BW'])] = 0
    py, px = np.nonzero(wgt > 0); wv = wgt[py, px]
    if wv.sum() < PP['WMIN']: return False, 'nogradient', info
    Lg = half_lab(clip, g)[py, px]
    rhos = np.linspace(0, PP['RHOEXT'], PP['NRHOV'])
    lv = [k for k in PP['VL'] if 0 <= g + k < clip.n]
    if sum(1 for k in lv if k < 0) < 2 or sum(1 for k in lv if k > 0) < 2: return False, 'edgeclip', info
    RSf = X['RS']; v0 = np.array(cand['v'], float); SMAX = PP['SMAX']; res = {}
    for k in lv:
        rs = RSf.get(k, None)
        if rs is None:
            kk = 4 * int(np.sign(k)); rs0 = RSf.get(kk, (0, 0)); rs = (rs0[0] * k / kk, rs0[1] * k / kk); tol = 1.5
        else: tol = 1.0
        qx, qy, A, b = warp_maps(clip, g, g + k, 0, 0, WW, WH, SMAX)
        off = epi_off(A, b, mcx, mcy, rhos)
        Lb = cv2.remap(half_lab(clip, g + k), qx, qy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        ivb = (qx >= 0) & (qx <= WW - 1) & (qy >= 0) & (qy <= WH - 1)
        cache = {}
        def costs(shifts):
            need = [s_ for s_ in shifts if s_ not in cache and abs(s_[0]) <= SMAX and abs(s_[1]) <= SMAX]
            if need:
                S_ = np.array(need); yy = py[None] + SMAX + S_[:, 1:2]; xx = px[None] + SMAX + S_[:, 0:1]
                d = Lb[yy, xx] - Lg[None]; DSs = np.sqrt((d * d).sum(-1)); IVs = ivb[yy, xx].astype(np.float32)
                tau = max(PP['TAU0'], 2.0 * float(np.median(DSs.min(0)))) if 'tau' not in cache else cache['tau']
                cache.setdefault('tau', tau)
                Cm = (np.minimum(DSs / cache['tau'], PP['CAP']) * IVs * wv).sum(1); Vm = (IVs * wv).sum(1)
                for s_, c_, v_ in zip(need, Cm, Vm): cache[s_] = c_ / max(v_, 1e-6) if v_ >= PP['VIS'] * wv.sum() else PP['CAP']
            return [cache.get(s_, None) for s_ in shifts]
        # static positions (integer points within tol of each rho's point)
        st_ = []
        for j in range(len(rhos)):
            x_, y_ = rs[0] + off[j, 0], rs[1] + off[j, 1]; pts = []
            for dy in range(-2, 3):
                for dx in range(-2, 3):
                    ix, iy = int(round(x_)) + dx, int(round(y_)) + dy
                    if np.hypot(ix - x_, iy - y_) <= tol + 0.5: pts.append((ix, iy))
            st_.append(pts)
        # mover window: the full-frame stage's tau is not used here; the window tau is set by the first evaluated set (static + mover)
        RM = PP['RM16'] if abs(k) > 8 else PP['RM8'] if abs(k) > 4 else PP['RM4']; cx_, cy_ = int(round(rs[0] + k * v0[0])), int(round(rs[1] + k * v0[1]))
        allst = sorted({q for pts in st_ for q in pts})
        win = [(cx_ + dx, cy_ + dy) for dy in range(-RM, RM + 1) for dx in range(-RM, RM + 1)]
        costs(win + allst)
        for it in range(3):
            win = [(cx_ + dx, cy_ + dy) for dy in range(-RM, RM + 1) for dx in range(-RM, RM + 1)]; cw = costs(win)
            ok_ = [(c_, q) for c_, q in zip(cw, win) if c_ is not None]
            if not ok_: break
            cb, (bx, by) = min(ok_)
            if abs(bx - cx_) < RM and abs(by - cy_) < RM: break
            cx_, cy_ = bx, by
        edge = not ok_ or abs(bx - cx_) >= RM or abs(by - cy_) >= RM
        # best over everything evaluated (static points included)
        allc = [(c_, q) for q, c_ in cache.items() if q != 'tau']
        cbest, qbest = min(allc)
        sc = [min([c_ for c_ in costs(pts) if c_ is not None], default=None) for pts in st_]
        res[k] = dict(sc=sc, cb=cbest, qb=qbest, mb=(cb, (bx, by)) if ok_ else None, edge=edge, rs=rs, off=off, Lb=Lb if PP['SCV'] else None, ivb=ivb if PP['SCV'] else None, ssc=(lambda q0: q0[2] / (q0[2] + rhos * b[2]))(A @ np.array([2 * mcx + 0.5, 2 * mcy + 0.5, 1.0])), tau=cache.get('tau', PP['TAU0']), A=A if PP['SCV'] else None, b=b if PP['SCV'] else None)
    # untestable lag (region mostly invisible / out of view there): unknown, dropped (never evidence either way)
    res = {k: r_ for k, r_ in res.items() if r_['cb'] < 0.9 * PP['CAP']}
    lv = sorted(res)
    nneg = sum(1 for k in lv if k < 0); npos = sum(1 for k in lv if k > 0)
    if not ((nneg >= 2 and npos >= 2) or (PP['ONE'] and max(nneg, npos) >= PP['ONEN'])): return False, 'untestable', info
    Srho = np.zeros(len(rhos)); outside = np.zeros(len(rhos), bool)
    for k, r_ in res.items():
        for j in range(len(rhos)):
            if r_['sc'][j] is None: outside[j] = True
            else: Srho[j] += r_['sc'][j] - r_['cb']
    if outside.all(): return False, 'gridedge', info
    jb = int(np.argmin(np.where(outside, np.inf, Srho)))
    info['rho'] = round(float(rhos[jb]), 2); info['out_rho'] = int(outside.sum())
    dk = {}; ek = {}
    for k, r_ in res.items():
        sx, sy = r_['rs'][0] + r_['off'][jb, 0], r_['rs'][1] + r_['off'][jb, 1]
        bx, by = r_['qb']; dk[k] = (float(bx - sx), float(by - sy)); ek[k] = float(r_['sc'][jb] - r_['cb'])
        if r_['edge'] and r_['mb'] is not None and r_['mb'][0] <= r_['cb'] + 1e-9: dk[k] = None
    info['e'] = {k: round(v, 2) for k, v in ek.items()}; info['d'] = {k: (None if v is None else (round(v[0], 1), round(v[1], 1))) for k, v in dk.items()}
    ST['t_ver'] += time.time() - t0
    # a. static with depth (any rho, incl. very near) explains it at some lag -> no
    if Srho[jb] <= PP['ETAV'] * max(nneg, npos): return False, 'static_depth', info
    if any(v is None for v in dk.values()): return False, 'gridedge', info
    # b. per side: moving (evidence at every |k| >= SLK lag, displacement grows with lag, one direction) or static (no lag shows evidence)
    def trans_path():
        side = {}
        for s_ in (-1, 1):
            ks = sorted([k for k in lv if np.sign(k) == s_], key=abs); mags = [np.hypot(*dk[k]) for k in ks]
            if len(ks) < 2: side[s_] = 'untested'; continue                 # out of view / clip end on that side: unknown, not evidence
            if all(ek[k] < PP['ETAV'] for k in ks): side[s_] = 'static'; continue
            if any(abs(k) >= PP['SLK'] and ek[k] < PP['ETAV'] for k in ks): side[s_] = 'static_lag'; continue
            if any(b_ < PP['GROW'] * a_ - PP['GROWA'] for a_, b_ in zip(mags[:-1], mags[1:])): side[s_] = 'nogrow'; continue
            u0 = np.array(dk[ks[-1]]); u1 = np.array(dk[ks[-2]])
            if np.hypot(*u0) < 1.0 or (u0 @ u1) / max(np.hypot(*u0) * np.hypot(*u1), 1e-6) < PP['COSD']: side[s_] = 'direction'; continue
            side[s_] = 'moving'
        info['side'] = (side[-1], side[1])
        if side[-1] == 'moving' and side[1] == 'moving':
            km = max(k for k in lv if k > 0); kn = min(k for k in lv if k < 0)
            up_, un_ = np.array(dk[km]), np.array(dk[kn])
            if (up_ @ un_) / max(np.hypot(*up_) * np.hypot(*un_), 1e-6) > -PP['COSD']: return False, 'sway'
            lfit = lv
        elif PP['ONE'] and sorted(side.values()) in (['moving', 'static'], ['moving', 'untested']):
            # one-sided motion (start / stop / entering view): only that side's lags, >= ONEN of them, plus cover / reveal along the edges
            sm = -1 if side[-1] == 'moving' else 1; lfit = [k for k in lv if np.sign(k) == sm]
            if len(lfit) < PP['ONEN']: return False, 'one_short'
            crv = cover_reveal(clip, g, m, res, jb, dk, max(lfit, key=abs)); info['crv'] = None if crv is None else round(crv, 2)
            if crv is None or crv < PP['CRV']: return False, 'one_nocrv'
            info['one'] = sm
        else:
            w_ = [v for v in side.values() if v not in ('moving', 'static', 'untested')]
            return False, (w_[0] if w_ else 'static_lag')
        Aa = np.array([[k] for k in lfit], float); v_ = np.array([dk[k] for k in lfit]); vfit = (Aa.T @ v_) / (Aa.T @ Aa)
        resid = np.hypot(*(v_ - Aa @ vfit).T)
        if np.any(resid > PP['VRES'] + PP['VRESF'] * np.abs(Aa[:, 0]) * np.hypot(*vfit[0])): return False, 'nolaw'
        info['v'] = (round(float(vfit[0, 0]), 2), round(float(vfit[0, 1]), 2))
        return True, 'ok'
    okT, wT = trans_path()
    if not okT:
        if not PP['SCV']: return False, wT, info
        okS, wS = scale_path(res, lv, jb, py, px, wv, Lg, mcx, mcy, info, rhos, m, half_lab(clip, g))
        if not okS: return False, wT, info
        info['scale'] = wS
        try: info['lam'] = float(wS.split()[1])
        except Exception: info['lam'] = None
        # T78 item 1a: region-level cover test at the long lags (always computed for the dump; COV decides linking)
        cv_ = []
        for k in (-16, -8, 8, 16):
            if not 0 <= g + k < clip.n: continue
            qx, qy, _, _ = warp_maps(clip, g, g + k, 0, 0, WW, WH, 0)
            L1w = cv2.remap(half_lab(clip, g + k), qx, qy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            try: vv, ci = CV.cover_test(half_lab(clip, g), L1w, m, X['lab'].astype(np.int32), k=k)
            except Exception as ex_: vv, ci = 'unknown', dict(why=str(ex_)[:40])
            cv_.append((k, vv, ci.get('ntest'), ci.get('ncut'), ci.get('ntj')))
        info['covl'] = cv_; vs_ = [q[1] for q in cv_]
        info['cov'] = 'yes' if 'yes' in vs_ else 'no' if 'no' in vs_ else 'unknown'; info['covrej'] = info['cov'] == 'no'
    # c. see-through (shadow / light): high-passed log L inside continues at the static position
    mi = cv2.erode(m.astype(np.uint8), k3) > 0; iy, ix = np.nonzero(mi)
    if len(iy) >= 12:
        hg = half_hp(clip, g)[iy, ix]
        if hg.std() >= PP['HPS']:
            hits = 0; nn_ = 0
            for k in lv:
                if abs(k) < 4: continue
                rs, off = res[k]['rs'], res[k]['off']; sx, sy = rs[0] + off[jb, 0], rs[1] + off[jb, 1]
                qx, qy, A, b = warp_maps(clip, g, g + k, 0, 0, WW, WH, 0)
                hh = cv2.remap(half_hp(clip, g + k), qx, qy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                yy = np.clip(np.rint(iy + sy).astype(int), 0, WH - 1); xx = np.clip(np.rint(ix + sx).astype(int), 0, WW - 1)
                hv = hh[yy, xx]; nn_ += 1; cc_ = float(np.corrcoef(hg, hv)[0, 1]) if hv.std() > 1e-6 else 0.0
                info.setdefault('ncc', []).append(round(cc_, 2))
                if cc_ >= PP['NCC0']: hits += 1
            info['seethru'] = (hits, nn_)
            if hits >= 2: return False, 'seethru', info
    return True, 'ok', info


def scale_path(res, lv, jb, py, px, wv, Lg, mcx, mcy, info, rhos, m, Lfull):
    """T77 item 2 (SCV): scale growing with lag = motion (approach / retreat, user rule 2026-12-31). Per lag k the region's own px are
    matched at scales s in exp([-SCR, SCR]) about its centre and shifts within SCW of the static position and of the best translation.
    Moving by scale: at every lag with |k| >= SLK the best scaled match beats the static position by >= ETAV and the best pure
    translation by >= ETAV / 2; |log s| grows with |k| on each tested side (opposite signs on the two sides: one direction of approach),
    log s ~ lambda k (residual <= 0.03 + 0.3 |lambda k|), |log s| >= SMIN at the longest lag. Returns (ok, why / law)."""
    scs = np.exp(np.linspace(-PP['SCR'], PP['SCR'], int(PP['SCN']))); SMAX = PP['SMAX']; out = {}; SS = {}
    def cost1(Lb, ivb, tau, s_, sh):
        xs_ = mcx + s_ * (px - mcx); ys_ = mcy + s_ * (py - mcy)
        xx = np.clip(np.rint(xs_[None] + SMAX + sh[:, 0:1]).astype(int), 0, Lb.shape[1] - 1); yy = np.clip(np.rint(ys_[None] + SMAX + sh[:, 1:2]).astype(int), 0, Lb.shape[0] - 1)
        d = Lb[yy, xx] - Lg[None]; DSs = np.sqrt((d * d).sum(-1)); IVs = ivb[yy, xx].astype(np.float32)
        Cm = (np.minimum(DSs / tau, PP['CAP']) * IVs * wv).sum(1); Vm = (IVs * wv).sum(1)
        return np.where(Vm >= PP['VIS'] * wv.sum(), Cm / np.maximum(Vm, 1e-6), PP['CAP'])
    for k in lv:
        r_ = res[k]; Lb, ivb, tau = r_['Lb'], r_['ivb'], r_['tau']
        if Lb is not None:
            # static law WITH its own expansion (camera translation along the view: a static surface at inverse depth rho scales by
            # q0z / (q0z + rho bz)): per rho the static position (+-1 px) at the static scale
            ss_ = []
            for j in range(len(rhos)):
                x_, y_ = r_['rs'][0] + r_['off'][j, 0], r_['rs'][1] + r_['off'][j, 1]
                sh_ = np.array([(int(round(x_)) + dx, int(round(y_)) + dy) for dy in (-1, 0, 1) for dx in (-1, 0, 1)])
                sh_ = sh_[(np.abs(sh_) <= SMAX).all(1)]
                ss_.append(float(cost1(Lb, ivb, tau, float(r_['ssc'][j]), sh_).min()) if len(sh_) else PP['CAP'])
            SS[k] = np.array(ss_)
        if Lb is None: return False, 'scale_nodata'
        sx, sy = r_['rs'][0] + r_['off'][jb, 0], r_['rs'][1] + r_['off'][jb, 1]; bx, by = r_['qb']
        cen = {(int(round(sx)), int(round(sy))), (int(bx), int(by))}; W_ = int(PP['SCW'])
        sh = sorted({(cx + dx, cy + dy) for cx, cy in cen for dy in range(-W_, W_ + 1) for dx in range(-W_, W_ + 1)})
        sh = np.array([q for q in sh if abs(q[0]) <= SMAX and abs(q[1]) <= SMAX]); best = (np.inf, 1.0, None)
        if not len(sh): return False, 'scale_grid'
        for s_ in scs:
            c_ = cost1(Lb, ivb, tau, float(s_), sh); i = int(np.argmin(c_))
            if c_[i] < best[0]: best = (float(c_[i]), float(s_), tuple(sh[i]))
        out[k] = [best[1], None, r_['cb'] - best[0], best[0], best[2]]
    # the best static depth for the scaled hypothesis (any rho incl. very near): its scaled static cost must lose at every long lag
    js_ = int(np.argmin(sum(SS[k] - out[k][3] for k in lv)))
    for k in lv: out[k][1] = float(SS[k][js_] - out[k][3]); out[k][0] = out[k][0] / float(res[k]['ssc'][js_])   # scale relative to the static expansion
    info['sc_rho'] = round(float(rhos[js_]), 2)
    info['sc_k'] = {k: (round(v[0], 3), round(v[1], 2), round(v[2], 2)) for k, v in out.items()}
    sides = {}
    for s_ in (-1, 1):
        ks = sorted([k for k in lv if np.sign(k) == s_], key=abs)
        if len(ks) < 2: sides[s_] = 'untested'; continue
        lg = [np.log(out[k][0]) for k in ks]
        if any(abs(k) >= PP['SLK'] and (out[k][1] < PP['ETAV'] or out[k][2] < 0.5 * PP['ETAV']) for k in ks): sides[s_] = 'noscale'; continue
        if any(abs(b_) < abs(a_) - 0.02 for a_, b_ in zip(lg[:-1], lg[1:])) or abs(lg[-1]) < PP['SMIN']: sides[s_] = 'scale_nogrow'; continue
        sg = np.sign(lg[-1]) * s_
        if any(np.sign(x) * s_ != sg for x in lg if abs(x) >= 0.02): sides[s_] = 'scale_sign'; continue
        sides[s_] = ('moving', sg)
    mv = [v for v in sides.values() if isinstance(v, tuple)]
    if not mv: return False, 'scale_none'
    if len(mv) == 2 and mv[0][1] != mv[1][1]: return False, 'scale_sway'
    if len(mv) == 1 and not any(v == 'untested' for v in sides.values()) and int(PP['ONE']) == 0: return False, 'scale_one'
    if len(mv) == 1 and not any(v in ('untested',) for v in sides.values()):
        # the other side tested and not scaling: a start / stop of approach is allowed only with >= ONEN lags on the moving side
        sm = [s_ for s_, v in sides.items() if isinstance(v, tuple)][0]
        if sum(1 for k in lv if np.sign(k) == sm) < PP['ONEN']: return False, 'scale_one_short'
    kk = [k for k in lv if isinstance(sides[int(np.sign(k))], tuple)]
    A = np.array(kk, float); y = np.array([np.log(out[k][0]) for k in kk]); lam = float((A @ y) / (A @ A))
    if np.any(np.abs(y - lam * A) > 0.03 + 0.3 * np.abs(lam * A)): return False, 'scale_nolaw'
    # outline evidence (unknown is not evidence): an approaching / retreating OBJECT covers background px around it when it grows and
    # reveals background when it shrinks; a static surface expanding with the camera's own forward motion has no such outer boundary
    if PP['SPL']:
        # static PLANE law: a static planar surface of any orientation (ground under forward motion: perspective stretch) explains it
        # -> not scale motion. The scaled match must beat the best static plane (joint over lags) by ETAV at every long moving lag.
        if int(PP['SPL']) == 2:
            SP, pl = surround_h(res, lv, px, py, wv, Lg, m, Lfull)
            info['sc_plane'] = pl
            # untestable lags are unknown (dropped); no testable long moving lag -> the scale evidence cannot be compared: not evidence
            if not any(abs(k) >= PP['SLK'] and k in SP for k in kk): return False, 'scale_noplane'
        else: SP, pl = plane_static(res, lv, px, py, wv, Lg, mcx, mcy)
        info['sc_pl'] = {k: round(float(SP[k] - out[k][3]), 2) for k in lv if k in SP}; info['sc_plane'] = pl
        if any(abs(k) >= PP['SLK'] and k in SP and SP[k] - out[k][3] < PP['ETAV'] for k in kk): return False, 'scale_plane'
    if not PP['SCC']: return True, f'lam {lam:.4f}'
    ring = (cv2.dilate(m.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0) & ~m
    mo = Lfull[m].mean(0); rb = np.median(Lfull[ring], 0) if ring.sum() >= 10 else None
    if rb is None or np.linalg.norm(mo - rb) < 4.0: return False, 'scale_nocover'
    yy0, xx0 = np.nonzero(m); fr = []
    for k in kk:
        if abs(k) < PP['SLK']: continue
        r_ = res[k]; Lb = r_['Lb']; s_raw = out[k][0] * float(r_['ssc'][0]) if False else None
        sabs = float(np.exp(y[kk.index(k)])) * float(res[k]['ssc'][int(np.argmin(np.abs(rhos - info['sc_rho'])))]); dx, dy = out[k][4]
        Ms = np.float32([[sabs, 0, mcx * (1 - sabs) + dx], [0, sabs, mcy * (1 - sabs) + dy]])
        ms = cv2.warpAffine(m.astype(np.uint8), Ms, (m.shape[1], m.shape[0]), flags=cv2.INTER_NEAREST) > 0
        sel = (ms & ~m) if sabs > 1 else (m & ~ms)
        if sel.sum() < 6: continue
        qy, qx = np.nonzero(sel); v_ = Lb[np.clip(qy + PP['SMAX'], 0, Lb.shape[0] - 1), np.clip(qx + PP['SMAX'], 0, Lb.shape[1] - 1)]
        do, db = np.linalg.norm(v_ - mo, axis=1), np.linalg.norm(v_ - rb, axis=1)
        fr.append(float((do < db).mean()) if sabs > 1 else float((db < do).mean()))
    info['sc_cov'] = [round(x, 2) for x in fr]
    if not fr or np.mean(fr) < PP['CRV']: return False, 'scale_nocover'
    return True, f'lam {lam:.4f}'


def plane_static(res, lv, px, py, wv, Lg, mcx, mcy):
    """T77 SCV static PLANE law. A static planar surface (ground, wall, slanted, any orientation) has inverse depth affine in the image:
    rho(x, y) = rho_top + (rho_bot - rho_top) (y - y0) / (y1 - y0) + dl (x - xc) / (x1 - x0), rho in [0, RHOEXT] over the region. Its
    static position per px at lag k: rs_k + parallax(rho(p)) (exact per px from A, b). One plane for all lags (it is one static surface);
    per lag +-1 px tolerance on rs_k. Coarse grid (PLR x PLR x PLL), then a fine grid around the best 3. Returns ({k: cost}, plane)."""
    SMAX = PP['SMAX']; n = len(px); st_ = max(1, n // int(PP['PLN'])); sel = np.arange(0, n, st_)
    X_ = px[sel].astype(float); Y_ = py[sel].astype(float); w_ = wv[sel]; L_ = Lg[sel]; ww = w_.sum()
    y0, y1 = Y_.min(), max(Y_.max(), Y_.min() + 1); x0, x1 = X_.min(), max(X_.max(), X_.min() + 1); xc = 0.5 * (x0 + x1)
    ty = (Y_ - y0) / (y1 - y0); tx = (X_ - xc) / (x1 - x0); RX = PP['RHOEXT']
    pre = {}
    for k in lv:
        r_ = res[k]; A, b = r_['A'], r_['b']
        q0 = A @ np.stack([2 * X_ + 0.5, 2 * Y_ + 0.5, np.ones_like(X_)]); pre[k] = (q0, b, r_['Lb'], r_['ivb'], r_['tau'], r_['rs'])
    def cost(planes, shifts=((0, 0),)):
        """planes: (P, 3) rho_top, rho_bot, dl -> (P,) joint cost (sum over lags of the per-lag min over shifts) and per-lag costs (P, nl)"""
        planes = np.asarray(planes, float); rho = planes[:, 0:1] + (planes[:, 1:2] - planes[:, 0:1]) * ty[None] + planes[:, 2:3] * tx[None]
        bad = (rho.min(1) < -1e-6) | (rho.max(1) > RX + 1e-6); rho = np.clip(rho, 0, RX); C_ = np.zeros((len(planes), len(lv)))
        for i, k in enumerate(lv):
            q0, b, Lb, ivb, tau, rs = pre[k]
            q1 = q0[:, None, :] + rho[None] * b[:, None, None]
            ox = (q1[0] / q1[2] - q0[0] / q0[2])[...] / 2; oy = (q1[1] / q1[2] - q0[1] / q0[2]) / 2
            best = np.full(len(planes), np.inf)
            for sx_, sy_ in shifts:
                fx = X_[None] + rs[0] + ox + sx_ + SMAX; fy = Y_[None] + rs[1] + oy + sy_ + SMAX
                fx = np.clip(fx, 0, Lb.shape[1] - 1.001); fy = np.clip(fy, 0, Lb.shape[0] - 1.001)
                ix = fx.astype(int); iy = fy.astype(int); ax = (fx - ix)[..., None]; ay = (fy - iy)[..., None]
                v = (Lb[iy, ix] * (1 - ax) * (1 - ay) + Lb[iy, ix + 1] * ax * (1 - ay) + Lb[iy + 1, ix] * (1 - ax) * ay + Lb[iy + 1, ix + 1] * ax * ay)
                d = v - L_[None]; D = np.sqrt((d * d).sum(-1)); IV = ivb[np.rint(fy).astype(int), np.rint(fx).astype(int)].astype(np.float32)
                Cm = (np.minimum(D / tau, PP['CAP']) * IV * w_[None]).sum(1); Vm = (IV * w_[None]).sum(1)
                c_ = np.where(Vm >= PP['VIS'] * ww, Cm / np.maximum(Vm, 1e-6), PP['CAP'])
                best = np.minimum(best, c_)
            C_[:, i] = best
        C_[bad] = PP['CAP']
        return C_.sum(1), C_
    rg = np.linspace(0, RX, int(PP['PLR'])); stp = rg[1] - rg[0]; dls = (np.arange(int(PP['PLL'])) - int(PP['PLL']) // 2) * stp
    P0 = np.array([(a, b_, c) for a in rg for b_ in rg for c in dls]); J0, _ = cost(P0)
    top = P0[np.argsort(J0)[:3]]; fs = np.linspace(-stp, stp, int(PP['PLF']))
    P1 = np.unique(np.array([(t[0] + da, t[1] + db, t[2] + dc) for t in top for da in fs for db in fs for dc in (-stp / 2, 0, stp / 2)]), axis=0)
    R_ = int(PP['PLS']); sh = [(dx, dy) for dy in range(-R_, R_ + 1) for dx in range(-R_, R_ + 1)]
    J1, C1 = cost(P1, sh); i = int(np.argmin(J1))
    return {k: float(C1[i, j]) for j, k in enumerate(lv)}, [round(float(x), 2) for x in P1[i]]


_DIS = []
def surround_h(res, lv, px, py, wv, Lg, m, Lg_img):
    """T77 SCV static law of the SURROUNDING surface, estimated from the image (pose translation is only a kinematic estimate): per lag a
    planar homography fitted by RANSAC to dense flow (DIS, g -> rotation-warped g + k) of textured px in a window around the candidate
    (bbox grown by HWIN x its size, >= 16 px), the candidate itself (dilated) excluded. A static ground / wall patch continuous with its
    surroundings moves by that plane law (forward motion: perspective stretch), an approaching / retreating object does not. Untestable
    (too few textured px / inliers) -> None (no scale evidence: unknown is not evidence). Returns ({k: cost at the plane law}, info)."""
    if not _DIS:
        d_ = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM); _DIS.append(d_)
    SMAX = PP['SMAX']; ys, xs = np.nonzero(m); hh, ww_ = ys.max() - ys.min() + 1, xs.max() - xs.min() + 1
    gy_ = max(16, int(PP['HWIN'] * hh)); gx_ = max(16, int(PP['HWIN'] * ww_))
    y0, y1 = max(0, ys.min() - gy_), min(WH, ys.max() + 1 + gy_); x0, x1 = max(0, xs.min() - gx_), min(WW, xs.max() + 1 + gx_)
    L8g = np.clip(Lg_img[..., 0], 0, 255).astype(np.uint8)
    gm = cv2.magnitude(cv2.Sobel(Lg_img[..., 0], cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(Lg_img[..., 0], cv2.CV_32F, 0, 1, ksize=3)) / 8
    excl = cv2.dilate(m.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    win = np.zeros_like(m); win[y0:y1, x0:x1] = True
    out = {}; inf_ = {}; n_ = len(px); st_ = max(1, n_ // int(PP['PLN'])); sel = np.arange(0, n_, st_)
    X_ = px[sel].astype(np.float32); Y_ = py[sel].astype(np.float32); w_ = wv[sel]; L_ = Lg[sel]; ww = w_.sum()
    for k in lv:
        r_ = res[k]; Lb, ivb, tau = r_['Lb'], r_['ivb'], r_['tau']
        L8b = np.clip(Lb[SMAX:SMAX + WH, SMAX:SMAX + WW, 0], 0, 255).astype(np.uint8); ivc = ivb[SMAX:SMAX + WH, SMAX:SMAX + WW]
        fl = _DIS[0].calc(L8g, L8b, None)
        use = win & ~excl & ivc & (gm >= 2.0)
        yy, xx = np.nonzero(use)
        if len(yy) < PP['HMIN']: inf_[k] = 'few'; continue
        if len(yy) > 3000: i_ = np.linspace(0, len(yy) - 1, 3000).astype(int); yy, xx = yy[i_], xx[i_]
        src = np.stack([xx, yy], 1).astype(np.float32); dst = src + fl[yy, xx]
        Hm, inl = cv2.findHomography(src, dst, cv2.RANSAC, float(PP['HTH'] + PP['HTHK'] * abs(k)))
        if Hm is None or inl is None or inl.sum() < PP['HMIN'] or inl.mean() < PP['HINL']: inf_[k] = (0 if inl is None else int(inl.sum()), len(yy)); continue
        inf_[k] = round(float(inl.mean()), 2)
        q = Hm @ np.stack([X_, Y_, np.ones_like(X_)]); qx = q[0] / q[2]; qy = q[1] / q[2]
        best = np.inf
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                fx = np.clip(qx + dx + SMAX, 0, Lb.shape[1] - 1.001); fy = np.clip(qy + dy + SMAX, 0, Lb.shape[0] - 1.001)
                ix = fx.astype(int); iy = fy.astype(int); ax = (fx - ix)[:, None]; ay = (fy - iy)[:, None]
                v = Lb[iy, ix] * (1 - ax) * (1 - ay) + Lb[iy, ix + 1] * ax * (1 - ay) + Lb[iy + 1, ix] * (1 - ax) * ay + Lb[iy + 1, ix + 1] * ax * ay
                d = v - L_; D = np.sqrt((d * d).sum(-1)); IV = ivb[np.rint(fy).astype(int), np.rint(fx).astype(int)].astype(np.float32)
                Cm = (np.minimum(D / tau, PP['CAP']) * IV * w_).sum(); Vm = (IV * w_).sum()
                best = min(best, Cm / max(Vm, 1e-6) if Vm >= PP['VIS'] * ww else PP['CAP'])
        out[k] = float(best)
    return out, inf_


def own_shadow(clip, g, m, xs, ys, objs_above, info):
    """own shadow (never a target): below / adjacent to a mover (top within half a mover height of its bottom, x-overlap), darker than the
    floor ring around it (L ratio < OSD) and the texture continues through it (see-through NCC >= OSN at some long lag)."""
    Lg = half_lab(clip, g)[..., 0]; ring = (cv2.dilate(m.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) & ~m
    if ring.sum() < 10: return False
    dark = Lg[m].mean() < PP['OSD'] * np.median(Lg[ring]); ncc = max(info.get('ncc', [0.0]) or [0.0])
    if not dark or ncc < PP['OSN']: return False
    for o in objs_above:
        oy, ox = np.nonzero(o)
        if not len(oy): continue
        hgt = oy.max() - oy.min() + 1; xo = min(xs.max(), ox.max()) - max(xs.min(), ox.min()) + 1
        if xo >= 0.3 * (xs.max() - xs.min() + 1) and ys.mean() > oy.mean() and ys.min() <= oy.max() + 0.5 * hgt: return True
    return False


def strip_shadow(clip, g, m, X, atoms):
    """strip own-shadow atoms from an accepted candidate: atoms in the lower 40 % of its box that are darker than the floor ring below it
    (L ratio < OSD) while their high-passed texture is at least half as strong as that floor's (texture continues = see-through), keeping
    >= 50 % of the candidate."""
    lab = X['lab']; Lg = half_lab(clip, g)[..., 0]; hp = half_hp(clip, g); ys, xs = np.nonzero(m); y0, y1 = ys.min(), ys.max()
    below = np.zeros_like(m); below[min(WH - 1, y1 + 1):min(WH, y1 + 8), max(0, xs.min()):xs.max() + 1] = True; below &= ~m
    if below.sum() < 10: return m, 0
    Lf = np.median(Lg[below]); hf = hp[below].std(); out = m.copy(); n = 0
    for a in atoms:
        am = (lab == a) & m
        if am.sum() < 4: continue
        ay = np.nonzero(am)[0].mean()
        if ay < y0 + 0.6 * (y1 - y0 + 1): continue
        if Lg[am].mean() < PP['OSD'] * Lf and hp[am].std() >= 0.5 * hf: out &= ~am; n += 1
    return (out, n) if out.sum() >= 0.5 * m.sum() else (m, 0)


def frame_props(clip, g, pal, objs, dbg=False, ovel=None):
    """objs: list of half-res masks of detector objects at g. Returns (accepted props, all candidates for the log, dbg info)"""
    X = frame_stage(clip, g, pal)
    if X is None: return [], [], None
    t0 = time.time(); lab = X['lab']; k3 = np.ones((3, 3), np.uint8)
    cands = candidates(X); ST['cands'] += len(cands)
    detm = np.zeros((WH, WW), bool)
    for o in objs: detm |= o
    detd = cv2.dilate(detm.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    above = [o for o in objs if o.sum() >= 8]; avel = [v_ for o, v_ in zip(objs, ovel or [None] * len(objs)) if o.sum() >= 8]
    good = []; logc = []; gcov = []
    for cd in sorted(cands, key=lambda c: np.nonzero(np.isin(lab, c['atoms']))[0].min()):
        m = np.isin(lab, cd['atoms']); area = int(m.sum()) * 4; ys, xs = np.nonzero(m)
        bfrac = float((m & ((np.arange(WH)[:, None] == 0) | (np.arange(WH)[:, None] == WH - 1) | (np.arange(WW)[None] == 0) | (np.arange(WW)[None] == WW - 1))).sum())
        e = m & ~(cv2.erode(m.astype(np.uint8), k3, borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0); pbf = bfrac / max(e.sum(), 1)
        touch = ys.min() <= PP['BTOUCH'] or xs.min() <= PP['BTOUCH'] or ys.max() >= WH - 1 - PP['BTOUCH'] or xs.max() >= WW - 1 - PP['BTOUCH']
        why = None; info = {}
        if area < PP['PMIN']: why = 'small'
        elif area > PP['AMAX'] * H * W and not (PP['HUG'] and area <= PP['HUGF'] * PP['AMAX'] * H * W): why = 'huge'
        elif pbf > PP['BPER']: why = 'border'
        elif (m & detd).sum() >= PP['OVL0'] * m.sum(): why = 'det'
        if why is None:
            # reflection / own shadow (never a target): below an object (detector object or an accepted proposal), x-overlap, similar width,
            # within the mirror distance (2.5 object heights), moving in sync horizontally when the object's velocity is known
            vc = 2.0 * np.array(cd['v'], float)
            for o, vo in [(o, ov_) for o, ov_ in zip(above, avel)] + [(p['mh'], np.array(p['v'])) for p in good]:
                oy, ox = np.nonzero(o)
                if not len(oy): continue
                wc_ = xs.max() - xs.min() + 1; wo = ox.max() - ox.min() + 1; xo = min(xs.max(), ox.max()) - max(xs.min(), ox.min()) + 1; hgt = oy.max() - oy.min() + 1
                if xo < PP['RFX'] * wc_ or not (0.5 <= wc_ / max(wo, 1) <= 2.0): continue
                if ys.mean() <= oy.max() - 0.2 * hgt or ys.min() < oy.mean() or ys.min() - oy.max() > PP['RFG'] * hgt: continue
                if abs(xs.mean() - ox.mean()) > 0.5 * max(wc_, wo) + PP['RFXC'] * max(0.0, ys.mean() - oy.mean()): continue
                if vo is not None and abs(vc[0] - vo[0]) > 0.5 + 0.3 * abs(vo[0]): continue
                why = 'reflection'; break
        if why is None:
            B, nb = ring_baseline(X, m, cd['atoms']); info['base'] = (round(B, 3), nb)
            em_ = PP['EMI'] if PP['EIN'] and any(X['why'].get(c_) == 'ein' for c_ in cd['cols']) else PP['EM']
            if cd['E'] < max(em_, PP['KB'] * B): why = 'noisebase'
        if why is None and touch:
            if PP['PRS']:
                # T77 item 2: periodicity of the SURROUNDINGS (checker floor: ambiguous matches) and the candidate is the same texture
                # as them (a piece of that floor); a different-texture object on a periodic floor is not rejected for the floor's period
                rr_ = max(3, int(PP['RINGF'] * np.sqrt(m.sum() / np.pi)))
                ring_ = (cv2.dilate(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rr_ + 1, 2 * rr_ + 1))) > 0) & ~m
                pr = periodic(clip, g, ring_) if ring_.sum() >= 36 else 0.0; U_ = X['R']['U']
                dsim = float(np.linalg.norm(U_[ring_].mean(0) - U_[m].mean(0)) / np.sqrt(U_.shape[-1])) if ring_.sum() >= 36 else 0.0
                info['peri'] = round(pr, 2); info['peri_dsim'] = round(dsim, 2)
                info['peri_own'] = round(periodic(clip, g, m), 2)
                if pr >= PP['PERI'] and dsim <= PP['DSIM']: why = 'border_periodic'
            else:
                pr = periodic(clip, g, m); info['peri'] = round(pr, 2)
                if pr >= PP['PERI']: why = 'border_periodic'
        if why is None:
            ok, w2, vi = verify(clip, g, X, m, cd); info.update(vi)
            if not ok: why = w2
        if why is None and PP['OSH'] and own_shadow(clip, g, m, xs, ys, above + [p['mh'] for p in good], info): why = 'ownshadow'
        if why is None and PP['OSS']:
            m, ns_ = strip_shadow(clip, g, m, X, cd['atoms']); info['strip'] = ns_; ys, xs = np.nonzero(m)
        rej(why or 'ok')
        full = cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
        full = cv2.morphologyEx(full.astype(np.uint8), cv2.MORPH_CLOSE, k3) > 0
        v_ = info.get('v', tuple(cd['v'])); fy, fx = np.nonzero(full)
        pr = dict(mask=full, mh=m, v=(float(v_[0]) * 2, float(v_[1]) * 2), atoms=cd['atoms'], area=int(full.sum()), why=why, E=round(cd['E'], 3), hyp=cd['hyp'], g=int(g),
                  huge=bool(area > PP['AMAX'] * H * W), scale='scale' in info, peri_old=bool(info.get('peri_own', 0.0) >= PP['PERI']), ein=any(X['why'].get(c_) == 'ein' for c_ in cd['cols']),
                  c=(float(fx.mean()), float(fy.mean())) if len(fx) else (0.0, 0.0), touch=bool(touch), info=info,
                  lam=info.get('lam'), cov=info.get('cov'), covrej=bool(info.get('covrej', False)))
        logc.append(pr)
        if why is None and pr['covrej']: gcov.append(pr)
        elif why is None: good.append(pr)
    ST['props'] += len(good); ST['t'] += time.time() - X['t0']; good = good + gcov
    dinfo = None
    if dbg:
        dinfo = dict(lab=lab.astype(np.int16), n=X['n'], hyp=X['hyp'].astype(np.int16), nh=X['nh'], hcols=X['hcols'], mov=X['mov'].tolist(), vel=X['vel'].tolist(),
                     E=[None if not np.isfinite(e) else round(float(e), 3) for e in X['Ecol']], nS=X['nS'].tolist(), rinfo=X['R']['info'],
                     cands=[dict((q, p[q]) for q in ('v', 'atoms', 'area', 'why', 'c', 'E', 'hyp', 'info', 'touch')) | dict(mask=np.packbits(p['mask'].ravel())) for p in logc])
    return good, logc, dinfo


def rot_pt(clip, a, b, c):
    """full-res point c of frame a projected into frame b by the camera rotation (static point at infinity)"""
    Rr, t = clip.rel(a, b); K = C.M.KH; q = K @ Rr @ np.linalg.inv(K) @ np.array([c[0], c[1], 1.0]); return q[0] / q[2], q[1] / q[2]


def link(P, clip=None):
    """P: {f: [prop]} -> list of tracks [(f, prop)] (greedy, motion-predicted centroid or overlap, gaps <= 1 frame).
    TL (T77 item 1): gaps up to TGAP frames; the prediction = the last centroid moved by the camera rotation plus dt x the proposal's
    static-relative velocity (v is measured against the static surroundings, so the camera's own image motion must be added)."""
    if PP['TL']: return link_tl(P, clip)
    tracks = []; open_ = []
    for f in sorted(P):
        nxt = []; used = set()
        for tr in open_:
            lf, lp = tr[-1]
            if f - lf > 2 * max(1, PP['STRIDE']): tracks.append(tr); continue
            best = None
            for i, p in enumerate(P[f]):
                if i in used: continue
                dt = f - lf; pxy = (lp['c'][0] + dt * lp['v'][0], lp['c'][1] + dt * lp['v'][1])
                d = np.hypot(p['c'][0] - pxy[0], p['c'][1] - pxy[1]); ov = (p['mask'] & lp['mask']).sum() / max(1, min(p['area'], lp['area']))
                if d <= max(PP['LINKD'], 0.5 * np.sqrt(max(p['area'], lp['area']))) or ov >= 0.3:
                    if best is None or d < best[0]: best = (d, i)
            if best is not None: used.add(best[1]); tr.append((f, P[f][best[1]])); nxt.append(tr)
            elif f - lf <= max(1, PP['STRIDE']): nxt.append(tr)
            else: tracks.append(tr)
        for i, p in enumerate(P[f]):
            if i not in used: nxt.append([(f, p)])
        open_ = nxt
    return tracks + open_


def link_tl(P, clip):
    tracks = []; open_ = []; G = int(PP['TGAP'])
    for f in sorted(P):
        nxt = []; used = set()
        for tr in open_:
            lf, lp = tr[-1]
            if f - lf > G: tracks.append(tr); continue
            best = None; dt = f - lf
            try: rx, ry = rot_pt(clip, lf, f, lp['c'])
            except Exception: rx, ry = lp['c']
            for i, p in enumerate(P[f]):
                if i in used: continue
                pxy = (rx + dt * lp['v'][0], ry + dt * lp['v'][1])
                d = np.hypot(p['c'][0] - pxy[0], p['c'][1] - pxy[1]); ov = (p['mask'] & lp['mask']).sum() / max(1, min(p['area'], lp['area']))
                if d <= max(PP['LINKD'], 0.5 * np.sqrt(max(p['area'], lp['area']))) + 0.5 * dt or ov >= 0.3:
                    if best is None or d < best[0]: best = (d, i)
            if best is not None: used.add(best[1]); tr.append((f, P[f][best[1]])); nxt.append(tr)
            else: nxt.append(tr)
        for i, p in enumerate(P[f]):
            if i not in used: nxt.append([(f, p)])
        open_ = nxt
    return tracks + open_


def tl_accept(tr):
    """TL (T77 item 1): a track is accepted when >= TN verified proposals (each already shows displacement growing with lag in one
    direction vs static) agree on one law: consecutive static-relative velocities within cos >= TCOS and magnitude ratio [0.5, 2], spread
    over >= 2 distinct frames; frames spanned (f1 - f0 + 1) and not consecutive proposals count. HUG: a proposal above the area cap stays
    only in a track that also holds a non-huge proposal with a smaller area (a verified track that grows: approach / retreat).
    Returns the (possibly reduced) track or None."""
    if PP['HUG']:
        nh = [p['area'] for _, p in tr if not p.get('huge')]
        tr = [(f, p) for f, p in tr if not p.get('huge') or (nh and min(nh) < p['area'])]
    if len(tr) < PP['TN'] or tr[-1][0] - tr[0][0] + 1 < PP['TSPAN']: return None
    vs = [np.array(p['v']) for _, p in tr]
    for a, b in zip(vs[:-1], vs[1:]):
        na, nb = np.hypot(*a), np.hypot(*b)
        if na < 1e-6 or nb < 1e-6: continue
        if a @ b / (na * nb) < PP['TCOS'] or not 0.5 <= nb / na <= 2.0:
            if not (tr[0][1].get('scale') or tr[-1][1].get('scale')): return None
    return tr


def track_ok(tr):
    """consistent direction along the track (median cos between consecutive velocities)"""
    vs = [np.array(p['v']) for _, p in tr]; cs = []
    for a, b in zip(vs[:-1], vs[1:]):
        na, nb = np.hypot(*a), np.hypot(*b)
        if na > 1e-6 and nb > 1e-6: cs.append(a @ b / (na * nb))
    return (np.median(cs) if cs else 1.0) >= PP['TCOS']


def obj_vel(fr, oi, f):
    """half-res image velocity (px / frame, full-res px / 2) of detector object oi from its centroids at f -+ 2 (None if unknown)"""
    def cen(h):
        for o, p in fr.get(h, []):
            if o == oi: ys, xs = np.nonzero(C.up(p)); return np.array([xs.mean(), ys.mean()]) / 2 if len(xs) else None
        return None
    a, b = cen(f - 2), cen(f + 2)
    if a is None or b is None: a, b = cen(f - 1), cen(f + 1); dt = 2
    else: dt = 4
    return None if a is None or b is None else 2.0 * (b - a) / dt          # full-res px / frame (compared with 2 x candidate v)


def watch_set():
    w = {}
    for it in [x for x in os.environ.get('WATCH', '').split(';') if x]:
        t, rg = it.split(':'); a, b = rg.split('-'); w.setdefault(t, []).append((int(a), int(b)))
    return w


def dedupe():
    """MODE=dedupe (after oos72): a proposal object is dropped at a frame where a verified detector object covers >= OVL of it."""
    st, tags = sys.argv[1], sys.argv[2:]
    IN, OUT = os.environ['IN'], os.environ['OUT']; os.makedirs(OUT, exist_ok=True); nd = nk = 0
    isp = lambda o: PP['ID0'] <= o % 100000 < PP['ID0'] + 10000
    for tag in tags:
        for fn in sorted(glob.glob(f'{IN}/{tag}_*.pkl')):
            A = pickle.load(open(fn, 'rb')); fr = {}
            for f, v in A['frames'].items():
                det = np.zeros((H, W), bool)
                for o, p in v:
                    if not isp(o): det |= C.up(p)
                det = cv2.dilate(det.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0; nv = []
                for o, p in v:
                    if isp(o):
                        m = C.up(p)
                        if (m & det).sum() >= PP['OVL'] * max(m.sum(), 1): nd += 1; continue
                        nk += 1
                    nv.append((o, p))
                fr[f] = nv
            Bd = dict(A); Bd['frames'] = fr; pickle.dump(Bd, open(f'{OUT}/{os.path.basename(fn)}', 'wb'))
    print(f'dedupe75 {st} {len(tags)} tags: proposal regions kept {nk}, dropped as duplicates {nd}', flush=True)


def main():
    if os.environ.get('MODE') == 'dedupe': return dedupe()
    st, tags = sys.argv[1], sys.argv[2:]
    IN, OUT = os.environ['IN'], os.environ['OUT']; os.makedirs(OUT, exist_ok=True)
    pl = open(os.environ.get('PLOG', f'{OUT}/prop76.jsonl'), 'a'); cl_ = open(os.environ['CANDLOG'], 'a') if os.environ.get('CANDLOG') else None
    DBG = []; WS = watch_set(); tt = time.time(); nfr = 0
    FR = os.environ.get('FRAMES')
    for tag in tags:
        clip = C.clip_of(st, tag); pal = TX.palette(clip); t1 = time.time(); nf = 0; REJ.clear()
        for fn in sorted(glob.glob(f'{IN}/{tag}_*.pkl')):
            A = pickle.load(open(fn, 'rb')); a, b = A['a'], A['b']; nf += b - a + 1
            fr = {f: list(v) for f, v in A['frames'].items()}
            Pp = {}; Pall = {}
            if os.environ.get('MODE') == 'relink':
                # ablation: re-link the dumped accepted proposals of a full run, dropping those that need a switched-off item
                Dp = pickle.load(open(f"{os.environ['PROPDUMP']}/{os.path.basename(fn)}", 'rb'))
                for f, ps in Dp.items():
                    q_ = []
                    for p in ps:
                        if (not PP['EIN'] and p.get('ein')) or (not PP['SCV'] and p.get('scale')) or (not PP['PRS'] and p.get('peri_old')): continue
                        if not PP['HUG'] and p.get('huge'): continue
                        if PP['COV'] and p.get('covrej'): continue
                        p = dict(p); p['mask'] = np.unpackbits(p['mask'])[:H * W].reshape(H, W).astype(bool); q_.append(p)
                    if q_: Pp[f] = q_
            for f in range(a, b + 1):
                if os.environ.get('MODE') == 'relink': break
                if FR and not (int(FR.split('-')[0]) <= f <= int(FR.split('-')[1])): continue
                if PP['STRIDE'] > 1 and f % PP['STRIDE']: continue
                objs = [cv2.resize(C.up(p).astype(np.uint8), (WW, WH), interpolation=cv2.INTER_AREA) > 0 for oi, p in fr.get(f, [])]
                ovel = [obj_vel(fr, oi, f) for oi, p in fr.get(f, [])]
                wt = any(a0 <= f <= b0 for a0, b0 in WS.get(tag, []))
                ps, lc, info = frame_props(clip, f, pal, objs, dbg=wt, ovel=ovel)
                if ps: Pall[f] = ps
                if ps and PP['COV']: ps = [p for p in ps if not p.get('covrej')]
                if ps: Pp[f] = ps
                if cl_ is not None:
                    for p in lc: cl_.write(json.dumps(dict(tag=tag, g=f, why=p['why'], area=p['area'], c=[round(x, 1) for x in p['c']], v=[round(x, 2) for x in p['v']], E=p['E'],
                                                           hyp=p['hyp'], touch=p['touch'], info={k: (str(v) if isinstance(v, dict) else v) for k, v in p['info'].items()})) + '\n')
                if info is not None: DBG.append(dict(tag=tag, g=int(f), **info))
            if os.environ.get('PROPDUMP') and os.environ.get('MODE') != 'relink':
                os.makedirs(os.environ['PROPDUMP'], exist_ok=True)
                pickle.dump({f: [dict((q, (np.packbits(v_.ravel()) if q == 'mask' else v_)) for q, v_ in p.items() if q not in ('mh', 'info')) for p in ps] for f, ps in Pall.items()},
                            open(f"{os.environ['PROPDUMP']}/{os.path.basename(fn)}", 'wb'))
            used = set(int(o) % 100000 for v in fr.values() for o, _ in v) | set(int(o) for o in A.get('objs', {}))
            nid = PP['ID0']
            for tr in link(Pp, clip):
                if PP['TL']:
                    tr = tl_accept(tr)
                    if tr is None: rej('track_tl'); continue
                else:
                    if PP['HUG']:
                        nh = [p['area'] for _, p in tr if not p.get('huge')]; tr = [(f, p) for f, p in tr if not p.get('huge') or (nh and min(nh) < p['area'])]
                    if len(tr) < PP['TMIN']: rej('track_short'); continue
                    if not track_ok(tr): rej('track_dir'); continue
                while nid in used: nid += 1
                used.add(nid); ST['tracks'] += 1; ST['track_frames'] += len(tr)
                for f, p in tr: fr.setdefault(f, []).append((nid, np.packbits(p['mask'].ravel())))
                pl.write(json.dumps(dict(tag=tag, id=nid, f0=tr[0][0], f1=tr[-1][0], n=len(tr), area=[p['area'] for _, p in tr], fs=[f for f, _ in tr],
                                         flags=[[int(p.get('huge', 0)), int(p.get('scale', 0)), int(p.get('ein', 0))] for _, p in tr],
                                         sc=[[p.get('lam'), p.get('cov')] for _, p in tr], area0=[p['area'] for _, p in tr],
                                         v=[[round(x, 2) for x in p['v']] for _, p in tr], c=[[round(x, 1) for x in p['c']] for _, p in tr])) + '\n')
            Bd = dict(A); Bd['frames'] = {f: fr[f] for f in sorted(fr)}; Bd['prop76'] = dict(PP)
            pickle.dump(Bd, open(f'{OUT}/{os.path.basename(fn)}', 'wb'))
        nfr += nf
        pl.write(json.dumps(dict(tag=tag, rej=dict(REJ))) + '\n'); pl.flush()
        with open(f'{OUT}/time75_{tag}.txt', 'w') as fh: fh.write(f'{time.time() - t1:.2f} {nf}\n')
    if os.environ.get('DBG75'): pickle.dump(DBG, open(os.environ['DBG75'], 'wb'))
    print(f'prop76 {st} {len(tags)} tags {nfr} frames {json.dumps({k: (round(v, 1) if isinstance(v, float) else v) for k, v in ST.items()})} {time.time() - tt:.0f} s', flush=True)


if __name__ == '__main__':
    main()
