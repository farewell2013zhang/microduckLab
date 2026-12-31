"""t74/rco74.py SET TAG [TAG ...]: T74 outline completion = rco73 with ADDITIONS ONLY and the fixed add rule (design 055 §124).
Fixed add rule: an outside region r adjacent to the object joins only if
 it has its OWN correspondence evidence (user correction 2026-12-30; colour similarity never decides or justifies an add): r re-matched with the object's px and a 2-px band around the
     object masked out of its window (interior + outside band), clearly on the mover law (static cost >= best + M2O, unique, on the law)
     and clearly off the static law at >= NLAG lags, no static lag. Thin (eroded < THIN of the window) or small (< OWNMIN working px)
     masked windows = unknown -> not added. No removals (REM=0, SEE=0). GRP: adjacent outside regions each with >= 1 lag on the
     mover law and no static lag are grouped (joint correspondence) and the group is tested as one masked window.
 Boundary class BY MOTION (recorded / drawn): interior = both sides under the same law at >= NLAG lags, outer = different laws, else unknown.
--- rco73 doc follows ---
t73/rco73.py SET TAG [TAG ...]: T73 region-correspondence outline step (design 055 §123, user rule 2026-12-30).
Env IN = hold72 output chunk dir (MRG split OFF), OUT = output chunk dir, RP = 'K=V,...' overrides, RLOG = jsonl of changes,
DBG74R = pkl of region graphs for changed / watched frames, WATCH = 'tag:g0-g1;tag:g0-g1'.

Per output region m (held regions only with SC=0, every region with SC=1) at frame g:
1. REGION GRAPH: crop = m's box + margin; regions = tex69 texture-statistics regions (palette + gradient histograms, merged while the two
   sides differ no more than the surface's own variability, so grain stays in one region). Adjacency edges are labelled INTERIOR (similar
   colour distributions of the two interiors, Hellinger < DI) or OUTER (different).
2. REGION MATCHING to frames g+k (k in LAGS): frame g+k is warped into g by the static projection (camera pose + fitted inverse depth of the
   surrounding ring + lib72 ego residual shift). Each region (its interior colours + a 2-px band of the colours outside its boundary, weight
   BW) is matched as one piece over a window of displacements -> cost per displacement (Lab distance in units of the static ring noise).
   A gain-invariant interior TEXTURE match (local contrast-normalised L) is done for textured interiors (the see-through test: floor
   texture continues through a shadow).
3. MOTION LAWS: static law = displacement within the parallax / residual tolerance of 0. Per lag: STATIC if the static set is (near) the
   best AND distinguishable from displacements away from it (aperture / uniform = unknown, not static); MOVING if the static set is
   clearly worse than the best. One mover law per lag (translation + scale about the object centre, robust fit over the moving regions
   inside m). Region verdict over lags: static (>= 2 static lags or >= 2 interior-texture-static lags, no moving lag), moving (>= 2
   moving lags, no static), else unknown.
4. OBJECT OUTLINE: regions inside m that are static are removed (only when the object has moving regions >= MVA of its area, and >= KEEP of
   it stays); an unknown region tied to removed regions only by interior-class edges and to the moving part only by outer-class edges
   follows them; adjacent outside regions moving on the mover law at >= 2 lags (bounded, not at the crop border) are added; unknown keeps
   its previous status. The result is the connected part holding the moving regions, closed by 1 px."""
import sys, os, glob, pickle, json, time
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
sys.path.insert(0, f'{N}/t66'); sys.path.insert(0, f'{N}/t72'); sys.path.insert(0, f'{N}/t69')
import common61b as C, bg66 as BG, lib72 as L72, tex69 as TX
import numpy as np, cv2
H, W = C.H, C.W
RP = dict(SC=1, LAGS=(-4, -2, 2, 4), SLAGS=(-8, -4, -2, 2, 4, 8), SLOWV=1.0, DMIN=4, DMAX=14, DK=0.4, BW=0.5, CAP=3.0, M1=0.15, M2=0.35,
          RS0=1.0, AWAY=2.0, UQ=0.25, MINR=10, TXMIN=12, TXE=1.5, TM1=0.12, TM2=0.25, DI=0.35, MVA=0.1, KEEP=0.3, ADDMAX=0.5, ADDR=0.6,
          LAWT=1.5, LAWF=0.15, NLAG=2, CELL=6, CELLR=60, CELLMIN=12, CELLG=3, SEE=1, RW0=4, PADMAX=40, LMIN=2.5, NUQ=1, LPRI=1, PROP=1, ADD=1, REM=0, M2O=0.5, UQO=0.35, OWNMIN=20, THIN=0.3, FIX=1, GRP=1, HALF=6000, MINA=20, PADM=12)
for kv in [x for x in os.environ.get('RP', '').split(',') if x]:
    k, v = kv.split('=')
    if k in RP and not isinstance(RP[k], tuple): RP[k] = type(RP[k])(float(v))
ST = dict(add_grp=0, add_out=0, rej_out_noown=0, rej_out_thin=0, rej_int_ownstatic=0, calls=0, rem=0, rem_px=0, add=0, add_px=0, keepguard=0, nomover=0, t=0.0, changed=0)
_TC = {}


def tex_img(clip, f):
    """local contrast-normalised L (gain-invariant texture), cached."""
    k = (clip.tag, f)
    if k not in _TC:
        if len(_TC) > 60: _TC.pop(next(iter(_TC)))
        Lf = cv2.cvtColor(clip.img(f), cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32)
        hp = Lf - cv2.GaussianBlur(Lf, (0, 0), 2.0); e = np.sqrt(cv2.GaussianBlur(hp * hp, (0, 0), 3.0))
        _TC[k] = (hp / (e + 2.0)).astype(np.float32), e.astype(np.float32)
    return _TC[k]


def warp_pad(clip, g, h, box, rhofit, rs, D, sc):
    """frame h (blurred Lab and texture image) warped into g's crop grid extended by D (in working px) on each side, static projection
    with the fitted ring depth (edge-replicated) + the ego residual shift rs; sc = working scale (1 or 0.5)."""
    y0, y1, x0, x1 = box; Dp = int(np.ceil(D / sc))
    hh, ww = y1 - y0, x1 - x0
    rp = cv2.copyMakeBorder(rhofit, Dp, Dp, Dp, Dp, cv2.BORDER_REPLICATE)
    yy, xx = np.mgrid[y0 - Dp:y1 + Dp, x0 - Dp:x1 + Dp].astype(np.float64)
    K = C.M.KH; Ki = np.linalg.inv(K); Rr, t = clip.rel(g, h)
    P = np.stack([xx.ravel(), yy.ravel(), np.ones(xx.size)]); q = K @ Rr @ Ki @ P + rp.ravel()[None] * (K @ t)[:, None]
    qx = (q[0] / q[2]).reshape(xx.shape).astype(np.float32) + np.float32(rs[0]); qy = (q[1] / q[2]).reshape(xx.shape).astype(np.float32) + np.float32(rs[1])
    ib = (qx >= 0) & (qx <= W - 1) & (qy >= 0) & (qy <= H - 1)
    Lb = cv2.remap(BG.blab(clip, h), qx, qy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    Tt, _ = tex_img(clip, h); Tb = cv2.remap(Tt, qx, qy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    if sc != 1:
        sz = (int(round((ww + 2 * Dp) * sc)), int(round((hh + 2 * Dp) * sc)))
        Lb = cv2.resize(Lb, sz, interpolation=cv2.INTER_AREA); Tb = cv2.resize(Tb, sz, interpolation=cv2.INTER_AREA)
        ib = cv2.resize(ib.astype(np.uint8), sz, interpolation=cv2.INTER_NEAREST) > 0
    # parallax direction / size per unit inverse depth at the crop centre (working px)
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1); pc = K @ Rr @ Ki @ np.array([cx, cy, 1.0]); bv = K @ t
    r0 = float(np.median(rhofit)); q0 = pc + r0 * bv; q1 = pc + (r0 + 1.0) * bv
    dpar = float(np.hypot(q1[0] / q1[2] - q0[0] / q0[2], q1[1] / q1[2] - q0[1] / q0[2])) * sc
    return Lb, Tb, ib, dpar


def adjacency(lab, n):
    a = np.concatenate([np.stack([lab[:, :-1].ravel(), lab[:, 1:].ravel()], 1), np.stack([lab[:-1].ravel(), lab[1:].ravel()], 1)])
    a = a[a[:, 0] != a[:, 1]]; a = np.sort(a, 1)
    if not len(a): return {}
    u, c = np.unique(a, axis=0, return_counts=True)
    return {(int(i), int(j)): int(k) for (i, j), k in zip(u, c)}


def outline(clip, g, m, excl, speed, trk, dbg=None):
    """returns (new mask, info)"""
    t0 = time.time(); ST['calls'] += 1
    a = int(m.sum())
    if a < RP['MINA']: return m, None
    n_ = clip.n; slow = speed < RP['SLOWV']
    lags = [k for k in (RP['SLAGS'] if slow else RP['LAGS']) if 0 <= g + k < n_]
    if len(lags) < 2: return m, None
    past = [g + k for k in lags if k < 0]; fut = [g + k for k in lags if k > 0]
    R = L72.stat_maps2(clip, g, m, excl, past, fut)
    if R is None: return m, None
    y0, y1, x0, x1 = R['box']; hh, ww = y1 - y0, x1 - x0
    sc = 1.0 if hh * ww <= RP['HALF'] else 0.5
    img = np.ascontiguousarray(clip.img(g)[y0:y1, x0:x1])
    S = TX.segment(img, TX.palette(clip)); lab0 = S['lab']; n = S['n']
    exr = excl[y0:y1, x0:x1] if excl is not None else np.zeros((hh, ww), bool)
    Lg = BG.blab(clip, g)[y0:y1, x0:x1]; Tg, Eg = tex_img(clip, g); Tg = Tg[y0:y1, x0:x1]; Eg = Eg[y0:y1, x0:x1]
    mr = m[y0:y1, x0:x1]
    if sc != 1:
        sz = (int(round(ww * sc)), int(round(hh * sc)))
        lab = cv2.resize(lab0.astype(np.int32), sz, interpolation=cv2.INTER_NEAREST); Lw = cv2.resize(Lg, sz, interpolation=cv2.INTER_AREA)
        Tw = cv2.resize(Tg, sz, interpolation=cv2.INTER_AREA); Ew = cv2.resize(Eg, sz, interpolation=cv2.INTER_AREA)
        exw = cv2.resize(exr.astype(np.uint8), sz, interpolation=cv2.INTER_NEAREST) > 0
    else: lab, Lw, Tw, Ew, exw = lab0, Lg, Tg, Eg, exr
    hw, wwk = lab.shape; P = hw * wwk; labf = lab.ravel()
    # ---- region graph: per-region weights (interior + outside boundary band), texture interiors, boundary classes
    cnt = np.bincount(labf, minlength=n).astype(np.float64)
    Mc = np.zeros((P, n), np.float32); Mc[np.arange(P), labf] = 1.0
    k5 = np.ones((5, 5), np.uint8); k3 = np.ones((3, 3), np.uint8)
    Mt = np.zeros((P, n), np.float32); txok = np.zeros(n, bool)
    noise_e = float(np.median(Ew)) if Ew.size else 1.0
    for r in range(n):
        if cnt[r] < RP['MINR']: continue
        rm = (lab == r).astype(np.uint8)
        band = (cv2.dilate(rm, k5) > 0) & (rm == 0) & ~exw
        Mc[band.ravel(), r] += RP['BW']
        ie = (cv2.erode(rm, k3) > 0) & ~exw
        if ie.sum() >= RP['TXMIN'] and float(Ew[ie].mean()) >= 2.0 * RP['TXE']:
            Mt[ie.ravel(), r] = 1.0; txok[r] = True
    Mc[exw.ravel()] = 0
    wc = Mc.sum(0); wt = Mt.sum(0)
    ci = np.argmax(S['F'][..., :S['nc']], -1); hc = np.zeros((n, S['nc'])); np.add.at(hc, (lab0.ravel(), ci.ravel()), 1)
    hc /= np.maximum(hc.sum(1, keepdims=True), 1)
    adj = adjacency(lab0, n)
    bcls = {e: ('int' if np.sqrt(max(0.0, 1 - np.sqrt(hc[e[0]] * hc[e[1]]).sum())) < RP['DI'] else 'out') for e in adj}
    mrw = cv2.resize(mr.astype(np.uint8), (wwk, hw), interpolation=cv2.INTER_NEAREST) > 0 if sc != 1 else mr
    ins = np.bincount(labf[mrw.ravel()], minlength=n).astype(np.float64)
    inside = (ins >= 0.5 * cnt) & (cnt >= RP['MINR'])
    border = np.zeros(n, bool); border[np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))] = True
    ys, xs = np.nonzero(lab >= 0); cxr = np.bincount(labf, weights=xs.astype(float), minlength=n) / np.maximum(cnt, 1)
    cyr = np.bincount(labf, weights=ys.astype(float), minlength=n) / np.maximum(cnt, 1)
    my, mx = np.nonzero(mrw); c0 = np.array([mx.mean(), my.mean()]) if len(mx) else np.array([wwk / 2, hw / 2])
    # ---- T74 candidates (outside regions touching the object); own windows are built after the verdicts (object + 2-px band masked)
    rb_ = max(1, int(round(2 * sc))); objd = cv2.dilate(mrw.astype(np.uint8), np.ones((2 * rb_ + 1,) * 2, np.uint8)) > 0   # 2 full-res px band
    cand = [r for r in range(n) if not inside[r] and not border[r] and cnt[r] >= RP['MINR'] and any(e for e in adj if r in e and (inside[e[0]] if e[1] == r else inside[e[1]]))]
    STORE = {}
    # ---- region matching per lag
    V = {r: [] for r in range(n)}    # per lag: (k, verdict 'S'/'M'/'U', best shift, unique, tex verdict)
    LAW = {}
    # see-through cells: textured eroded interior px of big inside regions, CELL x CELL working px
    cl = RP['CELL']; ncx = (wwk + cl - 1) // cl; cid = ((np.arange(hw)[:, None] // cl) * ncx + (np.arange(wwk)[None] // cl)).ravel()
    ncell = int(cid.max()) + 1; bigr = np.zeros(n, bool)
    for r in range(n): bigr[r] = inside[r] and cnt[r] >= RP['CELLR'] and txok[r]
    selp = (Mt[np.arange(P), labf] > 0) & bigr[labf]
    Mce = np.zeros((P, ncell), np.float32); Mce[np.nonzero(selp)[0], cid[selp]] = 1.0
    cok = Mce.sum(0) >= RP['CELLMIN']; CV = {c: [] for c in np.nonzero(cok)[0]}
    # mover displacement prior per lag from the object's own track (centroid in h minus the static projection of the centroid in g)
    K = C.M.KH; Ki = np.linalg.inv(K); cg = trk.get(g)
    def sproj(h, rs):
        Rr, t = clip.rel(g, h); rho = float(R['rhofit'][int(np.clip(cg[1] - y0, 0, hh - 1)), int(np.clip(cg[0] - x0, 0, ww - 1))])
        q = K @ Rr @ Ki @ np.array([cg[0], cg[1], 1.0]) + rho * (K @ t); return q[0] / q[2] + rs[0], q[1] / q[2] + rs[1]
    PRI = {}
    for k in lags:
        h = g + k; rs = L72.resid_shift(R, h) if L72.EP['RS'] else (0.0, 0.0); PRI[k] = (rs, None)
    if cg is not None:
        ob = {}
        for hh_ in sorted(trk):
            if hh_ != g and abs(hh_ - g) <= 8 and trk[hh_] is not None:
                rs_ = PRI[hh_ - g][0] if (hh_ - g) in PRI else (L72.resid_shift(R, hh_) if 0 <= hh_ < n_ else (0.0, 0.0))
                qx, qy = sproj(hh_, rs_); ob[hh_ - g] = (trk[hh_][0] - qx, trk[hh_][1] - qy)
        for k in lags:
            if k in ob: p_ = ob[k]
            elif ob:
                kk = min(ob, key=lambda q: (abs(q - k), -q * k)); p_ = (ob[kk][0] * k / kk, ob[kk][1] * k / kk)
            else: p_ = None
            PRI[k] = (PRI[k][0], p_)
    for k in lags:
        h = g + k; rs, pri = PRI[k]
        shs = {(dx, dy) for dy in range(-RP['RW0'], RP['RW0'] + 1) for dx in range(-RP['RW0'], RP['RW0'] + 1)}
        if pri is not None:
            px_, py_ = pri[0] * sc, pri[1] * sc; pn = np.hypot(px_, py_); Dv = int(np.clip(3 + RP['DK'] * pn, 3, RP['DMAX']))
            st = 1 if Dv <= 5 else 2; cx_, cy_ = int(round(px_)), int(round(py_))
            shs |= {(cx_ + dx, cy_ + dy) for dy in range(-Dv, Dv + 1, st) for dx in range(-Dv, Dv + 1, st)}
        else:
            Dv = int(round(RP['DMAX'] * sc)); shs |= {(dx, dy) for dy in range(-Dv, Dv + 1, 2) for dx in range(-Dv, Dv + 1, 2)}
        sh = np.array(sorted(shs)); ns = len(sh)
        Dw = int(min(np.abs(sh).max() + 1, RP['PADMAX'])); keep_ = (np.abs(sh) < Dw).all(1); sh = sh[keep_]; ns = len(sh)
        Lb, Tb, ib, dpar = warp_pad(clip, g, h, R['box'], R['rhofit'], rs, Dw, sc)
        if Lb.shape[0] < hw + 2 * Dw or Lb.shape[1] < wwk + 2 * Dw:
            Lb = cv2.copyMakeBorder(Lb, 0, max(0, hw + 2 * Dw - Lb.shape[0]), 0, max(0, wwk + 2 * Dw - Lb.shape[1]), cv2.BORDER_REPLICATE)
            Tb = cv2.copyMakeBorder(Tb, 0, max(0, hw + 2 * Dw - Tb.shape[0]), 0, max(0, wwk + 2 * Dw - Tb.shape[1]), cv2.BORDER_REPLICATE)
            ib = np.pad(ib, ((0, max(0, hw + 2 * Dw - ib.shape[0])), (0, max(0, wwk + 2 * Dw - ib.shape[1]))))
        rs0 = RP['RS0'] + dpar * max(BG.BP['DRB'] * float(np.median(R['rhofit'])), BG.BP['DR0'])
        # noise unit: median colour distance of the static projection on the ring outside the object
        z = np.sqrt(((Lb[Dw:Dw + hw, Dw:Dw + wwk] - Lw) ** 2).sum(-1)); ringw = ~(cv2.dilate(mrw.astype(np.uint8), k5) > 0) & ~exw
        tau = max(3.0, float(np.median(z[ringw]))) if ringw.sum() >= 20 else 6.0
        DC = np.empty((ns, P), np.float32); DT = np.empty((ns, P), np.float32); IV = np.empty((ns, P), np.float32)
        for i, (dx, dy) in enumerate(sh):
            Ls = Lb[Dw + dy:Dw + dy + hw, Dw + dx:Dw + dx + wwk]; Ts = Tb[Dw + dy:Dw + dy + hw, Dw + dx:Dw + dx + wwk]
            DC[i] = np.minimum(np.sqrt(((Ls - Lw) ** 2).sum(-1)) / tau, RP['CAP']).ravel()
            DT[i] = np.minimum(np.abs(Ts - Tw), 2.0).ravel(); IV[i] = ib[Dw + dy:Dw + dy + hw, Dw + dx:Dw + dx + wwk].ravel()
        Cc = (DC * IV) @ Mc; Vc = IV @ Mc; Cc = Cc / np.maximum(Vc, 1e-6)    # ns x n mean costs over visible px
        vis = Vc / np.maximum(wc, 1e-6)
        DTI = DT * IV; Ct = DTI @ Mt / np.maximum(IV @ Mt, 1e-6)
        dist0 = np.hypot(sh[:, 0], sh[:, 1]); sset = dist0 <= rs0; aset = dist0 > rs0 + RP['AWAY']
        def tverd(t_):
            ts = float(t_[sset].min()); tb = float(t_[aset].min()) if aset.any() else np.inf; t1 = float(t_.min())
            if ts <= t1 + RP['TM1'] and tb >= ts + RP['TM2']: return 'S'
            if ts >= t1 + RP['TM2']: return 'M'
            return None
        for r in range(n):
            if cnt[r] < RP['MINR'] or wc[r] <= 0: continue
            if vis[:, r].min() < 0.7: V[r].append((k, 'U', None, False, None)); continue
            c = Cc[:, r]; ib_ = int(np.argmin(c)); c1 = float(c[ib_]); cs = float(c[sset].min()); ca = float(c[aset].min()) if aset.any() else np.inf
            far = np.hypot(sh[:, 0] - sh[ib_, 0], sh[:, 1] - sh[ib_, 1]) > 2.0
            uq = bool(far.any() and float(c[far].min()) >= c1 + RP['UQ'])
            if cs <= c1 + RP['M1'] and ca >= cs + RP['M2']: vd = 'S'
            elif cs >= c1 + RP['M2'] and not sset[ib_]: vd = 'M'
            else: vd = 'U'
            tv = tverd(Ct[:, r]) if txok[r] else None
            V[r].append((k, vd, (float(sh[ib_, 0]) / sc, float(sh[ib_, 1]) / sc), uq, tv))
        STORE[k] = (DC * IV, IV, sset.copy(), aset.copy(), sh.copy())
        if CV:
            Cce = DTI @ Mce / np.maximum(IV @ Mce, 1e-6)
            for c_ in CV: CV[c_].append((k, tverd(Cce[:, c_])))
        # mover law at this lag (translation + scale about the object centre), robust, from unique moving regions inside the object
        rr = [r for r in range(n) if inside[r] and V[r] and V[r][-1][0] == k and V[r][-1][1] == 'M' and V[r][-1][3]]
        if rr:
            X = np.array([[cxr[r] - c0[0], cyr[r] - c0[1]] for r in rr]) / sc; Y = np.array([V[r][-1][2] for r in rr]); w_ = np.minimum(cnt[rr], 400.0)
            if len(rr) >= 3:
                A = np.zeros((2 * len(rr), 3)); A[0::2, 0] = 1; A[1::2, 1] = 1; A[0::2, 2] = X[:, 0]; A[1::2, 2] = X[:, 1]
                b = Y.ravel(); ww_ = np.repeat(w_, 2)
                for _ in range(3):
                    p, *_ = np.linalg.lstsq(A * ww_[:, None], b * ww_, rcond=None); res = np.abs(A @ p - b)
                    ww_ = np.repeat(w_, 2) / np.maximum(1.0, res / 1.5)
                LAW[k] = (float(p[0]), float(p[1]), float(np.clip(p[2], -0.3, 0.3)))
            else:
                t_ = (Y * w_[:, None]).sum(0) / w_.sum(); LAW[k] = (float(t_[0]), float(t_[1]), 0.0)
    # ---- law assignment over the lags where the mover law is distinguishable from the static law
    if RP['LPRI']:
        # the mover law must explain the object's own track (hold / detector centroid displacement) where that is known
        for k in list(LAW):
            pr = PRI[k][1]
            if pr is not None and np.hypot(LAW[k][0] - pr[0], LAW[k][1] - pr[1]) > max(3.0, 0.5 * np.hypot(pr[0], pr[1])): LAW.pop(k)
    DL = [k for k, (tx, ty, sg) in LAW.items() if np.hypot(tx, ty) >= RP['LMIN']]
    def agrees(r, k, s):
        tx, ty, sg = LAW[k]; px = tx + sg * (cxr[r] - c0[0]) / sc; py = ty + sg * (cyr[r] - c0[1]) / sc
        return np.hypot(s[0] - px, s[1] - py) <= RP['LAWT'] + RP['LAWF'] * np.hypot(tx, ty)
    verd = {}; nlaw = {}
    for r in range(n):
        sv = mv = wm = 0
        for k, vd, s, uq, tv in V[r]:
            if k not in DL: continue
            if vd == 'S' or tv == 'S': sv += 1
            elif vd == 'M' and (uq or RP['NUQ']) and agrees(r, k, s): mv += 1
            elif vd == 'M' or tv == 'M': wm += 1
        nlaw[r] = mv
        verd[r] = 'S' if sv >= RP['NLAG'] and mv == 0 and wm == 0 else 'M' if mv >= 1 and sv == 0 and mv + wm >= RP['NLAG'] else 'U'
    def onlaw(r): return nlaw[r]
    # ---- T74 boundary class BY MOTION (user 2026-12-30): interior = both sides match under the same law (both on the mover law, or both
    # static) at >= NLAG lags; outer = different laws (one static, one on the mover law) at >= NLAG lags; else unknown. No colour class.
    LV = {r: {k: (vd, s_) for k, vd, s_, uq, tv in V[r] if k in DL} for r in range(n)}
    def lawof(r, k):
        q = LV[r].get(k)
        if q is None: return None
        if q[0] == 'S': return 'S'
        if q[0] == 'M' and agrees(r, k, q[1]): return 'M'
        return None
    mcls = {}
    for e in adj:
        same = diff = 0
        for k in DL:
            a_, b_ = lawof(e[0], k), lawof(e[1], k)
            if a_ is None or b_ is None: continue
            if a_ == b_: same += 1
            else: diff += 1
        mcls[e] = 'int' if same >= RP['NLAG'] and diff == 0 else 'out' if diff >= RP['NLAG'] and same == 0 else 'unk'
    def own_eval(rm_, cx_, cy_):
        """own correspondence evidence of the window rm_ (object + 2-px band already masked): (#lags M on the law, #lags S, why)"""
        nn_ = int(rm_.sum())
        if nn_ < RP['OWNMIN']: return 0, 0, 'small'
        if (cv2.erode(rm_.astype(np.uint8), k3) > 0).sum() < RP['THIN'] * nn_: return 0, 0, 'thin'
        band_ = (cv2.dilate(rm_.astype(np.uint8), k5) > 0) & ~rm_ & ~objd & ~exw
        w_ = np.zeros(P, np.float32); w_[rm_.ravel()] = 1.0; w_[band_.ravel()] += RP['BW']; om = os_ = 0
        for k in DL:
            DCIV, IV_, ss_, as_, sh_ = STORE[k]; vv = IV_ @ w_
            if (vv / max(w_.sum(), 1e-6)).min() < 0.7: continue
            c = (DCIV @ w_) / np.maximum(vv, 1e-6); ib_ = int(np.argmin(c)); c1 = float(c[ib_]); cs = float(c[ss_].min()); ca = float(c[as_].min()) if as_.any() else np.inf
            far = np.hypot(sh_[:, 0] - sh_[ib_, 0], sh_[:, 1] - sh_[ib_, 1]) > 2.0
            uq = bool(far.any() and float(c[far].min()) >= c1 + RP['UQO'])
            if cs <= c1 + RP['M1'] and ca >= cs + RP['M2']: os_ += 1
            elif cs >= c1 + RP['M2O'] and not ss_[ib_] and uq:
                tx, ty, sg = LAW[k]; px = tx + sg * (cx_ - c0[0]) / sc; py = ty + sg * (cy_ - c0[1]) / sc
                if np.hypot(sh_[ib_, 0] / sc - px, sh_[ib_, 1] / sc - py) <= RP['LAWT'] + RP['LAWF'] * np.hypot(tx, ty): om += 1
        return om, os_, 'ok'
    mova = sum(ins[r] for r in range(n) if verd[r] == 'M' and inside[r])
    cells = {c_: ('S' if sum(1 for k, v in q if k in DL and v == 'S') >= RP['NLAG'] and not any(k in DL and v == 'M' for k, v in q) else 'U') for c_, q in CV.items()}
    info = dict(g=int(g), n=int(n), sc=sc, law={int(k): [round(x, 2) for x in v] for k, v in LAW.items()}, dl=DL, mova=round(float(mova / max(ins.sum(), 1)), 3), rem=[], add=[], why='')
    rem = set(); addr = set(); remc = np.zeros((hw, wwk), bool)
    if len(DL) < RP['NLAG'] or mova < max(RP['MINR'], RP['MVA'] * ins.sum()):
        ST['nomover'] += 1; info['why'] = 'no mover law'
    else:
        if RP['REM']:
            rem = {r for r in range(n) if inside[r] and verd[r] == 'S'}
            if RP['SEE'] and cells:
                # see-through: static-textured cells connected to the object's outer boundary (a shadow / light patch on the floor)
                sc_ = np.zeros(ncell, bool)
                for c_, v in cells.items(): sc_[c_] = v == 'S'
                cm = (sc_[cid].reshape(hw, wwk)) & (Mce.sum(1).reshape(hw, wwk) > 0)
                cm = cv2.morphologyEx(cm.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((cl, cl), np.uint8)) > 0
                cm &= mrw
                nb_, cc_ = cv2.connectedComponents(cm.astype(np.uint8), connectivity=4)
                outer = (cv2.dilate((~mrw).astype(np.uint8), k3) > 0) & mrw
                for q in range(1, nb_):
                    qm = cc_ == q
                    if (qm & outer).sum() >= 2 and qm.sum() >= RP['CELLG'] * cl * cl * 0.5: remc |= qm
                if remc.any(): info['see'] = int(remc.sum() / sc ** 2)
            if RP['PROP'] and rem:
                for r in range(n):
                    if not inside[r] or verd[r] != 'U' or r in rem: continue
                    nb = [(e, bcls[e]) for e in adj if r in e]
                    other = lambda e: e[0] if e[1] == r else e[1]
                    ti = [other(e) for e, c in nb if c == 'int' and inside[other(e)]]
                    tm = [other(e) for e, c in nb if c == 'int' and verd[other(e)] == 'M']
                    if ti and not tm and all(o in rem or verd[o] == 'S' for o in ti) and any(o in rem for o in ti): rem.add(r)
        if RP['ADD']:
            def win(rs_):
                m_ = np.isin(lab, list(rs_)) & ~objd & ~exw; yy, xx = np.nonzero(m_)
                return m_, (xx.mean() if len(xx) else 0.0), (yy.mean() if len(yy) else 0.0)
            done = set()
            for r in cand:
                if verd[r] != 'M' or onlaw(r) < RP['NLAG'] or cnt[r] > RP['ADDR'] * ins.sum(): continue
                m_, x_, y_ = win([r]); om, os_, why = own_eval(m_, x_, y_)
                if om >= RP['NLAG'] and os_ == 0: addr.add(r); done.add(r); ST['add_out'] += 1; info.setdefault('addw', []).append((int(r), 'own', om, os_))
                elif why != 'ok': ST['rej_out_thin'] += 1; info.setdefault('rejw', []).append((int(r), why))
                else: ST['rej_out_noown'] += 1; info.setdefault('rejw', []).append((int(r), 'noown', om, os_))
            if RP['GRP']:
                # joint correspondence: adjacent outside regions that each have >= 1 lag on the mover law and no static lag, grouped and tested
                # as ONE window (over-segmented textured surfaces); the group joins only on its own evidence
                gc = [r for r in range(n) if not inside[r] and not border[r] and r not in done and cnt[r] >= 4 and nlaw[r] >= 1
                      and not any(vd == 'S' for k, vd, s_, uq, tv in V[r] if k in DL)]
                gs = set(gc); seen = set()
                for r0 in gc:
                    if r0 in seen: continue
                    comp = [r0]; seen.add(r0); i_ = 0
                    while i_ < len(comp):
                        x = comp[i_]; i_ += 1
                        for e in adj:
                            if x in e:
                                y = e[1] if e[0] == x else e[0]
                                if y in gs and y not in seen: seen.add(y); comp.append(y)
                    if len(comp) < 2 or not any(r in cand for r in comp) or cnt[comp].sum() > RP['ADDR'] * ins.sum(): continue
                    m_, x_, y_ = win(comp); om, os_, why = own_eval(m_, x_, y_)
                    if om >= RP['NLAG'] and os_ == 0:
                        addr |= set(comp); ST['add_grp'] += 1; info.setdefault('addw', []).append(([int(r) for r in comp], 'grp', om, os_))
                    else: info.setdefault('rejw', []).append(([int(r) for r in comp], 'grp-' + why, om, os_))
    out = mrw.copy() & ~remc
    for r in rem: out &= lab != r
    if addr:
        ad = np.zeros_like(out)
        for r in addr: ad |= lab == r
        ad &= ~exw
        if ad.sum() <= RP['ADDMAX'] * mrw.sum(): out |= ad
        else: addr = set()
    if rem or addr or remc.any():
        if out.sum() < RP['KEEP'] * mrw.sum(): ST['keepguard'] += 1; info['why'] = 'keep guard'; rem = set(); addr = set(); remc[:] = False; out = mrw.copy()
    if rem or addr or remc.any():
        movpx = np.zeros_like(out)
        for r in range(n):
            if verd[r] == 'M' and (inside[r] or r in addr): movpx |= lab == r
        movpx &= ~remc
        nc_, cc = cv2.connectedComponents(out.astype(np.uint8), connectivity=8)
        keep = np.unique(cc[out & movpx]); keep = keep[keep > 0]
        if len(keep): out = np.isin(cc, keep)
        out = (cv2.morphologyEx(out.astype(np.uint8), cv2.MORPH_CLOSE, k3) > 0) & (mrw | out)
    if sc != 1:
        o2 = cv2.resize(out.astype(np.uint8), (ww, hh), interpolation=cv2.INTER_NEAREST) > 0
        # keep the original full-res mask where nothing changed at working scale
        same = cv2.resize((out == mrw).astype(np.uint8), (ww, hh), interpolation=cv2.INTER_NEAREST) > 0
        out = np.where(same, mr, o2)
    res = m.copy(); res[y0:y1, x0:x1] = out
    nrem = int((m & ~res).sum()); nadd = int((res & ~m).sum())
    info['rem'] = [int(cnt[r] / sc ** 2) for r in rem]; info['add'] = [int(cnt[r] / sc ** 2) for r in addr]; info['nrem'] = nrem; info['nadd'] = nadd
    if nrem: ST['rem'] += 1; ST['rem_px'] += nrem
    if nadd: ST['add'] += 1; ST['add_px'] += nadd
    if dbg is not None or nrem or nadd:
        info['rec'] = dict(box=(y0, y1, x0, x1), sc=sc, lab=lab.astype(np.int16), verd=[verd[r] for r in range(n)], inside=inside.tolist(),
                           rem=sorted(rem), add=sorted(addr), remc=np.packbits(remc.ravel()), cells={int(c_): v for c_, v in cells.items()}, cell=cl, bcls={f'{i},{j}': c for (i, j), c in bcls.items()},
                           V={r: [(k, vd, s, uq, tv) for k, vd, s, uq, tv in V[r]] for r in range(n)}, mcls={f'{i},{j}': c_ for (i, j), c_ in mcls.items()} if 'mcls' in dir() else {})
    ST['t'] += time.time() - t0
    return res, info


def watch_set():
    w = {}
    for it in [x for x in os.environ.get('WATCH', '').split(';') if x]:
        t, rg = it.split(':'); a, b = rg.split('-'); w.setdefault(t, []).append((int(a), int(b)))
    return w


def main():
    st, tags = sys.argv[1], sys.argv[2:]
    IN, OUT = os.environ['IN'], os.environ['OUT']; os.makedirs(OUT, exist_ok=True)
    rl = open(os.environ.get('RLOG', f'{OUT}/rco74.jsonl'), 'a'); DBG = []; WS = watch_set(); tt = time.time(); nfr = 0
    for tag in tags:
        clip = C.clip_of(st, tag); t1 = time.time(); nf = 0; c0 = ST['calls']; tt0 = ST['t']
        for fn in sorted(glob.glob(f'{IN}/{tag}_*.pkl')):
            A = pickle.load(open(fn, 'rb')); nf += A['b'] - A['a'] + 1
            fr = A['frames']; tr = {}
            for f, v in fr.items():
                for oi, p in v: tr.setdefault(oi, {})[f] = p
            btr = {}    # per base object id (detector id = held id % 100000): the detector mask where it exists, else the held one
            for oi in sorted(tr):
                for f, p in tr[oi].items(): btr.setdefault(oi % 100000, {}).setdefault(f, (oi, f))
            cen = {}
            def centre(oi, f):
                if (oi, f) not in cen:
                    mm = C.up(tr[oi][f]); ys, xs = np.nonzero(mm); cen[(oi, f)] = (xs.mean(), ys.mean()) if len(xs) else None
                return cen[(oi, f)]
            newfr = {}
            for f in sorted(fr):
                v = fr[f]; ms = [C.up(p) for _, p in v]; nv = []
                for j, (oi, p) in enumerate(v):
                    if not RP['SC'] and oi < 100000: nv.append((oi, p)); continue
                    ex = np.zeros((H, W), bool)
                    for jj, mm in enumerate(ms):
                        if jj != j: ex |= mm
                    sp = []
                    for d in (-2, -1, 1, 2):
                        if f + d in tr[oi]:
                            a_, b_ = centre(oi, f), centre(oi, f + d)
                            if a_ is not None and b_ is not None: sp.append(np.hypot(a_[0] - b_[0], a_[1] - b_[1]) / abs(d))
                    speed = float(np.median(sp)) if sp else 2.0
                    wt = any(a0 <= f <= b0 for a0, b0 in WS.get(tag, []))
                    bt = btr[oi % 100000]; trk = {h: centre(*bt[h]) for h in range(f - 8, f + 9) if h in bt and h != f}; trk[f] = centre(oi, f)
                    try:
                        mo, info = outline(clip, f, ms[j], ex, speed, trk, dbg=True if wt else None)
                    except Exception as e:
                        import traceback; mo, info = ms[j], dict(why=f'error {e} ' + traceback.format_exc().replace(chr(10), ' | ')[-600:])
                    if info is not None and (info.get('nrem') or info.get('nadd')):
                        ST['changed'] += 1
                        nv.append((oi, np.packbits(mo.ravel())))
                    else: nv.append((oi, p))
                    if info is not None:
                        rec = info.pop('rec', None)
                        if info.get('nrem') or info.get('nadd') or info.get('why', '').startswith('error'):
                            rl.write(json.dumps(dict(info, tag=tag, obj=int(oi), speed=round(speed, 2))) + '\n')
                        if rec is not None and (wt or info.get('nrem') or info.get('nadd')):
                            DBG.append(dict(tag=tag, g=int(f), obj=int(oi), before=p, after=nv[-1][1], info=info, **rec))
                newfr[f] = nv
            Bd = dict(A); Bd['frames'] = newfr; Bd['rco74'] = dict((k, v) for k, v in RP.items())
            pickle.dump(Bd, open(f'{OUT}/{os.path.basename(fn)}', 'wb'))
        nfr += nf
        with open(f'{OUT}/time74r_{tag}.txt', 'w') as fh: fh.write(f'{time.time() - t1:.2f} {nf} {ST["calls"] - c0} {ST["t"] - tt0:.2f}\n')
    if os.environ.get('DBG74R'): pickle.dump(DBG, open(os.environ['DBG74R'], 'wb'))
    print(f'rco74 {st} {len(tags)} tags {nfr} frames {json.dumps(ST)} {time.time() - tt:.0f} s', flush=True)


if __name__ == '__main__':
    main()
