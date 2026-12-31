"""t74/prop74.py SET TAG [TAG ...]: T74 detector-level region-correspondence proposals (design 055 §124, user rule 2026-12-30).
Env IN = detector chunk dir (t61e C12_S3+S4 format), OUT = output chunk dir (same format, proposal objects added with new ids),
PP = 'K=V,...' overrides, PLOG = jsonl (one line per proposal track), DBG74 = pkl of per-frame region graphs for WATCH frames,
WATCH = 'tag:g0-g1;...'.

Per frame g, ONCE for the whole image at working scale SC (half res):
1. REGION GRAPH: tex69 texture-statistics regions of the half-res frame; per region: interior px (weight 1) + a 1-working-px band of the
   colours just outside its boundary (weight BW), centroid, adjacency, image-border flag.
2. MATCHING to frames g+k (k in LAGS): frame g+k is warped into g by the camera rotation (rho = 0); every region is matched as one piece over
   integer shifts [-D, D]^2 (Lab distance in units of the frame's noise tau, capped).
3. STATIC LAW with a depth offset per region: the static position of region r in g+k is rs_k + parallax_r(rho) (rho in [0, RHOX * RHOMAX],
   the exact epipolar segment at r's centroid), rs_k = common ego residual shift of the frame (fitted on textured unique regions,
   min over rho per region = the same depth freedom), tolerance +-1 working px. rho is ONE value per region for all lags.
4. Region verdict per lag: S if the static cost is (near) the best and distinguishable; M if the static cost is clearly worse than the best,
   the best is unique and lies off the static set; else U (unknown, never evidence). Mover law per region = constant image velocity
   relative to the static law (m_k = k v); a region is MOVING if >= NLAG lags are M and on its law, with lags on BOTH sides, and no S lag.
5. GROUPS: adjacent moving regions whose velocities agree (translation + scale about the group centre, growing / shrinking counts) form
   one proposal; area >= PMIN full px, not mostly at the image border, not huge; proposals overlapping a detector object are skipped.
6. Per chunk: proposals linked over consecutive frames (motion-predicted centroid / overlap) into tracks of >= TMIN frames; each track
   becomes one new detector object (id ID0 + n) and goes through oos72 / hold72 like every other seed."""
import sys, os, glob, pickle, json, time
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
sys.path.insert(0, f'{N}/t66'); sys.path.insert(0, f'{N}/t72'); sys.path.insert(0, f'{N}/t69')
import common61b as C, bg66 as BG, tex69 as TX
import numpy as np, cv2
H, W = C.H, C.W
PP = dict(LAGS=(-4, -2, 2, 4), D=8, RSW=4, NRHO=11, RHOX=1.25, CAP=3.0, BW=0.5, MINR=8, M1=0.15, M2=0.35, M2M=0.12, UQ=0.25, VIS=0.8, STOL=0.5,
          OFF=1.5, LAWT=1.0, LAWF=0.25, NLAG=3, PMIN=40, VMIN=0.375, GT=0.35, GF=0.3, BMAX=0.3, AMAX=0.15, OVL=0.3, OVL0=2.0, TMIN=4, ID0=60000, BPER=0.25, PARD=0.25, VPERP=0.375, RHOEXT=16.0,
          TAU0=3.0, TEXU=1, LINKD=6.0, GR0=4.0, WG0=0.05, WMIN=6.0, VMAX=2.0, VSTEP=0.25, VS0=0.25, VUQ=0.6, EM=0.12, ESIDE=0.5)
for kv in [x for x in os.environ.get('PP', '').split(',') if x]:
    k, v = kv.split('=')
    if k in PP and not isinstance(PP[k], tuple): PP[k] = type(PP[k])(float(v))
WW, WH = W // 2, H // 2
ST = dict(frames=0, regions=0, moving=0, props=0, skip_ovl=0, tracks=0, track_frames=0, t=0.0, t_seg=0.0, t_match=0.0)
_HL = {}


def half_lab(clip, f):
    k = (clip.tag, f)
    if k not in _HL:
        if len(_HL) > 24: _HL.pop(next(iter(_HL)))
        _HL[k] = cv2.resize(BG.blab(clip, f), (WW, WH), interpolation=cv2.INTER_AREA)
    return _HL[k]


def adjacency(lab):
    a = np.concatenate([np.stack([lab[:, :-1].ravel(), lab[:, 1:].ravel()], 1), np.stack([lab[:-1].ravel(), lab[1:].ravel()], 1)])
    a = a[a[:, 0] != a[:, 1]]; a = np.sort(a, 1)
    if not len(a): return {}
    u, c = np.unique(a, axis=0, return_counts=True)
    return {(int(i), int(j)): int(k) for (i, j), k in zip(u, c)}


def frame_props(clip, g, pal, detm, dbg=False):
    """proposals at frame g: list of dict(mask (full res bool), v (full px / frame), regions, area)"""
    t0 = time.time(); ST['frames'] += 1
    lags = [k for k in PP['LAGS'] if 0 <= g + k < clip.n]
    if len(lags) < PP['NLAG'] or not any(k < 0 for k in lags) or not any(k > 0 for k in lags): return [], None
    im2 = cv2.resize(clip.img(g), (WW, WH), interpolation=cv2.INTER_AREA)
    S = TX.segment(np.ascontiguousarray(im2), pal); lab = S['lab']; n = S['n']; ST['t_seg'] += time.time() - t0
    P = WH * WW; labf = lab.ravel(); cnt = np.bincount(labf, minlength=n).astype(np.float64); ST['regions'] += n
    k3 = np.ones((3, 3), np.uint8)
    rows = [np.arange(P)]; cols = [labf]; vals = [np.ones(P, np.float32)]
    for r in range(n):
        if cnt[r] < PP['MINR']: continue
        rm = (lab == r).astype(np.uint8); band = np.nonzero(((cv2.dilate(rm, k3) > 0) & (rm == 0)).ravel())[0]
        rows.append(band); cols.append(np.full(len(band), r)); vals.append(np.full(len(band), PP['BW'], np.float32))
    Mc = np.zeros((P, n), np.float32); np.add.at(Mc, (np.concatenate(rows), np.concatenate(cols)), np.concatenate(vals))
    # evidence weight per px: local colour gradient (uniform interiors carry no displacement evidence and must not dilute the edges)
    Lg0 = half_lab(clip, g); gx_ = cv2.Sobel(Lg0, cv2.CV_32F, 1, 0, ksize=3) / 8; gy_ = cv2.Sobel(Lg0, cv2.CV_32F, 0, 1, ksize=3) / 8
    wg = np.clip(np.sqrt((gx_ ** 2 + gy_ ** 2).sum(-1)) / PP['GR0'], PP['WG0'], 1.0).astype(np.float32).ravel()
    Mc *= wg[:, None]
    wc = Mc.sum(0)
    ys, xs = np.mgrid[0:WH, 0:WW]; cx = np.bincount(labf, weights=xs.ravel().astype(float), minlength=n) / np.maximum(cnt, 1)
    cy = np.bincount(labf, weights=ys.ravel().astype(float), minlength=n) / np.maximum(cnt, 1)
    border = np.zeros(n); bm = np.zeros((WH, WW), bool); bm[0] = bm[-1] = True; bm[:, 0] = bm[:, -1] = True
    np.add.at(border, lab[bm], 1); border = border / np.maximum(cnt, 1)
    # perimeter share on the image border (content leaving / entering the view = unknown)
    lp = np.pad(lab, 1, constant_values=-1); edge = np.zeros((WH, WW), bool)
    for dy_, dx_ in ((0, 1), (2, 1), (1, 0), (1, 2)): edge |= lp[dy_:dy_ + WH, dx_:dx_ + WW] != lab
    pin = np.bincount(lab[edge & ~bm], minlength=n).astype(float); pim = np.bincount(lab[bm], minlength=n).astype(float); pb = pim / np.maximum(pin + pim, 1)
    adj = adjacency(lab)
    Lg = half_lab(clip, g); D = PP['D']; sh = np.array([(dx, dy) for dy in range(-D, D + 1) for dx in range(-D, D + 1)]); ns = len(sh)
    gi = lambda dx, dy: (dy + D) * (2 * D + 1) + (dx + D)
    K = C.M.KH; Ki = np.linalg.inv(K)
    pf = np.stack([2 * xs.ravel() + 0.5, 2 * ys.ravel() + 0.5, np.ones(P)])          # working px centre -> full res
    pc = np.stack([2 * cx + 0.5, 2 * cy + 0.5, np.ones(n)])
    rhos = np.linspace(0, PP['RHOX'] * BG.BP['RHOMAX'], PP['NRHO'])
    PER = {}
    for k in lags:
        h = g + k; Rr, t = clip.rel(g, h); A = K @ Rr @ Ki; b = K @ t
        xp, yp = np.meshgrid(np.arange(-D, WW + D), np.arange(-D, WH + D)); pp = np.stack([2 * xp.ravel() + 0.5, 2 * yp.ravel() + 0.5, np.ones(xp.size)])
        q = A @ pp; qx = ((q[0] / q[2] - 0.5) / 2).reshape(xp.shape).astype(np.float32); qy = ((q[1] / q[2] - 0.5) / 2).reshape(xp.shape).astype(np.float32)
        q0 = A @ pc; x0 = q0[0] / q0[2]; y0 = q0[1] / q0[2]
        off = np.zeros((n, len(rhos), 2))
        for j, rho in enumerate(rhos):
            q1 = q0 + rho * b[:, None]; off[:, j, 0] = (q1[0] / q1[2] - x0) / 2; off[:, j, 1] = (q1[1] / q1[2] - y0) / 2
        Lh = half_lab(clip, h); Lb = cv2.remap(Lh, qx, qy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        ivb = ((qx >= 0) & (qx <= WW - 1) & (qy >= 0) & (qy <= WH - 1)).astype(np.float32)
        sw = np.lib.stride_tricks.sliding_window_view
        DS = np.zeros((2 * D + 1, 2 * D + 1, WH, WW), np.float32)
        for ch in range(3): DS += (sw(np.ascontiguousarray(Lb[..., ch]), (WH, WW)) - Lg[..., ch]) ** 2
        DS = np.sqrt(DS).reshape(ns, P); IV = np.ascontiguousarray(sw(ivb, (WH, WW))).reshape(ns, P)
        tau = max(PP['TAU0'], 2.0 * float(np.median(DS.min(0))))
        DC = np.minimum(DS / tau, PP['CAP']) * IV
        Cc = DC @ Mc; Vc = IV @ Mc; Cc = Cc / np.maximum(Vc, 1e-6); vis = Vc / np.maximum(wc, 1e-6)
        Cc[vis < PP['VIS']] = PP['CAP']; Cc[:, wc < PP['WMIN']] = PP['CAP']
        PER[k] = (Cc, vis, off, tau)
    ST['t_match'] += time.time() - t0
    # ---- common ego residual shift per lag (min over rho per region = same depth freedom as the static law)
    best = {k: np.argmin(PER[k][0], 0) for k in lags}
    def lookup(Cc, px, py, tol=None):
        """cost at fractional grid position (min over the +-tol neighbourhood), CAP outside the grid"""
        tol = PP['STOL'] if tol is None else tol
        out = np.full(px.shape, PP['CAP']); s_ = int(np.ceil(tol))
        for ddy in range(-s_, s_ + 1):
            for ddx in range(-s_, s_ + 1):
                if np.hypot(ddx, ddy) > tol + 1e-6: continue
                ix = np.rint(px).astype(int) + ddx; iy = np.rint(py).astype(int) + ddy; ok = (np.abs(ix) <= D) & (np.abs(iy) <= D)
                v = np.full(px.shape, PP['CAP']); rr = np.broadcast_to(np.arange(Cc.shape[1])[:, None], px.shape) if px.ndim == 2 else np.arange(Cc.shape[1])
                v[ok] = Cc[((iy + D) * (2 * D + 1) + (ix + D))[ok], rr[ok]]; out = np.minimum(out, v)
        return out
    RS = {}; uqr = {}
    for k in lags:
        Cc, vis, off, tau = PER[k]; c1 = Cc.min(0); b_ = best[k]
        far = np.hypot(sh[:, None, 0] - sh[b_][None, :, 0], sh[:, None, 1] - sh[b_][None, :, 1]) > 2.0
        cf = np.where(far, Cc, np.inf).min(0); uqr[k] = cf >= c1 + PP['UQ']
        sel = uqr[k] & (cnt >= 20) & (vis.min(0) >= PP['VIS']) & (border < PP['BMAX'])
        bs = (np.inf, 0, 0)
        if sel.sum() >= 3:
            wr = np.minimum(cnt[sel], 400.0)
            for sy in range(-PP['RSW'], PP['RSW'] + 1):
                for sx in range(-PP['RSW'], PP['RSW'] + 1):
                    f = lookup(Cc[:, sel], sx + off[sel, :, 0], sy + off[sel, :, 1], 0.0).min(1) - c1[sel]
                    v = float((np.minimum(f, 1.0) * wr).sum())
                    if v < bs[0] - 1e-9: bs = (v, sx, sy)
        RS[k] = (bs[1], bs[2])
    # ---- static law per region: one rho for all lags
    SC_ = {k: lookup(PER[k][0], RS[k][0] + PER[k][2][:, :, 0], RS[k][1] + PER[k][2][:, :, 1]) for k in lags}   # n x nrho
    js = np.argmin(sum(SC_[k] - PER[k][0].min(0)[:, None] for k in lags), 1)
    verd = {}; law = {}; sveto = {}; mov = np.zeros(n, bool); vel = np.zeros((n, 2))
    for r in range(n):
        V = []
        if cnt[r] < PP['MINR']: verd[r] = []; continue
        for k in lags:
            Cc, vis, off, tau = PER[k]; c = Cc[:, r]; c1 = float(c.min()); bi = int(best[k][r]); cs = float(SC_[k][r, js[r]])
            spx = RS[k][0] + off[r, js[r], 0]; spy = RS[k][1] + off[r, js[r], 1]
            dsf = np.hypot(sh[:, 0] - spx, sh[:, 1] - spy); ca = float(c[dsf > PP['STOL'] + 1.5].min()) if (dsf > PP['STOL'] + 1.5).any() else np.inf
            m_ = (float(sh[bi, 0] - spx), float(sh[bi, 1] - spy))
            if vis[:, r].min() < PP['VIS']: vd = 'U'
            elif cs <= c1 + PP['M1'] and ca >= cs + PP['M2']: vd = 'S'
            elif cs >= c1 + PP['M2M'] and uqr[k][r] and np.hypot(*m_) > PP['OFF'] and abs(sh[bi, 0]) < D and abs(sh[bi, 1]) < D: vd = 'M'
            else: vd = 'U'
            V.append((k, vd, m_, round(cs - c1, 3)))
        verd[r] = V
        if any(vd == 'S' for _, vd, _, _ in V): sveto[r] = True
    # ---- joint mover law over all lags (constant image velocity v relative to the region's static law): cost sum_k C_k(static_k + k v)
    vg = np.arange(-PP['VMAX'], PP['VMAX'] + 1e-6, PP['VSTEP']); VX, VY = [q.ravel() for q in np.meshgrid(vg, vg)]; vn = np.hypot(VX, VY)
    JC = {-1: np.zeros((n, len(VX))), 1: np.zeros((n, len(VX)))}; NL = {-1: 0, 1: 0}
    for k in lags:
        Cc, vis, off, tau = PER[k]; c1 = Cc.min(0)
        bx = RS[k][0] + off[np.arange(n), js, 0]; by = RS[k][1] + off[np.arange(n), js, 1]
        JC[int(np.sign(k))] += lookup(Cc, bx[:, None] + k * VX[None], by[:, None] + k * VY[None], 0.0) - c1[:, None]; NL[int(np.sign(k))] += 1
    JT = JC[-1] + JC[1]; nl = NL[-1] + NL[1]
    sv = vn <= PP['VS0'] + 1e-6; mvv = vn >= PP['VMIN'] - 1e-6
    for r in range(n):
        if cnt[r] < PP['MINR'] or wc[r] < PP['WMIN'] or sveto.get(r) or pb[r] > PP['BPER']: continue
        sc_ = JT[r, sv].min(); i = int(np.argmin(np.where(mvv, JT[r], np.inf))); mc_ = JT[r, i]
        E = (sc_ - mc_) / nl; Es = [(JC[s_][r, sv].min() - JC[s_][r, i]) / max(NL[s_], 1) for s_ in (-1, 1)]
        far = np.hypot(VX - VX[i], VY - VY[i]) > PP['VUQ']
        uq = (JT[r, far & mvv].min() - mc_) / nl if (far & mvv).any() else 0.0
        law[r] = (round(float(E), 3), [round(float(x), 3) for x in Es], round(float(VX[i]), 2), round(float(VY[i]), 2), round(float(uq), 3))
        if E >= PP['EM'] and min(Es) >= PP['EM'] * PP['ESIDE']:
            # parallax guard: velocity along the region's epipolar direction that a NEARER static surface (rho up to RHOEXT, beyond the
            # searched range, e.g. near floor or a slanted surface) would produce is a possible depth error -> unknown; motion across it, or
            # against it (would need negative depth), stays evidence
            kx = max(lags, key=abs); dv = (PER[kx][2][r, -1] - PER[kx][2][r, 0]) / kx; dn = float(np.hypot(*dv))
            if dn >= PP['PARD'] / rhos[-1]:
                u = dv / dn; vv_ = np.array([VX[i], VY[i]]); vpar = float(vv_ @ u); vp = float(np.hypot(*(vv_ - vpar * u)))
                ext = (PP['RHOEXT'] - rhos[js[r]]) * dn / rhos[-1]
                if vp < PP['VPERP'] and 0 < vpar <= ext + PP['VPERP']: law[r] = law[r] + ('par', round(vp, 2), round(vpar, 2), round(ext, 2)); continue
            mov[r] = True; vel[r] = (VX[i], VY[i])
    ST['moving'] += int(mov.sum())
    # ---- groups: adjacent moving regions with agreeing velocity (translation + scale)
    par = list(range(n))
    def fd(a):
        while par[a] != a: par[a] = par[par[a]]; a = par[a]
        return a
    for (i, j), _ in adj.items():
        if mov[i] and mov[j]:
            dv = np.hypot(*(vel[i] - vel[j])); tol = PP['GT'] + PP['GF'] * max(np.hypot(*vel[i]), np.hypot(*vel[j]))
            # scale: velocity difference may grow with the centroid distance (looming) up to 3 % per frame
            tol += 0.03 * np.hypot(cx[i] - cx[j], cy[i] - cy[j])
            if dv <= tol: par[fd(i)] = fd(j)
    groups = {}
    for r in np.nonzero(mov)[0]: groups.setdefault(fd(r), []).append(int(r))
    props = []
    for gr in groups.values():
        a_ = cnt[gr].sum()
        if len(gr) >= 3:
            X = np.array([[cx[r], cy[r]] for r in gr]); c0 = (X * cnt[gr, None]).sum(0) / a_
            A = np.zeros((2 * len(gr), 3)); A[0::2, 0] = 1; A[1::2, 1] = 1; A[0::2, 2] = X[:, 0] - c0[0]; A[1::2, 2] = X[:, 1] - c0[1]
            bb = vel[gr].ravel(); w_ = np.repeat(np.minimum(cnt[gr], 200.0), 2); p, *_ = np.linalg.lstsq(A * w_[:, None], bb * w_, rcond=None)
            res = np.hypot(*(A @ p - bb).reshape(-1, 2).T); tv = np.hypot(p[0], p[1])
            gr = [r for r, e in zip(gr, res) if e <= PP['GT'] + PP['GF'] * tv + 0.05]; a_ = cnt[gr].sum()
            if not gr: continue
        mk = np.isin(lab, gr)
        full = cv2.resize(mk.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
        full = cv2.morphologyEx(full.astype(np.uint8), cv2.MORPH_CLOSE, k3) > 0
        area = int(full.sum()); bfrac = float((border[gr] * cnt[gr]).sum() / max(a_, 1))
        why = None
        if area < PP['PMIN']: why = 'small'
        elif bfrac > PP['BMAX']: why = 'border'
        elif area > PP['AMAX'] * H * W: why = 'huge'
        elif detm is not None and (full & detm).sum() >= PP['OVL0'] * area: why = 'det'; ST['skip_ovl'] += 1
        v_ = (vel[gr] * cnt[gr, None]).sum(0) / max(a_, 1) * 2.0
        ys_, xs_ = np.nonzero(full)
        pr = dict(mask=full, v=(float(v_[0]), float(v_[1])), regions=gr, area=area, why=why, c=(float(xs_.mean()), float(ys_.mean())) if area else (0.0, 0.0))
        props.append(pr)
    good = [p for p in props if p['why'] is None]; ST['props'] += len(good)
    ST['t'] += time.time() - t0
    info = None
    if dbg:
        info = dict(lab=lab.astype(np.int16), n=n, verd={int(r): v for r, v in verd.items()}, law={int(r): v for r, v in law.items()}, mov=mov.tolist(), vel=vel.tolist(), rs={int(k): v for k, v in RS.items()},
                    rho=[float(rhos[j]) for j in js], props=[dict((q, p[q]) for q in ('v', 'regions', 'area', 'why', 'c')) | dict(mask=np.packbits(p['mask'].ravel())) for p in props])
    return good, info


def link(P):
    """P: {f: [prop]} -> list of tracks [(f, prop)] (greedy, motion-predicted centroid or overlap, gaps <= 1 frame)"""
    tracks = []; open_ = []
    for f in sorted(P):
        nxt = []; used = set()
        for tr in open_:
            lf, lp = tr[-1]
            if f - lf > 2: tracks.append(tr); continue
            best = None
            for i, p in enumerate(P[f]):
                if i in used: continue
                dt = f - lf; pxy = (lp['c'][0] + dt * lp['v'][0], lp['c'][1] + dt * lp['v'][1])
                d = np.hypot(p['c'][0] - pxy[0], p['c'][1] - pxy[1]); ov = (p['mask'] & lp['mask']).sum() / max(1, min(p['area'], lp['area']))
                if d <= max(PP['LINKD'], 0.5 * np.sqrt(max(p['area'], lp['area']))) or ov >= 0.3:
                    if best is None or d < best[0]: best = (d, i)
            if best is not None: used.add(best[1]); tr.append((f, P[f][best[1]])); nxt.append(tr)
            elif f - lf <= 1: nxt.append(tr)
            else: tracks.append(tr)
        for i, p in enumerate(P[f]):
            if i not in used: nxt.append([(f, p)])
        open_ = nxt
    return tracks + open_


def watch_set():
    w = {}
    for it in [x for x in os.environ.get('WATCH', '').split(';') if x]:
        t, rg = it.split(':'); a, b = rg.split('-'); w.setdefault(t, []).append((int(a), int(b)))
    return w


def dedupe():
    """MODE=dedupe (after oos72): a proposal object (id ID0..ID0+9999) is dropped at a frame where a verified detector object covers
    >= OVL of it (7x7-dilated) - it duplicates a detector object that survived oos72."""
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
    print(f'dedupe74 {st} {len(tags)} tags: proposal regions kept {nk}, dropped as duplicates {nd}', flush=True)


def main():
    if os.environ.get('MODE') == 'dedupe': return dedupe()
    st, tags = sys.argv[1], sys.argv[2:]
    IN, OUT = os.environ['IN'], os.environ['OUT']; os.makedirs(OUT, exist_ok=True)
    pl = open(os.environ.get('PLOG', f'{OUT}/prop74.jsonl'), 'a'); DBG = []; WS = watch_set(); tt = time.time(); nfr = 0
    FR = os.environ.get('FRAMES')    # optional 'g0-g1' restriction (diagnosis)
    for tag in tags:
        clip = C.clip_of(st, tag); pal = TX.palette(clip); t1 = time.time(); nf = 0
        for fn in sorted(glob.glob(f'{IN}/{tag}_*.pkl')):
            A = pickle.load(open(fn, 'rb')); a, b = A['a'], A['b']; nf += b - a + 1
            fr = {f: list(v) for f, v in A['frames'].items()}
            Pp = {}
            for f in range(a, b + 1):
                if FR and not (int(FR.split('-')[0]) <= f <= int(FR.split('-')[1])): continue
                detm = np.zeros((H, W), bool)
                for oi, p in fr.get(f, []): detm |= C.up(p)
                detm = cv2.dilate(detm.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
                wt = any(a0 <= f <= b0 for a0, b0 in WS.get(tag, []))
                ps, info = frame_props(clip, f, pal, detm, dbg=wt)
                if ps: Pp[f] = ps
                if info is not None: DBG.append(dict(tag=tag, g=int(f), **info))
            used = set(int(o) % 100000 for v in fr.values() for o, _ in v) | set(int(o) for o in A.get('objs', {}))
            nid = PP['ID0']; ntr = 0
            for tr in link(Pp):
                if len(tr) < PP['TMIN']: continue
                while nid in used: nid += 1
                used.add(nid); ST['tracks'] += 1; ST['track_frames'] += len(tr); ntr += 1
                for f, p in tr: fr.setdefault(f, []).append((nid, np.packbits(p['mask'].ravel())))
                pl.write(json.dumps(dict(tag=tag, id=nid, f0=tr[0][0], f1=tr[-1][0], n=len(tr), area=[p['area'] for _, p in tr],
                                         v=[[round(x, 2) for x in p['v']] for _, p in tr], c=[[round(x, 1) for x in p['c']] for _, p in tr])) + '\n')
            Bd = dict(A); Bd['frames'] = {f: fr[f] for f in sorted(fr)}; Bd['prop74'] = dict(PP)
            pickle.dump(Bd, open(f'{OUT}/{os.path.basename(fn)}', 'wb'))
        nfr += nf
        with open(f'{OUT}/time74_{tag}.txt', 'w') as fh: fh.write(f'{time.time() - t1:.2f} {nf}\n')
    if os.environ.get('DBG74'): pickle.dump(DBG, open(os.environ['DBG74'], 'wb'))
    print(f'prop74 {st} {len(tags)} tags {nfr} frames {json.dumps({k: (round(v, 1) if isinstance(v, float) else v) for k, v in ST.items()})} {time.time() - tt:.0f} s', flush=True)


if __name__ == '__main__':
    main()
