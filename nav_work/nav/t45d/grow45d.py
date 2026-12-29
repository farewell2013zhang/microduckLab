"""t45d/grow45d.py: design 055 T45d "saccade and hold" look test (offline, round 4). See HANDOFF.md.
The head holds still during each hold; judge only inside holds (frames with low SENSOR rotation rate). Candidate = colour-edge outline
region tracked by masked template matching (coarse-to-fine, large displacement), re-anchored on the outline each frame; background shift
from tiles consistent with ~0 own motion; per hold: X(t) = b + v t -> move (growth in one direction) / still (no growth >= 6 frames) /
cannot tell. Full-frame: T45c Look3 / Tracks3 restricted to hold frames + BGG gate on the whole-image fit.
Library: hold_flags, HoldTrack, hold_decide, Look4; case runner (main TAG) -> out/TAG.g45d{OUTSFX}.jsonl (T45c schema + hold info).
Env: P_SET 'K:V;..', ONLY, OUTSFX, TRUEC=1, CNOISE."""
import sys, os, json, time, math
os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np, cv2
cv2.setNumThreads(1)
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
for p in ('t45c', 't45b', 't45'): sys.path.insert(0, f'{N}/{p}')
import grow45c as C
B = C.B; G = B.G
P_DEF = dict(C.P_DEF); P_DEF.update(C.pset('OWNM:2;FVER:4;TA0:3;BVAL:1;TDEC:0.8;RS0:0.8'))   # T45c chosen h4 for the full-frame part
P_DEF.update(HOLDR=6.0, SR=28.0, HT0=2.0, HT0S=1.5, HZT=3.0, MON=0.6, HPC=0.5, HPF=0.6, HSIG=0.35, SCM=0.6, SCF=0.4, BGG=3.0, TXR=0.04, TXP=0.15,
             TXE=30.0, IOU=0.5, ZR=7.0, ZRM=60.0, TSD=3.0, BGM=2, SCA=0.8, BGA=2, ANCH=2, VETO=1, HW5=0.5, HH5=1.0, HW10=1.0, HH10=1.5, HMIN=3)
TH, TW = B.TH, B.TW
pset = lambda spec: {k: type(P_DEF[k])(float(v)) for k, v in (x.split(':') for x in filter(None, (spec or '').split(';')))}


def rot_rate(R, T):
    """deg/s between consecutive frames, median of 3 (gyro noise)"""
    R = np.asarray(R); tr = np.einsum('kij,kij->k', R[:-1], R[1:])
    r = np.r_[0.0, np.degrees(np.arccos(np.clip((tr - 1) / 2, -1, 1))) / np.maximum(np.diff(T), 1e-3)]
    rp = np.pad(r, 1, mode='edge'); return np.median(np.stack([rp[:-2], rp[1:-1], rp[2:]]), 0)


def hold_flags(R, T, P):
    """pair-still flag ps[k] = motion k-1 -> k below HOLDR; returns seg[k] = segment start frame index or -1 (frame k is a hold frame if
    it belongs to a run of >= 2 frames connected by still pairs)"""
    rr = rot_rate(R, T); n = len(rr); ps = rr < P['HOLDR']; seg = -np.ones(n, int); k = 1
    while k < n:
        if ps[k]:
            a = k - 1
            while k < n and ps[k]: k += 1
            seg[a:k] = a
        else: k += 1
    return seg, rr


def _sub(res, iy, ix):
    """subpixel peak by parabola"""
    def p1(a, b, c):
        d = a - 2 * b + c; return 0.0 if abs(d) < 1e-9 else float(np.clip(0.5 * (a - c) / d, -0.5, 0.5))
    h, w = res.shape
    dx = p1(res[iy, ix - 1], res[iy, ix], res[iy, ix + 1]) if 0 < ix < w - 1 else 0.0
    dy = p1(res[iy - 1, ix], res[iy, ix], res[iy + 1, ix]) if 0 < iy < h - 1 else 0.0
    return dy, dx


NEAR = float(os.environ.get('NEAR', '0.02')); MD = 7; LAMB = float(os.environ.get('LAMB', '0.002'))
DBG = os.environ.get('DBG') == '1'


def tmatch(g0, g1, zone, pred, sr):
    """masked NCC of zone (in g0, half res) in g1 around offset pred (dx, dy), range +-sr; coarse quarter-res then half-res refine.
    -> (dx, dy, score, edge_cut) or None"""
    H, W = g0.shape
    if MD > 1: zone = cv2.dilate(zone.astype(np.uint8), np.ones((MD, MD), np.uint8)) > 0   # include the outline edges (object boundary)
    ys, xs = np.nonzero(zone)
    if len(xs) < 6: return None
    y0, y1, x0, x1 = max(0, ys.min() - 2), min(H, ys.max() + 3), max(0, xs.min() - 2), min(W, xs.max() + 3)
    tpl = g0[y0:y1, x0:x1]; m = zone[y0:y1, x0:x1].astype(np.float32)
    if tpl.shape[0] < 4 or tpl.shape[1] < 4 or float(tpl[m > 0].std()) < 1.0: return None

    def search(t, mk, img, ox, oy, r, sc_=1.0):   # t placed at (ox, oy) top-left in img coordinates +- r
        h, w = t.shape; Hh, Ww = img.shape
        X0, Y0 = int(round(ox)) - r, int(round(oy)) - r; X1, Y1 = X0 + w + 2 * r, Y0 + h + 2 * r
        cx0, cy0, cx1, cy1 = max(0, X0), max(0, Y0), min(Ww, X1), min(Hh, Y1)
        if cx1 - cx0 < w + 2 or cy1 - cy0 < h + 2: return None
        res = cv2.matchTemplate(img[cy0:cy1, cx0:cx1], t, cv2.TM_CCOEFF_NORMED, mask=mk)
        res = np.nan_to_num(res, nan=-1.0, posinf=-1.0, neginf=-1.0)
        if LAMB > 0:   # weak motion prior around the prediction (no long slides along edges / stripes)
            yy, xx = np.mgrid[0:res.shape[0], 0:res.shape[1]]; res = res - LAMB * sc_ ** 2 * ((yy + cy0 - Y0 - r) ** 2 + (xx + cx0 - X0 - r) ** 2)
        mx = float(res.max()); cy_, cx_ = np.nonzero(res >= mx - NEAR)   # near-max positions: take the one closest to the prediction
        j = int(np.argmin((cy_ + cy0 - Y0 - r) ** 2 + (cx_ + cx0 - X0 - r) ** 2)); iy, ix = int(cy_[j]), int(cx_[j])
        dy, dx = _sub(res, iy, ix)
        cut = int((X0 < 0) + (Y0 < 0) + (X1 > Ww) + (Y1 > Hh))
        return cx0 + ix + dx, cy0 + iy + dy, float(res[iy, ix]), cut   # absolute top-left
    px, py = pred; cut0 = 0
    if sr > 4 and tpl.size > 64:
        tq = cv2.resize(tpl, (max(2, tpl.shape[1] // 2), max(2, tpl.shape[0] // 2)), interpolation=cv2.INTER_AREA)
        mq = (cv2.resize(m, (tq.shape[1], tq.shape[0]), interpolation=cv2.INTER_AREA) > 0.5).astype(np.float32)
        gq = cv2.resize(g1, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
        if mq.sum() >= 4:
            q = search(tq, mq, gq, (x0 + px) / 2, (y0 + py) / 2, int(math.ceil(sr / 2)), 2.0)
            if q is not None: px, py, cut0 = 2 * q[0] - x0, 2 * q[1] - y0, q[3]
        q = search(tpl, m, g1, x0 + px, y0 + py, 3)
    else:
        q = search(tpl, m, g1, x0 + px, y0 + py, int(math.ceil(sr)))
    if q is None: return None
    th_, tw_ = tpl.shape; cut = int(q[0] < 1) + int(q[1] < 1) + int(q[0] + tw_ > W - 1) + int(q[1] + th_ > H - 1)   # region at the image border
    return q[0] - x0, q[1] - y0, q[2], cut


def texture(g, zone, vec=False):
    """structure tensor eigenvalues over the zone -> (min eig, ratio[, unit normal of the dominant gradient])"""
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3); z = zone
    a, b, c = float((gx[z] ** 2).mean()), float((gx[z] * gy[z]).mean()), float((gy[z] ** 2).mean())
    tr = a + c; dt = math.sqrt(max((a - c) ** 2 / 4 + b * b, 0)); l1, l2 = tr / 2 + dt, tr / 2 - dt
    if not vec: return l2, l2 / max(l1, 1e-6)
    th = 0.5 * math.atan2(2 * b, a - c); return l2, l2 / max(l1, 1e-6), (math.cos(th), math.sin(th))


def shift_mask(z, dx, dy):
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(z.astype(np.float32), M, (z.shape[1], z.shape[0]), flags=cv2.INTER_LINEAR, borderValue=0) > 0.5


def bg_shift(F, zone, excl, P, mag):
    """background (own-motion residual) shift at the zone centroid: lag-1 tile flows (half px) outside the dilated zone / mover tiles,
    only tiles consistent with ~0 own motion, robust affine. -> (bx, by) half px, n tiles"""
    edge = mag > max(P['TEM'], 0.3 * float(np.percentile(mag[::2, ::2], 90)))
    E = edge[:TH * 8, :TW * 8].reshape(TH, 8, TW, 8); cnt = E.sum((1, 3))
    U = F[:TH * 8, :TW * 8].reshape(TH, 8, TW, 8, 2); TV = (U * E[..., None]).sum((1, 3)) / np.maximum(cnt, 1)[..., None]
    zt = cv2.resize(zone.astype(np.uint8), (TW, TH), interpolation=cv2.INTER_AREA) > 0
    zt = cv2.dilate((zt | (cv2.resize(zone.astype(np.float32), (TW, TH), interpolation=cv2.INTER_AREA) > 0)).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    sel = (cnt >= P['TCN']) & ~zt & ~excl & (np.hypot(TV[..., 0], TV[..., 1]) < P['BGG'])
    if sel.sum() < 6: return (0.0, 0.0), int(sel.sum())
    if P['BGA'] == 0:   # camera held: residual own motion ~ uniform shift (rotation error) -> robust weighted median translation
        y = TV[sel]; return (float(np.median(y[:, 0])), float(np.median(y[:, 1]))), int(sel.sum())
    if P['BGA'] == 2:   # camera held: residual sensor-rotation error = pan / tilt / roll field (u = a - c y, v = b + c x), robust LS
        yc = (np.arange(TH) * 8 + 4.0 - 160)[:, None].repeat(TW, 1)[sel] / 100; xc = (np.arange(TW) * 8 + 4.0 - 90)[None, :].repeat(TH, 0)[sel] / 100
        y = TV[sel]; n_ = len(y); Am = np.zeros((2 * n_, 3)); Am[0::2, 0] = 1; Am[1::2, 1] = 1; Am[0::2, 2] = -yc; Am[1::2, 2] = xc
        bv = y.reshape(-1); w = np.ones(2 * n_)
        for _ in range(4):
            th = np.linalg.solve((Am * w[:, None]).T @ Am + 1e-3 * np.eye(3), (Am * w[:, None]).T @ bv)
            e = (bv - Am @ th).reshape(-1, 2); en = np.hypot(e[:, 0], e[:, 1]); s0 = max(1.4826 * float(np.median(en)), 0.1)
            w = np.repeat(np.minimum(1.0, 1.5 * s0 / np.maximum(en, 1e-6)), 2)
        ys, xs = np.nonzero(zone); x = (xs.mean() - 90) / 100; yv = (ys.mean() - 160) / 100
        return (float(th[0] - th[2] * yv), float(th[1] + th[2] * x)), int(sel.sum())
    Xs = C.XD[sel]; y = TV[sel]; w = np.ones(len(y))
    for _ in range(3):
        A = np.linalg.solve((Xs * w[:, None]).T @ Xs + 1e-2 * np.eye(3), (Xs * w[:, None]).T @ y).T
        e = np.hypot(*(y - Xs @ A.T).T); s0 = max(1.4826 * float(np.median(e)), 0.1); w = np.minimum(1.0, 1.5 * s0 / np.maximum(e, 1e-6))
    ys, xs = np.nonzero(zone); x = (xs.mean() - 90) / 100; yv = (ys.mean() - 160) / 100   # XD coordinates (half px)
    b = A @ np.array([1.0, x, yv]); return (float(b[0]), float(b[1])), int(sel.sum())


def hold_decide(pts, P, info):
    """pts [(t, x, y, sig)] full px, X relative to the hold start (first point (t0, 0, 0)). -> verdict, stats"""
    J = len(pts)
    if J < P['HMIN']: return 'none', dict(J=J)
    t = np.array([p[0] for p in pts]); X = np.array([[p[1], p[2]] for p in pts]); s = np.array([max(p[3], 0.1) for p in pts])
    T = float(t[-1] - t[0]); tt = t - t[0]; M = np.stack([np.ones(J), tt], 1); w = 1.0 / s ** 2
    for _ in range(3):
        Q = (M * w[:, None]).T @ M + 1e-9 * np.eye(2); th = np.linalg.solve(Q, (M * w[:, None]).T @ X); e = X - M @ th
        en = np.hypot(e[:, 0], e[:, 1]); s1 = max(1.4826 * float(np.median(en)), 0.15); w = (1.0 / s ** 2) * np.minimum(1.0, 2.5 * s1 / np.maximum(en, 1e-6))
    v = th[1]; vn = float(np.hypot(*v)); dof = max(J - 2, 1)
    rs = math.sqrt(float((en ** 2).sum()) / dof) if J > 2 else float(np.median(s))
    sig = max(rs, float(np.median(s)) * 0.7)
    se_v = sig / math.sqrt(max(float(((tt - tt.mean()) ** 2).sum()), 1e-6))
    Gr = vn * T; z = vn / max(se_v, 1e-9)
    u = v / max(vn, 1e-9); pr = X @ u; mon = float(pr[-1] - pr[0]) / max(Gr, 1e-6)
    dev = float(np.hypot(*(X - X[0]).T).max())
    st = dict(J=J, T=round(T, 3), G=round(Gr, 2), z=round(z, 2), se=round(se_v * T, 2), res=round(rs, 2), mon=round(mon, 2), dev=round(dev, 2),
              sc=round(info.get('score', 0), 2), tx=round(info.get('txr', 0), 3), X=[[round(float(a), 2), round(float(b), 2)] for a, b in X],
              tt=[round(float(q), 3) for q in tt])
    if Gr >= P['HT0'] and z >= P['HZT'] and mon >= P['MON'] and rs <= P['HPC'] * Gr + P['HPF']: return 'ok', st
    if J < P['SLAG']: return 'unk', dict(st, why='short')
    if info.get('border'): return 'unk', dict(st, why='border')
    if info.get('score', 0) < P['SCM']: return 'unk', dict(st, why='score')
    if info.get('txr', 0) < P['TXR'] or info.get('txe', 0) < P['TXE']: return 'unk', dict(st, why='aper')
    if (vn + 2 * se_v) * T < P['HT0S'] and dev < P['HT0S'] + 2 * sig: return 'rej', st
    return 'unk', dict(st, why='ambig')


class Look4(C.Look3):
    """T45c Look3 with the whole-image fit restricted to tiles consistent with ~0 own motion (camera held)"""
    def ego(self, rho0):
        if len(self.lags) >= 1 and self.P['BGG'] > 0:
            F = self.flows_half(); Lm = max(self.lags)
            U = F[Lm][:TH * 8, :TW * 8].reshape(TH, 8, TW, 8, 2).mean((1, 3))
            self.excl = self.excl | (np.hypot(U[..., 0], U[..., 1]) > self.P['BGG'] * (1 + 0.25 * Lm))
        return super().ego(rho0)


class HoldTrack:
    """candidate region inside holds: template step + background shift + outline re-anchoring; per segment points"""
    def __init__(self, zone, P):
        self.zone = zone; self.P = P; self.segs = {}; self.v = (0.0, 0.0); self.lost = False; self.anchor = None

    def step(self, L2, seg_k, seg_prev, t, PP, rgbh):
        """called after L2.push of a hold frame. seg_k: segment id of this frame; seg_prev: segment of the previous frame"""
        P = self.P; z = self.zone
        if seg_k < 0 or seg_prev != seg_k or len(L2.buf) < 2 or L2.buf[-2][0] != L2.buf[-1][0] - 1:
            if len(L2.buf) >= 2 and L2.buf[-2][0] == L2.buf[-1][0] - 1 and z.any():
                z2 = L2.follow(z); self.zone = z2 if z2.any() else z   # saccade / non-hold frame: follow (rotation + flow)
            if seg_k >= 0:
                self.segs[seg_k] = dict(pts=[(t, 0.0, 0.0, 0.3)], X=np.zeros(2), sc=[], cut=0, txr=[], txe=[], k0=L2.buf[-1][0],
                                        z0=self.zone.copy(), g0=L2.buf[-1][5].astype(np.float32), gu=L2.buf[-1][5], R0=L2.buf[-1][3], D=np.zeros(2), c=[])
                self.v = (0.0, 0.0); self.lost = False
            return
        S = self.segs.get(seg_k)
        if S is None or self.lost or not z.any(): return
        g0 = L2.buf[-2][5].astype(np.float32); g1 = L2.buf[-1][5].astype(np.float32)
        ys, xs = np.nonzero(z); c = np.array([xs.mean(), ys.mean(), 1.0])
        H = L2.Hrot(1, 0.5); cr = H @ c; cr = cr[:2] / cr[2]; h = cr - c[:2]
        pred = (h[0] + self.v[0], h[1] + self.v[1])
        q = tmatch(g0, g1, z, pred, P['SR'])
        if DBG: ys_, xs_ = np.nonzero(z); print('DBG', L2.buf[-1][0], 'n', len(xs_), 'std', round(float(g0[z].std()), 1), 'pred', np.round(pred, 1), 'q', None if q is None else np.round(q, 2))
        if q is None or q[2] < P['SCF']: self.lost = True; return
        dx, dy, sc, cut = q
        _, _, mag = L2.gradh()
        if P['BGM'] == 1:
            if 'f1' not in L2.flow: L2.flow['f1'] = L2._fh(1)
            (bx, by), nb = bg_shift(L2.flow['f1'], z, L2.excl, PP, mag)
        else: bx = by = 0.0
        l2_, rat_, nv = texture(g0, cv2.dilate(z.astype(np.uint8), np.ones((MD, MD), np.uint8)) > 0, vec=True); nv = np.array(nv); ap = rat_ < P['TXP']
        dxp, dyp = ((np.array([dx, dy]) @ nv) * nv) if ap else (dx, dy)   # aperture (edge-only template): along-edge image motion unknown -> 0
        ox, oy = dxp - h[0] - bx, dyp - h[1] - by   # own motion of the region (half px) this frame (before the background term)
        zs = shift_mask(z, dxp, dyp)
        if not zs.any(): self.lost = True; return
        if P['ANCH']:   # re-anchor on the colour-edge outline
            ys2, xs2 = np.nonzero(zs); r = 2 * math.sqrt(len(xs2) / math.pi)
            oz, kind = B.outline_zone(rgbh, 2 * xs2.mean(), 2 * ys2.mean(), r, PP)
            if kind == 'outline':
                iou = float((oz & zs).sum()) / max(int((oz | zs).sum()), 1)
                if iou >= P['IOU']: zs = oz
        # long-lag anchor: the hold-start template matched directly (no chain drift) when it still fits
        S['X'] = S['X'] + 2.0 * np.array([ox, oy]); sg = P['HSIG'] / max(sc, 0.3)
        Ks = np.diag([0.5, 0.5, 1.0]) @ L2.K; Hs = Ks @ L2.buf[-1][3].T @ S['R0'] @ np.linalg.inv(Ks)   # hold start -> now (sensor rotation)
        if P['ANCH'] >= 2:   # long-lag anchor: hold-start template matched directly near the chained position (no chain drift)
            ys0, xs0 = np.nonzero(S['z0']); c0 = np.array([xs0.mean(), ys0.mean(), 1.0]); c1 = Hs @ c0; hs = c1[:2] / c1[2] - c0[:2]
            q2 = tmatch(S['g0'], g1, S['z0'], (hs[0] + S['X'][0] / 2, hs[1] + S['X'][1] / 2), 3)
            if q2 is not None and q2[2] >= P['SCA']:
                xa = np.array([q2[0] - hs[0], q2[1] - hs[1]])
                S['X'] = 2.0 * xa; S['na'] = S.get('na', 0) + 1
        X = S['X'].copy()
        if P['BGM'] == 2:   # background shift since the hold start (one DIS: hold-start frame rotation-warped -> now), not chained
            cur = L2.buf[-1][5]
            pw = cv2.warpPerspective(S['gu'], Hs, (cur.shape[1], cur.shape[0]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            Fl = -L2.dis.calc(cur, pw, None); lag = L2.buf[-1][0] - S['k0']
            (bx, by), nb = bg_shift(Fl, zs, L2.excl, dict(PP, BGG=PP['BGG'] * (1 + 0.1 * lag)), mag)
            X = X - 2.0 * np.array([bx, by])
        if ap: X = (X @ nv) * nv   # aperture: only the normal component of the own motion is measured
        if DBG: print('DBGX', L2.buf[-1][0], 'hs', np.round(2 * (Hs @ np.r_[np.nonzero(zs)[1].mean(), np.nonzero(zs)[0].mean(), 1])[:2] / (Hs @ np.r_[np.nonzero(zs)[1].mean(), np.nonzero(zs)[0].mean(), 1])[2] - 2 * np.r_[np.nonzero(zs)[1].mean(), np.nonzero(zs)[0].mean()], 2), 'Xraw', np.round(S['X'], 2), 'bg', np.round([2 * bx, 2 * by], 2), nb, 'rat', round(rat_, 3), 'na', S.get('na', 0))
        S['pts'].append((t, float(X[0]), float(X[1]), sg)); S['sc'].append(sc); S['cut'] = max(S['cut'], cut)
        l2, rat = texture(g1, cv2.dilate(zs.astype(np.uint8), np.ones((MD, MD), np.uint8)) > 0); S['txr'].append(rat); S['txe'].append(l2)
        self.v = (0.7 * (dxp - h[0]) + 0.3 * self.v[0], 0.7 * (dyp - h[1]) + 0.3 * self.v[1]); self.zone = zs

    def decide(self, segsel, P):
        """segsel {seg: t_end} -> window verdict + per-seg stats"""
        out = []
        for sk, tend in segsel.items():
            S = self.segs.get(sk)
            if S is None: continue
            pts = [p for p in S['pts'] if p[0] <= tend + 1e-6]
            info = dict(score=float(np.median(S['sc'])) if S['sc'] else 0.0, border=S['cut'] > 0, txr=float(np.median(S['txr'])) if S['txr'] else 0.0,
                        txe=float(np.median(S['txe'])) if S['txe'] else 0.0)
            v, st = hold_decide(pts, P, info); st['seg'] = int(sk); out.append((v, st))
        vs = [v for v, _ in out]
        verdict = 'ok' if 'ok' in vs else ('rej' if 'rej' in vs else ('unk' if 'unk' in vs else 'none'))
        return verdict, [s for _, s in out]


def win_select(seg, T, frames, t0, W, H):
    """hold frames in order until W s of hold time, within H s from t0. -> {seg: t_end}, used frames, t_last"""
    sel = {}; used = []; tl = t0
    for k in frames:
        if T[k] - t0 > H + 1e-6: break
        s = int(seg[k])
        if s < 0: continue
        acc = sum(sel[q] - max(T[q], t0) for q in sel if q != s)
        if acc + (T[k] - max(T[s], t0)) > W + 1e-6: break
        sel[s] = T[k]; used.append(k); tl = T[k]
    return sel, used, tl


# ======================================================================== twin case runner (diag45 sets)
if __name__ == '__main__':
    sys.path.insert(0, f'{N}/seg44'); import render44 as R4
    tag = sys.argv[1]; D45 = f'{N}/diag45/out'; RUNS = f'{N}/t34/runs'; OUT = f'{N}/t45d/out'
    PS = pset(os.environ.get('P_SET')); PP = dict(P_DEF); PP.update(PS)
    ONLY = os.environ.get('ONLY'); SFX = os.environ.get('OUTSFX', '')
    K = np.array([[434.55844123, 0, 179.5], [0, 434.55844123, 319.5], [0, 0, 1]])
    Z = np.load(f'{D45}/{tag}.pose45.npz'); T = Z['sim_t']; n = len(T)
    CE = Z['Ct'] if os.environ.get('TRUEC') == '1' else B.emul_C(Z['Ce'], T, 4545 + int(tag.split('_s')[-1]), sig=float(os.environ.get('CNOISE', '0.0007')))
    SEG, RR = hold_flags(Z['Re'], T, PP)
    S = dict(np.load(f'{N}/seg44/seg/{tag}.seg44.npz'))
    CS = json.load(open(f'{D45}/{tag}.cases45.json'))['cases']
    ROWS = {}
    for l in open(f'{D45}/{tag}.look45.jsonl'):
        r = json.loads(l); ROWS[r['ci']] = {x['k']: x for x in r['rows']}
    WIN = ((0.5, PP['HW5'], PP['HH5']), (1.0, PP['HW10'], PP['HH10'])); cache = {}

    def rgb_at(i):
        if i not in cache:
            cache[i] = cv2.cvtColor(cv2.imread(f'{RUNS}/{tag}_frames/{i:06d}.jpg'), cv2.COLOR_BGR2RGB)
            if len(cache) > 60: cache.pop(next(iter(cache)))
        return cache[i]

    def wstart(i0): return next((k for k in range(i0, min(n, i0 + 40)) if Z['we'][k] < PP['WMAX']), None)

    def wframes(ws):
        fr = []; walk = 0
        for k in range(ws, n):
            if T[k] - T[ws] > PP['HH10'] + 1e-6: break
            walk = walk + 1 if Z['vb'][k] > 0.08 else 0
            if walk >= 5: break
            fr.append(k)
        return fr

    def tmask(k): return R4.mask_of(S, k) if Z['npx'][k] > 0 and Z['pok'][k] else None

    def ang(Ra, Rb): return math.degrees(math.acos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1)))

    def run_case(ci, c):
        nod = {'G5': 'none', 'G10': 'none'}
        ws = wstart(c['i0'])
        if ws is None: return dict(ci=ci, kind=c['kind'], lab=c['lab'], res=c.get('res'), why='nostand', dec=nod, tile=nod)
        rw = ROWS.get(ci, {}).get(ws)
        if rw is None or not (-8 <= rw['u'] < 368 and -8 <= rw['v'] < 648):
            return dict(ci=ci, ws=ws, kind=c['kind'], lab=c['lab'], res=c.get('res'), why='nopoint', dec=nod, tile=nod)
        fr = wframes(ws)
        k5 = max([k for k in fr if T[k] - T[ws] <= 0.5 + 1e-6])   # real-still flag (camera truth over the 0.5 s window, as diag46)
        rs = dict(dC=round(1000 * float(np.linalg.norm(Z['Ct'][k5] - Z['Ct'][ws])), 2), dR=round(ang(Z['Rt'][ws], Z['Rt'][k5]), 3))
        rs['still'] = bool(rs['dC'] < 1.0 and rs['dR'] < 0.5)
        segw = SEG.copy(); segw[segw >= 0] = np.maximum(segw[segw >= 0], ws)   # segments start no earlier than the window start
        hold = {k for k in fr if segw[k] >= 0}
        L2 = Look4(K, PP); TR = C.Tracks3(PP); zone, zkind = None, None; HT = None; rows = []; tms = []; regs = []; raw = []; prev_seg = -2
        for k in fr:
            sk = int(segw[k]); w0 = sk if sk >= 0 else k
            L2.push(k, T[k], rgb_at(k), Z['Re'][k], CE[k], w0, hold)
            a = time.perf_counter()
            if zone is None:
                zone, zkind = B.outline_zone(L2.buf[-1][6], rw['u'], rw['v'], rw['r'], PP); HT = HoldTrack(zone, PP)
                ys_, xs_ = np.nonzero(zone); gh = L2.buf[-1][5].astype(np.float32); rz = PP['ZR']
                while True:   # tiny / untextured start zones -> grow a disk until the template (with its edge ring) has texture
                    zd = cv2.dilate(zone.astype(np.uint8), np.ones((MD, MD), np.uint8)) > 0
                    if (zone.sum() >= math.pi * PP['ZR'] ** 2 and float(gh[zd].std()) >= PP['TSD']) or rz > PP['ZRM']: break
                    zz = np.zeros_like(zone, np.uint8); cv2.circle(zz, (int(round(xs_.mean())), int(round(ys_.mean()))), int(rz), 1, -1)
                    zone = zone | (zz > 0); rz += 4
                HT.zone = zone
                if sk >= 0: HT.step(L2, sk, -3, T[k], PP, L2.buf[-1][6])
            else: HT.step(L2, sk, prev_seg, T[k], PP, L2.buf[-1][6])
            prev_seg = sk; zone = HT.zone
            if sk >= 0 and len(L2.lags) >= 2:
                if L2.ego(C.rho_init(K, PP, Z['Re'][k], CE[k])):
                    mv = L2.tiles3(); ver = TR.update(L2, mv, k, T[k]); zt = B.zone_tiles(zone); mk = tmask(k)
                    if mk is not None:
                        m8 = B.tilemask(cv2.dilate(mk.astype(np.uint8), np.ones((17, 17), np.uint8)) > 0)
                        raw.append((k, bool((mv & m8).sum() >= 2)))
                    for q in ver:
                        rg = q['mask']; ys, xs = np.nonzero(rg)
                        if mk is not None:
                            m16 = B.tilemask(cv2.dilate(mk.astype(np.uint8), np.ones((33, 33), np.uint8)) > 0)
                            hit = int((rg & m8).sum()); fal = not (rg & m16).any()
                        else: hit, fal = 0, True
                        regs.append(dict(k=k, t=round(T[k] - T[ws], 3), id=q['id'], nt=int(rg.sum()), cx=round((xs.mean() + 0.5) * 16), cy=round((ys.mean() + 0.5) * 16),
                                         hit=hit, false=bool(fal), cand=bool((rg & zt).any()), tiles=np.flatnonzero(rg).tolist(), rho=round(q['rho'], 2), vst=q.get('vst')))
            tms.append((time.perf_counter() - a) * 1000 + L2.ms.get('flow_h', 0))
            ys, xs = np.nonzero(zone)
            row = dict(k=k, t=round(T[k] - T[ws], 3), st=int(sk >= 0), seg=sk, rr=round(float(RR[k]), 1), cx=round(2 * float(xs.mean()), 1) if len(xs) else None,
                       cy=round(2 * float(ys.mean()), 1) if len(xs) else None, area=int(len(xs)))
            if len(xs):
                cs_, _ = cv2.findContours(zone.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if cs_: row['poly'] = (2 * cv2.approxPolyDP(max(cs_, key=cv2.contourArea), 1.5, True)[:, 0]).tolist()
            mk = tmask(k)
            if mk is not None and len(xs):
                zf = cv2.resize(zone.astype(np.uint8), (360, 640), interpolation=cv2.INTER_NEAREST) > 0
                row['ov'] = round(float((zf & mk).sum()) / max(int(zf.sum()), 1), 3)
            rows.append(row)
        dec = {}; stt = {}; tile = {}; res = {}; hw = {}
        for (W, HWs, HHs) in WIN:
            key = f'G{int(W * 10)}'; sel, used, tl = win_select(segw, T, fr, T[ws], HWs, HHs)
            v, st = HT.decide(sel, PP); dec[key] = v; stt[key] = st
            usedset = set(used); iw = [q for q in regs if q['k'] in usedset]
            tile[key] = 'ok' if any(q['cand'] for q in iw) else ('unk' if used else 'none')
            hold_t = sum(sel[q] - max(T[q], T[ws]) for q in sel); hw[key] = dict(hold_t=round(hold_t, 3), nseg=len(sel), nf=len(used), tl=round(tl - T[ws], 3))
            vis = np.array([Z['npx'][k] >= 40 and Z['tspeed'][k] >= 0.05 for k in used]); tgt = bool(vis.mean() >= 0.5) if len(vis) else False
            fm = np.zeros(TH * TW, bool)
            for q in iw:
                if q['false']: fm[q['tiles']] = True
            nf_ = cv2.connectedComponents(fm.reshape(TH, TW).astype(np.uint8), connectivity=8)[0] - 1
            res[f'D{int(W * 10)}'] = dict(avail=bool(hold_t >= HWs - 0.15), tgt=tgt, found=any(q['hit'] >= 2 for q in iw), nfalse=int(nf_),
                                         dist=round(float(np.median(Z['dist'][used])), 2) if used else None, cand_hit=any(q['cand'] for q in iw),
                                         n_else=sum(1 for q in iw if not q['cand']), raw=any(h for k_, h in raw if k_ in usedset))
        for q in regs: q.pop('tiles')
        return dict(ci=ci, ws=ws, kind=c['kind'], lab=c['lab'], res=c.get('res'), i0=c['i0'], zkind=zkind, dec=dec, tile=tile, st=stt, rows=rows,
                    full=dict(ws=ws, res=res, regs=regs, ms=round(float(np.median(tms)), 1) if tms else None), ms=round(float(np.median(tms)), 1) if tms else None,
                    hw=hw, real=rs, nst=len(hold))

    t_s = time.time(); idx = range(len(CS)) if not ONLY else [int(x) for x in ONLY.split(',')]; seen = set()
    with open(f'{OUT}/{tag}.g45d{SFX}.jsonl', 'w') as fo:
        for ci in idx:
            c = CS[ci]; r = run_case(ci, c); ws = r.get('ws')
            r['dwin'] = c['kind'] == 'fix' or (ws is not None and ws not in seen)
            if ws is not None: seen.add(ws)
            fo.write(json.dumps(r, default=float) + '\n')
    print(tag, 'cases', len(idx), f'{time.time() - t_s:.0f}s', flush=True)
