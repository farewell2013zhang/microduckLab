"""t45/grow45.py: design 055 T45 "stop and look" GROW test (offline, phase 1). User principle 2026-12-18: never compare only adjacent
frames. A real mover keeps moving one way, so its displacement RELATIVE TO ITS OWN SURROUNDINGS grows with the lag (about linear, one
direction, or a growing / shrinking outline for motion along the view ray). Head sway / sensor play is bounded and oscillating: the
displacement does not grow with the lag. 'Cannot tell' stays allowed (unknown is not evidence).

Library (online-capable: current + past frames only):
  Look(K, P)          frame buffer (<= 17 frames) + sensor pose; dense DIS flow current -> past at lags LAGS (past frames pre-warped by
                      the sensor ROTATION only, to centre the search; no depth guess). Half res full frame; full res on small regions.
  Look.follow(zone)   region followed by appearance: zone(k) = zone(k-1) rotation-warped and pulled through the lag-1 flow.
  Look.region(zone)   per lag L: ring (surrounding colour edges) shift+zoom model of the normal flow (IRLS), region shift + zoom of the
                      RELATIVE normal flow -> pair (k, k-L, D = [dx, dy, zoom px at the region radius], noise, sway allowance
                      a = f |dC_perp| / zmin), all in full-res px.
  traj_decide(pairs)  pairs (j, i, D) over the look window -> least-squares relative trajectory x(t) (x(j) - x(i) = D, robust), then
                      straight-line fit x = b + v t: GROWTH = |v| T (displacement explained by steady motion over the window T),
                      significance |v| / se(v) (oscillation / noise -> residual), pair consistency (displacements add up over lags).
                      move  : |v| T >= max(T0, a) and |v|/se >= ZT and pair residual <= PC |v| T + PF (translation or zoom channel)
                      still : window >= SLAG frames, (|v| + 2 se) T < max(T0S, a) for both channels, region edges in 2 directions,
                              not at the border, pairs consistent
                      else cannot tell.
  Look.tiles()        full-frame search: 8 px half-res tiles, tile flow minus local median of the flow field, growth over lags +
                      direction consistency; tile regions are re-checked with region() + traj_decide (own ring, all lags of that
                      frame) and kept when verified in >= 2 frames.
Case runner (main): diag45 cases of TAG (out/TAG.cases45.json, start points from out/TAG.look45.jsonl rows), look window from the
first standing frame (emulated turn < 20 deg/s), measurements only at standing frames (turn < 20) against standing past frames,
decisions at 0.5 and 1.0 s; full-frame search per unique window. Out t45/out/TAG.grow45{OUTSFX}.jsonl.
Env: P_SET 'K:V;K:V' overrides, ONLY case list, OUTSFX suffix, NOFULL=1 skips the full-frame search."""
import sys, os, json, time, math
os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np, cv2
from collections import deque
cv2.setNumThreads(1)
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
LAGS = (1, 2, 3, 4, 6, 8, 11, 16)
P_DEF = dict(T0=1.0, T0S=1.5, ZT=3.0, PC=0.5, PF=0.5, SLAG=6, LDEC=4, NR=6, RSP=0.08, NMIN=12, CMIN=0.08, ZMIN0=0.5, SWAY=1.0,
             AFULL=500, LAM=30.0, LAMD=0.05, TKS=3.0, TT0=0.8, TGR=1.7, TDC=0.7, MAXREG=6, PRESET=0, WMAX=20.0, FVER=2, AZR=1, ZONE=1, FVM=1, TSQ=0.0, TA0=2.0, TCN=4, TEM=4.0, ZNEAR=0.0, AST=3.0)


def spread(w, nx, ny):
    if len(w) == 0: return 0.0
    a = (w * nx ** 2).sum(); b = (w * nx * ny).sum(); d = (w * ny ** 2).sum()
    tr = a + d; det = a * d - b * b; return (tr / 2 - math.sqrt(max(tr * tr / 4 - det, 0.0))) / max(tr, 1e-6)


def grad(c):
    """strongest-channel colour gradient of a float32 RGB image -> gx, gy, mag"""
    gx = cv2.Sobel(c, cv2.CV_32F, 1, 0, ksize=3) * 0.125; gy = cv2.Sobel(c, cv2.CV_32F, 0, 1, ksize=3) * 0.125
    m2 = gx * gx + gy * gy; ch = m2.argmax(-1)[..., None]
    gxc = np.take_along_axis(gx, ch, -1)[..., 0]; gyc = np.take_along_axis(gy, ch, -1)[..., 0]
    return gxc, gyc, np.sqrt(gxc * gxc + gyc * gyc)


def med7(a):
    """7x7 median filter (edge-replicated) of a small 2-D array"""
    p = np.pad(a, 3, mode='edge'); return np.median(np.lib.stride_tricks.sliding_window_view(p, (7, 7)), axis=(-2, -1))


def irls(A, b, reg, it=4):
    w = np.ones(len(b)); th = np.zeros(A.shape[1])
    for _ in range(it):
        AtA = (A * w[:, None]).T @ A + reg
        try: th = np.linalg.solve(AtA, (A * w[:, None]).T @ b)
        except np.linalg.LinAlgError: return th, np.abs(b)
        e = np.abs(b - A @ th); s0 = max(1.4826 * float(np.median(e)), 0.05); w = np.minimum(1.0, 1.5 * s0 / np.maximum(e, 1e-6))
    return th, b - A @ th


class Look:
    def __init__(self, K, P=None):
        self.K = np.asarray(K, float); self.P = dict(P_DEF); self.P.update(P or {})
        self.buf = deque(maxlen=max(LAGS) + 1)   # (k, t, rgb full uint8, R, C, grey half, rgb half)
        self.dis = cv2.DISOpticalFlow_create(int(self.P['PRESET']))
        self.flow = {}; self.ms = {}

    def push(self, k, t, rgb, R, C, w0, allowed=None):
        """w0 = window start frame: lags only to frames >= w0 (and in 'allowed' if given: standing frames)"""
        if self.buf and k != self.buf[-1][0] + 1: self.buf.clear()
        half = cv2.resize(rgb, (rgb.shape[1] // 2, rgb.shape[0] // 2), interpolation=cv2.INTER_AREA)
        self.buf.append((k, float(t), rgb, np.asarray(R, float), np.asarray(C, float), cv2.cvtColor(half, cv2.COLOR_RGB2GRAY), half))
        self.flow = {}; self._g = None; self.ms = {}
        self.lags = [L for L in LAGS if L < len(self.buf) and self.buf[-1 - L][0] >= w0 and (allowed is None or self.buf[-1 - L][0] in allowed)]

    def Hrot(self, j, s, off=(0, 0)):
        """3x3 mapping frame buf[-1-j] pixels (scale s, crop offset) -> current frame pixels"""
        Ks = np.diag([s, s, 1.0]) @ self.K; Rc = self.buf[-1][3]; Rj = self.buf[-1 - j][3]
        H = Ks @ Rc.T @ Rj @ np.linalg.inv(Ks); To = np.array([[1, 0, -off[0]], [0, 1, -off[1]], [0, 0, 1.0]])
        return To @ H @ np.linalg.inv(To)

    def _fh(self, L):
        cur = self.buf[-1][5]
        pw = cv2.warpPerspective(self.buf[-1 - L][5], self.Hrot(L, 0.5), (cur.shape[1], cur.shape[0]), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_REPLICATE)
        return -self.dis.calc(cur, pw, None)   # motion past -> current at current pixels

    def flows_half(self):
        if 'h' in self.flow: return self.flow['h']
        a = time.perf_counter(); out = {L: (self.flow['f1'] if L == 1 and 'f1' in self.flow else self._fh(L)) for L in self.lags}
        self.flow['h'] = out; self.ms['flow_h'] = (time.perf_counter() - a) * 1000
        return out

    def flows_crop(self, x0, y0, w, h, s):
        key = ('c', x0, y0, w, h, s)
        if key in self.flow: return self.flow[key]
        if s == 0.5:
            out = {L: f[y0:y0 + h, x0:x0 + w] for L, f in self.flows_half().items()}
        else:
            cur = cv2.cvtColor(self.buf[-1][2][y0:y0 + h, x0:x0 + w], cv2.COLOR_RGB2GRAY); out = {}
            for L in self.lags:
                g = cv2.cvtColor(self.buf[-1 - L][2], cv2.COLOR_RGB2GRAY)
                pw = cv2.warpPerspective(g, self.Hrot(L, 1.0, (x0, y0)), (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                out[L] = -self.dis.calc(cur, pw, None)
        self.flow[key] = out; return out

    def gradh(self):
        if self._g is None: self._g = grad(self.buf[-1][6].astype(np.float32))
        return self._g

    def follow(self, zone):
        """zone (half-res bool, previous frame) -> zone in the current frame (rotation warp + lag-1 flow pull)"""
        if len(self.buf) < 2: return zone
        H = self.Hrot(1, 0.5); h, w = zone.shape
        zw = cv2.warpPerspective(zone.astype(np.float32), H, (w, h), flags=cv2.INTER_LINEAR)
        if 'f1' not in self.flow: self.flow['f1'] = self._fh(1)
        F = self.flow['f1']
        gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        z = cv2.remap(zw, gx - F[..., 0], gy - F[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0.45
        nl, lab, st, _ = cv2.connectedComponentsWithStats(z.astype(np.uint8), connectivity=8)
        if nl <= 1: return z
        j = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])); return lab == j

    def region(self, zone, zmin=None, force_s=None):
        """zone: half-res bool (current frame) -> dict(pairs=[(L, tau, dx, dy, dz, sig, a)], spread, border, s, why)"""
        P = self.P; ys, xs = np.nonzero(zone)
        if len(xs) == 0: return dict(pairs=[], why='nomask')
        H2, W2 = zone.shape; x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max(); mw, mh = x1 - x0 + 1, y1 - y0 + 1
        border = int((x0 <= 1) + (x1 >= W2 - 2) + (y0 <= 1) + (y1 >= H2 - 2))
        eo, fo = max(16, mw), max(16, mh)
        U0, U1, V0, V1 = max(0, x0 - eo), min(W2, x1 + eo + 1), max(0, y0 - fo), min(H2, y1 + fo + 1)
        s = force_s or (1.0 if len(xs) < P['AFULL'] else 0.5)
        f = 2 * s
        if s == 0.5:
            gx, gy, mag = (g[V0:V1, U0:U1] for g in self.gradh()); zc = zone[V0:V1, U0:U1]
            F = self.flows_crop(int(U0), int(V0), int(U1 - U0), int(V1 - V0), 0.5)
        else:
            X0, Y0, Wc, Hc = 2 * int(U0), 2 * int(V0), 2 * int(U1 - U0), 2 * int(V1 - V0)
            gx, gy, mag = grad(self.buf[-1][2][Y0:Y0 + Hc, X0:X0 + Wc].astype(np.float32))
            zc = cv2.resize(zone[V0:V1, U0:U1].astype(np.uint8), (Wc, Hc), interpolation=cv2.INTER_NEAREST) > 0
            F = self.flows_crop(X0, Y0, Wc, Hc, 1.0)
        thr = max(4.0, 0.3 * float(np.percentile(mag[::2, ::2], 90)))
        edge = mag > thr
        k3 = max(3, int(round(3 * f)) | 1); k9 = max(9, int(round(9 * f)) | 1)
        cand = edge & (cv2.dilate(zc.astype(np.uint8), np.ones((k3, k3), np.uint8)) > 0)
        ring = edge & ~(cv2.dilate(zc.astype(np.uint8), np.ones((k9, k9), np.uint8)) > 0)
        out = dict(border=border, s=s, npx=int(len(xs)), nc=int(cand.sum()), nr=int(ring.sum()), pairs=[], why=None)
        if out['nc'] < P['NMIN'] * f:
            out['why'] = 'nocand'; return out
        yc, xc = np.nonzero(cand); yr, xr = np.nonzero(ring)
        if len(yc) > 600: q = np.linspace(0, len(yc) - 1, 600).astype(int); yc, xc = yc[q], xc[q]
        if len(yr) > 800: q = np.linspace(0, len(yr) - 1, 800).astype(int); yr, xr = yr[q], xr[q]
        if len(yr) < 20:
            out['why'] = 'noring'; return out
        def nrm(yy, xx):
            g = np.maximum(mag[yy, xx], 1e-3); return gx[yy, xx] / g, gy[yy, xx] / g, mag[yy, xx]
        ncx, ncy, wc = nrm(yc, xc); nrx, nry, wr = nrm(yr, xr)
        out['spread'] = round(spread(wc, ncx, ncy), 3)
        cc = np.array([(x0 + x1 + 1) / 2.0 - U0, (y0 + y1 + 1) / 2.0 - V0]) * f
        R0 = 50.0 * f; Rreg = math.sqrt(len(xs) / math.pi) * f
        Ac = np.c_[ncx, ncy, (ncx * (xc - cc[0]) + ncy * (yc - cc[1])) / R0]
        Ar = np.c_[nrx, nry, (nrx * (xr - cc[0]) + nry * (yr - cc[1])) / R0]
        uk, rinv = np.unique((yr // 8) * 1000 + (xr // 8), return_inverse=True)
        cnt = np.bincount(rinv, minlength=len(uk)); okp = cnt >= 2
        rsp = spread(np.bincount(rinv, wr, minlength=len(uk))[okp], np.bincount(rinv, nrx, minlength=len(uk))[okp] / np.maximum(cnt[okp], 1),
                     np.bincount(rinv, nry, minlength=len(uk))[okp] / np.maximum(cnt[okp], 1)) if okp.any() else 0.0
        if okp.sum() < P['NR'] or rsp < P['RSP']:
            out['why'] = 'noref'; return out
        regr = np.diag([0, 0, P['LAM']]); regc = np.diag([P['LAMD'] * len(yc), P['LAMD'] * len(yc), P['LAM'] * 0.1])
        fs = self.K[0, 0] * s; zm = zmin if zmin is not None else P['ZMIN0']
        Rc, Cc = self.buf[-1][3], self.buf[-1][4]; tc = self.buf[-1][1]
        if P['AZR']:   # still-hypothesis parallax bound: the nearest floor depth in the whole ROI (ring may be nearer than the region)
            zr = floor_depth(self.K, (U0 + U1), 2.0 * (V1 - 1), Rc, Cc, getattr(self, 'floor', None))
            if zr is not None: zm = min(zm, max(0.25, 0.7 * zr))
        if P['ZNEAR'] > 0: zm = min(zm, P['ZNEAR'])   # still hypothesis: any still thing may be as near as ZNEAR (depth unknown)
        out['zm'] = round(zm, 2)
        for L in self.lags:
            U = F[L]; tau = tc - self.buf[-1 - L][1]
            dC = Rc.T @ (Cc - self.buf[-1 - L][4]); a = P['SWAY'] * self.K[0, 0] * float(np.hypot(dC[0], dC[1])) / max(zm, 0.2)
            sr = U[yr, xr, 0] * nrx + U[yr, xr, 1] * nry
            thr_, er = irls(Ar, sr, regr)
            rp = np.bincount(rinv, er, minlength=len(uk)) / np.maximum(cnt, 1)
            sig = max(0.1 * f, 1.4826 * float(np.median(np.abs(rp[okp]))))
            sc = U[yc, xc, 0] * ncx + U[yc, xc, 1] * ncy - Ac @ thr_
            th_c, _ = irls(Ac, sc, regc)
            out['pairs'].append((L, round(tau, 3), round(float(th_c[0]) / s, 3), round(float(th_c[1]) / s, 3),
                                 round(float(th_c[2]) * Rreg / R0 / s, 3), round(sig / s, 3), round(a, 3)))
        return out

    def tiles(self):
        """-> mover tile map (40 x 22 bool) for the current frame from the half-res flows (local-median relative motion, growth over lags)"""
        P = self.P; F = self.flows_half()
        if len(self.lags) < 2: return None
        gx, gy, mag = self.gradh(); H2, W2 = mag.shape; th_, tw_ = H2 // 8, W2 // 8
        edge = mag > max(P['TEM'], 0.3 * float(np.percentile(mag[::2, ::2], 90)))
        E = edge[:th_ * 8, :tw_ * 8].reshape(th_, 8, tw_, 8); cnt = E.sum((1, 3)); tested = cnt >= P['TCN']
        M = []; TH = []; V = []
        for L in self.lags:
            U = F[L][:th_ * 8, :tw_ * 8].reshape(th_, 8, tw_, 8, 2)
            tv = (U * E[..., None]).sum((1, 3)) / np.maximum(cnt, 1)[..., None]
            gm = np.median(tv[tested], 0) if tested.any() else np.zeros(2)
            tf = np.where(tested[..., None], tv, gm)
            loc = np.stack([med7(tf[..., c]) for c in (0, 1)], -1)
            r = tv - loc; mr = np.hypot(r[..., 0], r[..., 1])
            sig = max(0.1, 1.4826 * float(np.median(mr[tested]))) if tested.any() else 1.0
            M.append(mr); V.append(r); TH.append(max(P['TT0'] * 0.5, P['TKS'] * sig))
        M = np.array(M); V = np.array(V); TH = np.array(TH)[:, None, None]
        tau = np.array([self.buf[-1][1] - self.buf[-1 - L][1] for L in self.lags])
        il = len(self.lags) - 1; js = int(np.argmin(np.abs(tau[:il] - tau[il] / 3)))
        above = M > TH; nab = above.sum(0)
        ratio = M[il] / np.maximum(M[js], 0.5 * TH[js])
        half = M >= 0.5 * TH; un = V / np.maximum(M, 1e-6)[..., None]
        res = np.hypot((un[..., 0] * half).sum(0), (un[..., 1] * half).sum(0)) / np.maximum(half.sum(0), 1)
        self.tv = (V, np.array(TH)[:, 0, 0] / P['TKS'], tau)   # per-lag tile residual vectors (half px), noise, lag times
        return tested & above[il] & (nab >= 2) & (ratio >= P['TGR']) & (res >= P['TDC']) & (half.sum(0) >= 2)


def traj_decide(pairs, P, info=None):
    """pairs: list of (tj, ti, D[3], sig, a) (times in s, j later than i; D full-res px). -> (verdict 'ok'|'rej'|'unk'|'none', stats)"""
    if len(pairs) < 2: return 'none', {}
    ts = sorted({p[0] for p in pairs} | {p[1] for p in pairs}); J = len(ts)
    if J < 3: return 'none', {}
    ix = {t: n for n, t in enumerate(ts)}; n = len(pairs)
    A = np.zeros((n + 1, J)); B = np.zeros((n + 1, 3)); w = np.zeros(n + 1)
    for r, (tj, ti, D, sg, a) in enumerate(pairs):
        A[r, ix[tj]] = 1; A[r, ix[ti]] = -1; B[r] = D; w[r] = 1.0 / max(sg, 0.1) ** 2
    A[n, J - 1] = 1; w[n] = 1e3   # anchor: x(now) = 0
    ww = w.copy()
    for _ in range(4):
        M_ = (A * ww[:, None]).T @ A + 1e-9 * np.eye(J)
        X = np.linalg.solve(M_, (A * ww[:, None]).T @ B)
        e = B - A @ X; en = np.hypot(e[:n, 0], e[:n, 1]) + np.abs(e[:n, 2])
        s0 = max(1.4826 * float(np.median(en)), 0.2); ww[:n] = w[:n] * np.minimum(1.0, 2.0 * s0 / np.maximum(en, 1e-6))
    tt = np.array(ts); tc = tt - tt.mean(); Stt = float((tc ** 2).sum()); T = float(tt[-1] - tt[0])
    v = (tc[:, None] * (X - X.mean(0))).sum(0) / max(Stt, 1e-9)
    res = X - X.mean(0) - tc[:, None] * v[None]
    sigm = float(np.median([p[3] for p in pairs]))
    dof = max(J - 2, 1)
    s_tr = math.sqrt(float((res[:, :2] ** 2).sum()) / (2 * dof)); s_z = math.sqrt(float((res[:, 2] ** 2).sum()) / dof)
    se_t = max(s_tr, 0.5 * sigm) / math.sqrt(max(Stt, 1e-9)); se_z = max(s_z, 0.5 * sigm) / math.sqrt(max(Stt, 1e-9))
    epair = float(np.median(np.hypot(e[:n, 0], e[:n, 1])))
    epz = float(np.median(np.abs(e[:n, 2])))
    amax = max(p[4] for p in pairs)
    vt = float(np.hypot(v[0], v[1])); vz = abs(float(v[2]))
    At, Az = vt * T, vz * T
    thr = max(P['T0'], amax); thr_s = max(P['T0S'], amax)
    st = dict(J=J, T=round(T, 3), At=round(At, 2), Az=round(Az, 2), zt=round(vt / se_t, 2), zz=round(vz / se_z, 2), ep=round(epair, 2),
              epz=round(epz, 2), thr=round(thr, 2), sig=round(sigm, 2), vx=round(float(v[0]), 2), vy=round(float(v[1]), 2), vz=round(float(v[2]), 2),
              X=[[round(float(q), 2) for q in x] for x in X])
    if At >= thr and vt / se_t >= P['ZT'] and epair <= P['PC'] * At + P['PF']: st['ch'] = 't'; return 'ok', st
    if Az >= thr and vz / se_z >= P['ZT'] and epz <= P['PC'] * Az + P['PF']: st['ch'] = 'z'; return 'ok', st
    info = info or {}
    if J < P['SLAG']: return 'unk', dict(st, why='short')
    if info.get('border', 0): return 'unk', dict(st, why='border')
    if info.get('spread', 1.0) < P['CMIN']: return 'unk', dict(st, why='aper')
    if amax > P['AST']: return 'unk', dict(st, why='cammove')   # camera translated: a near still thing could shift this much
    if (vt + 2 * se_t) * T < thr_s and (vz + 2 * se_z) * T < thr_s and epair <= P['PF'] + 0.5 and epz <= P['PF'] + 0.5: return 'rej', st
    return 'unk', dict(st, why='mixed')


def zone_from_disk(rgbh, u, v, r, uni=1):
    """half-res zone: disk (full-res u, v, r) + uniform-colour components touching it inside the inner ROI (rel43b / emo43), dilated 3 px"""
    H2, W2 = rgbh.shape[:2]; m = np.zeros((H2, W2), np.uint8)
    cv2.circle(m, (int(round(u / 2)), int(round(v / 2))), max(1, int(round(r / 2))), 1, -1); m = m > 0
    ys, xs = np.nonzero(m)
    if len(xs) == 0 or not uni: return m
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max(); mw, mh = x1 - x0 + 1, y1 - y0 + 1
    ex_, ey_ = max(10, mw // 2), max(10, mh // 2)
    X0, X1, Y0, Y1 = max(0, x0 - ex_), min(W2, x1 + ex_ + 1), max(0, y0 - ey_), min(H2, y1 + ey_ + 1)
    _, _, mag = grad(rgbh[Y0:Y1, X0:X1].astype(np.float32)); edge = mag > max(4.0, 0.3 * float(np.percentile(mag, 90)))
    mi = m[Y0:Y1, X0:X1]
    _, lab = cv2.connectedComponents((~edge).astype(np.uint8), connectivity=4)
    touch = np.unique(lab[mi & ~edge]); touch = touch[touch > 0]
    reg = (np.isin(lab, touch) if len(touch) else np.zeros_like(mi)) | mi
    z = np.zeros((H2, W2), np.uint8); z[Y0:Y1, X0:X1] = cv2.dilate(reg.astype(np.uint8), np.ones((7, 7), np.uint8))
    return z > 0


def floor_depth(K, u, v, R, C, fl=None):
    """depth along the optical axis of the floor seen at full-res pixel (u, v); None above the horizon / beyond 8 m.
    fl = (floor normal in camera coords, camera height) overrides R, C (sim sensor normal / height)"""
    nr = R.T @ np.array([0, 0, -1.0]) if fl is None else np.asarray(fl[0], float)
    if fl is not None: C = np.array([0, 0, float(fl[1])])
    d = np.array([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], 1.0]); nd = float(d @ nr)
    if nd <= 1e-3: return None
    z = float(C[2]) / nd
    return z if z < 8.0 else None


def foot_zmin(K, zone, R, C, fl=None):
    """nearest plausible depth of a half-res zone from its floor contact (lowest pixel), as rel43b (0.7 x foot depth, >= 0.25)"""
    ys, xs = np.nonzero(zone)
    if len(xs) == 0 or ys.max() >= zone.shape[0] - 2: return None
    z = floor_depth(K, 2.0 * xs.mean(), 2.0 * ys.max(), R, C, fl)
    return max(0.25, 0.7 * z) if z is not None else None


def pset(spec):
    d = {}
    for x in filter(None, (spec or '').split(';')):
        k_, v_ = x.split(':'); d[k_] = type(P_DEF[k_])(float(v_))
    return d


# ======================================================================== case runner (diag45 sets)
if __name__ == '__main__':
    sys.path.insert(0, f'{N}/seg44'); import render44 as R4
    tag = sys.argv[1]; D45 = f'{N}/diag45/out'; RUNS = f'{N}/t34/runs'; OUT = f'{N}/t45/out'
    PS = pset(os.environ.get('P_SET')); PP = dict(P_DEF); PP.update(PS)
    ONLY = os.environ.get('ONLY'); SFX = os.environ.get('OUTSFX', ''); NOFULL = os.environ.get('NOFULL') == '1'
    K = np.array([[434.55844123, 0, 179.5], [0, 434.55844123, 319.5], [0, 0, 1]])
    Z = np.load(f'{D45}/{tag}.pose45.npz'); T = Z['sim_t']; n = len(T)
    S = dict(np.load(f'{N}/seg44/seg/{tag}.seg44.npz'))
    CS = json.load(open(f'{D45}/{tag}.cases45.json'))['cases']
    ROWS = {}
    for l in open(f'{D45}/{tag}.look45.jsonl'):
        r = json.loads(l); ROWS[r['ci']] = {x['k']: x for x in r['rows']}
    WIN = (0.5, 1.0); cache = {}

    def rgb_at(i):
        if i not in cache:
            cache[i] = cv2.cvtColor(cv2.imread(f'{RUNS}/{tag}_frames/{i:06d}.jpg'), cv2.COLOR_BGR2RGB)
            if len(cache) > 60: cache.pop(next(iter(cache)))
        return cache[i]

    def wstart(i0):
        return next((k for k in range(i0, min(n, i0 + 40)) if Z['we'][k] < PP['WMAX']), None)

    def wframes(ws):
        fr = []; walk = 0
        for k in range(ws, n):
            if T[k] - T[ws] > WIN[-1] + 1e-6: break
            walk = walk + 1 if Z['vb'][k] > 0.08 else 0
            if walk >= 5: break
            fr.append(k)
        return fr

    def tmask(k):
        return R4.mask_of(S, k) if Z['npx'][k] > 0 and Z['pok'][k] else None

    def run_look(ci, c):
        ws = wstart(c['i0'])
        if ws is None: return dict(ci=ci, kind=c['kind'], lab=c['lab'], res=c.get('res'), why='nostand', dec={f'G{int(W * 10)}': 'none' for W in WIN})
        rw = ROWS.get(ci, {}).get(ws)
        if rw is None or not (-8 <= rw['u'] < 368 and -8 <= rw['v'] < 648):
            return dict(ci=ci, ws=ws, kind=c['kind'], lab=c['lab'], res=c.get('res'), why='nopoint', dec={f'G{int(W * 10)}': 'none' for W in WIN})
        fr = wframes(ws); allowed = {k for k in fr if Z['we'][k] < PP['WMAX']}
        L_ = Look(K, PS); zone = None; rows = []; tms = []; pairs = []; infos = []
        for k in fr:
            L_.push(k, T[k], rgb_at(k), Z['Re'][k], Z['Ce'][k], ws, allowed)
            a = time.perf_counter()
            if zone is None: zone = zone_from_disk(L_.buf[-1][6], rw['u'], rw['v'], rw['r'], PP['ZONE'])
            else: zone = L_.follow(zone)
            ev = {}
            if k in allowed and L_.lags:
                zm = foot_zmin(K, zone, Z['Re'][k], Z['Ce'][k]); ev = L_.region(zone, zm)
                for (L, tau, dx, dy, dz, sg, aa) in ev['pairs']: pairs.append((T[k], T[k - L], (dx, dy, dz), sg, aa))
                if ev.get('spread') is not None: infos.append((T[k], ev.get('spread'), ev.get('border')))
            tms.append((time.perf_counter() - a) * 1000)
            ys, xs = np.nonzero(zone)
            row = dict(k=k, t=round(T[k] - T[ws], 3), st=int(k in allowed), why=ev.get('why'), s=ev.get('s'), sp=ev.get('spread'),
                       bd=ev.get('border'), cx=round(2 * float(xs.mean()), 1) if len(xs) else None, cy=round(2 * float(ys.mean()), 1) if len(xs) else None,
                       area=int(len(xs)), pr=ev.get('pairs'))
            mk = tmask(k)
            if mk is not None and len(xs):
                zf = cv2.resize(zone.astype(np.uint8), (360, 640), interpolation=cv2.INTER_NEAREST) > 0
                row['ov'] = round(float((zf & mk).sum()) / max(int(zf.sum()), 1), 3)
            rows.append(row)
        dec = {}; stt = {}
        for W in WIN:
            tW = T[ws] + W + 1e-6; pw = [p for p in pairs if p[0] <= tW]
            iw = [x for x in infos if x[0] <= tW]
            info = dict(spread=float(np.median([x[1] for x in iw])) if iw else 0.0, border=int(np.median([x[2] for x in iw]) >= 1) if iw else 1)
            v, st = traj_decide(pw, PP, info); dec[f'G{int(W * 10)}'] = v; st.pop('X', None) if W < WIN[-1] else None; stt[f'G{int(W * 10)}'] = st
        return dict(ci=ci, ws=ws, kind=c['kind'], lab=c['lab'], res=c.get('res'), i0=c['i0'], dec=dec, st=stt, rows=rows,
                    ms=round(float(np.median(tms)), 1) if tms else None, nst=len(allowed))

    def tilemask(m):
        """full-res bool mask -> 40 x 22 tile map (16 px full-res tiles)"""
        return m[:640, :352].reshape(40, 16, 22, 16).max((1, 3)) > 0

    def run_full(ws, cand):
        fr = wframes(ws); allowed = {k for k in fr if Z['we'][k] < PP['WMAX']}
        L_ = Look(K, PS); hist = deque(maxlen=3); ver = []; tms = []; raw = []
        for k in fr:
            L_.push(k, T[k], rgb_at(k), Z['Re'][k], Z['Ce'][k], ws, allowed)
            if k not in allowed or len(L_.lags) < 2: continue
            a = time.perf_counter(); mv = L_.tiles()
            hist.append(mv); acc = np.any(np.array(hist), 0)
            nl, lab, stt, _ = cv2.connectedComponentsWithStats(acc.astype(np.uint8), connectivity=8)
            comps = sorted([j for j in range(1, nl) if stt[j, cv2.CC_STAT_AREA] >= 2], key=lambda j: -stt[j, cv2.CC_STAT_AREA])[:PP['MAXREG']]
            vm = np.zeros((40, 22), bool)
            mk = tmask(k)
            if mk is not None and comps:
                m8 = tilemask(cv2.dilate(mk.astype(np.uint8), np.ones((17, 17), np.uint8)) > 0)
                raw.append((T[k] - T[ws], any(((lab == j) & m8).sum() >= 2 for j in comps)))
            if max(L_.lags) >= PP['LDEC']:
                for j in comps:
                    tz = np.kron((lab == j).astype(np.uint8), np.ones((8, 8), np.uint8))
                    zone = np.zeros((320, 180), bool); zone[:tz.shape[0], :tz.shape[1]] = tz > 0
                    if PP['FVM'] == 1:   # tile evidence: median relative (local-median) displacement of the region's tiles per lag
                        V_, sg_, tau_ = L_.tv; rg = lab == j; ys_, xs_ = np.nonzero(rg)
                        zr = floor_depth(K, 16.0 * (xs_.mean() + 0.5), min(639.0, 16.0 * (ys_.max() + 4)), Z['Re'][k], Z['Ce'][k])
                        zm = max(0.25, 0.7 * zr) if zr is not None else PP['ZMIN0']; prs = []
                        if PP['ZNEAR'] > 0: zm = min(zm, PP['ZNEAR'])
                        for li, L in enumerate(L_.lags):
                            D2 = 2.0 * np.median(V_[li][rg], 0); dC = Z['Re'][k].T @ (Z['Ce'][k] - Z['Ce'][k - L])
                            aa = PP['SWAY'] * K[0, 0] * float(np.hypot(dC[0], dC[1])) / zm
                            prs.append((T[k], T[k - L], (float(D2[0]), float(D2[1]), 0.0), max(0.2, 2.0 * sg_[li] / math.sqrt(len(xs_)) ** PP['TSQ']), aa))
                        v, _ = traj_decide(prs, dict(PP, T0=PP['TA0']), dict(spread=1.0, border=0))
                    else:
                        ev = L_.region(zone, foot_zmin(K, zone, Z['Re'][k], Z['Ce'][k]), force_s=0.5)
                        prs = [(T[k], T[k - L], (dx, dy, dz), sg, aa) for (L, tau, dx, dy, dz, sg, aa) in ev['pairs']]
                        v, _ = traj_decide(prs, PP, dict(spread=ev.get('spread', 0), border=ev.get('border', 1)))
                    if v == 'ok': vm |= (lab == j)
            tms.append((time.perf_counter() - a) * 1000 + L_.ms.get('flow_h', 0))
            ver.append((k, vm))
        # keep verified tiles confirmed in >= FVER frames (overlap after 1-tile dilation)
        info = []
        for n_, (k, vm) in enumerate(ver):
            if not vm.any(): continue
            dl = cv2.dilate(vm.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            nsup = 1 + sum(1 for m_, (k2, v2) in enumerate(ver) if m_ != n_ and (v2 & dl).any())
            if nsup < PP['FVER']: continue
            mk = tmask(k); nl, lab = cv2.connectedComponents(vm.astype(np.uint8), connectivity=8)
            for j in range(1, nl):
                rg = lab == j; ys, xs = np.nonzero(rg)
                if mk is not None:
                    m8 = tilemask(cv2.dilate(mk.astype(np.uint8), np.ones((17, 17), np.uint8)) > 0)
                    m16 = tilemask(cv2.dilate(mk.astype(np.uint8), np.ones((33, 33), np.uint8)) > 0)
                    hit = int((rg & m8).sum()); fal = not (rg & m16).any()
                else:
                    hit, fal = 0, True
                ch = None
                if cand is not None:
                    cm = np.zeros((640, 352), np.uint8)
                    cv2.circle(cm, (int(np.clip(cand[0], -50, 410)), int(np.clip(cand[1], -50, 690))), int(max(6, cand[2])), 1, -1)
                    ch = bool((rg & tilemask(cm > 0)).any())
                info.append(dict(k=k, t=round(T[k] - T[ws], 3), nt=int(rg.sum()), cx=round((xs.mean() + 0.5) * 16), cy=round((ys.mean() + 0.5) * 16),
                                 hit=hit, false=bool(fal), cand=ch, tiles=np.flatnonzero(rg).tolist()))
        res = {}
        for W in WIN:
            used = [k for k in fr if T[k] - T[ws] <= W + 1e-6]
            vis = np.array([Z['npx'][k] >= 40 and Z['tspeed'][k] >= 0.05 for k in used]); tgt = bool(vis.mean() >= 0.5) if len(vis) else False
            iw = [q for q in info if q['t'] <= W + 1e-6]
            fm = np.zeros(40 * 22, bool)
            for q in iw:
                if q['false']: fm[q['tiles']] = True
            nf = cv2.connectedComponents(fm.reshape(40, 22).astype(np.uint8), connectivity=8)[0] - 1
            res[f'D{int(W * 10)}'] = dict(avail=bool(T[fr[-1]] - T[ws] >= W - 0.15) if fr else False, tgt=tgt, found=any(q['hit'] >= 2 for q in iw),
                                         nfalse=int(nf), dist=round(float(np.median(Z['dist'][used])), 2) if used else None,
                                         cand_hit=any(q['cand'] for q in iw) if cand is not None else None,
                                         n_else=sum(1 for q in iw if q['cand'] is False), raw=any(h for t_, h in raw if t_ <= W + 1e-6))
        for q in info: q.pop('tiles')
        return dict(ws=ws, res=res, regs=info, ms=round(float(np.median(tms)), 1) if tms else None)

    t_s = time.time(); idx = range(len(CS)) if not ONLY else [int(x) for x in ONLY.split(',')]
    fulls = set()
    with open(f'{OUT}/{tag}.grow45{SFX}.jsonl', 'w') as fo:
        for ci in idx:
            c = CS[ci]; r = run_look(ci, c); ws = r.get('ws')
            if not NOFULL and ws is not None:   # full-frame search in parallel for every look (D windows deduplicated in the summary)
                cand = None
                if ws in ROWS.get(ci, {}): q = ROWS[ci][ws]; cand = [q['u'], q['v'], q['r']]
                r['full'] = run_full(ws, cand); r['dwin'] = c['kind'] == 'fix' or ws not in fulls
                fulls.add(ws)
            fo.write(json.dumps(r, default=float) + '\n')
    print(tag, 'cases', len(idx), f'{time.time() - t_s:.0f}s', flush=True)
