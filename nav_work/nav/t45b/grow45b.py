"""t45b/grow45b.py: design 055 T45b "stop and look" test with OWN-MOTION PREDICTION (offline, round 2). See HANDOFF.md.
No waiting for the camera to settle: per region the displacement own motion (sensor rotation + image-common residual + sensor
translation x depth interval from ToF / floor / ZNEAR) would cause is predicted; a mover grows over lags in one direction BEYOND it.
Library: Look2 (t45 Look + ego model + full-frame tiles), Tracks (tile regions tracked across frames, verified by ego_decide),
ego_decide (one inverse depth per region fitted in its interval, residual -> t45 traj_decide), outline_zone (candidate from the
colour-edge outline), tile_rho (per tile inverse-depth interval), tof_world (twin ToF cells in world coords).
Case runner (main TAG): diag45 cases as t45/grow45.py, same output schema (+ 'tile' / 'own' verdicts) -> out/TAG.g45b{OUTSFX}.jsonl.
Env: P_SET 'K:V;..', ONLY, OUTSFX, NOTOF=1 (no ToF), TRUEC=1 (true translation, debug)."""
import sys, os, json, time, math
os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np, cv2
from collections import deque
cv2.setNumThreads(1)
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; sys.path.insert(0, f'{N}/t45')
import grow45 as G
P_DEF = dict(G.P_DEF); P_DEF.update(T0=2.0, ZNEAR=0.1, AST=7.5, TAUN=0.5, TN0=0.0007, TNS=0.2, TNK=2.0, RFAR=0.125, TOFR=32.0, TT0=0.8, TKS=3.0, TGR=1.7,
                                   TDC=0.7, FVER=3, TA0=2.0, ZMAXC=3000, TRK=2, OWNS=1, OWNM=1, FOOT=0)
TH, TW = 40, 22


def pset(spec):
    d = {}
    for x in filter(None, (spec or '').split(';')):
        k_, v_ = x.split(':'); d[k_] = type(P_DEF[k_])(float(v_))
    return d


def tof_world(tag, runs):
    """ToF cells of a twin run in WORLD coords (odom -> world with each row's odom / truth trunk pose) -> dict t, P (n,64,3), cls"""
    sys.path.insert(0, f'{N}/t29'); import tof29
    tof29.CACHE = f'{N}/t45b/out/cache'; Tf = tof29.rec(tag, runs=runs)
    tr = []
    for l in open(f'{runs}/{tag}.jsonl'):
        if '"tofz"' not in l: continue
        try: r = json.loads(l)
        except ValueError: continue
        if r.get('tofz') is None or r.get('head') is None: continue
        tr.append((r['odom'], r['truth']))
    assert len(tr) == len(Tf['t']), (len(tr), len(Tf['t']))
    P = Tf['P'].astype(float).copy()
    for k, (o, w) in enumerate(tr):
        dy = w[2] - o[2]; c, s = math.cos(dy), math.sin(dy); q = P[k, :, :2] - np.array(o[:2])
        P[k, :, 0] = c * q[:, 0] - s * q[:, 1] + w[0]; P[k, :, 1] = s * q[:, 0] + c * q[:, 1] + w[1]
    return dict(t=Tf['t'], P=P, cls=Tf['cls'])


def tof_cells(Tw, t, R, C, K):
    """ToF hit / floor cells of the newest 2 rows at time t projected into the camera -> (u, v, z) full-res arrays"""
    if Tw is None: return None
    k = int(np.searchsorted(Tw['t'], t + 0.02, side='right')) - 1
    if k < 0 or t - Tw['t'][k] > 0.25: return None
    P = Tw['P'][max(0, k - 1):k + 1].reshape(-1, 3); cl = Tw['cls'][max(0, k - 1):k + 1].reshape(-1)
    X = (P - np.asarray(C, float)) @ np.asarray(R, float); z = X[:, 2]; ok = ((cl == 1) | (cl == 2)) & (z > 0.05)
    u = K[0, 0] * X[:, 0] / np.maximum(z, 1e-6) + K[0, 2]; v = K[1, 1] * X[:, 1] / np.maximum(z, 1e-6) + K[1, 2]
    return u[ok], v[ok], z[ok]


UC = (np.arange(TW) * 16 + 8.0)[None, :].repeat(TH, 0); VC = (np.arange(TH) * 16 + 8.0)[:, None].repeat(TW, 1)


def tile_rho(K, P, R=None, C=None, fl=None, cells=None):
    """per tile (40 x 22) inverse-depth interval [lo, hi] (1/m): default [RFAR, 1/ZNEAR]; floor bound raises lo (nothing visible lies
    beyond the floor); ToF cells within TOFR px set both (ranges -10 % - 3 cm / +10 % + 3 cm). fl = (normal cam, height) (sim)."""
    lo = np.full((TH, TW), P['RFAR']); hi = np.full((TH, TW), 1.0 / P['ZNEAR'])
    nr = np.asarray(fl[0], float) if fl is not None else np.asarray(R, float).T @ np.array([0, 0, -1.0])
    h = float(fl[1]) if fl is not None else float(C[2])
    d = np.stack([(UC - K[0, 2]) / K[0, 0], (VC + 8 - K[1, 2]) / K[1, 1], np.ones_like(UC)], -1); nd = d @ nr
    zf = np.where(nd > 1e-3, h / np.maximum(nd, 1e-6), np.inf); okf = zf < 8.0
    lo = np.where(okf, np.maximum(lo, 1.0 / np.maximum(zf, 0.05)), lo)
    tof = np.zeros((TH, TW), bool)
    if cells is not None and len(cells[0]):
        u, v, z = cells
        dd = np.hypot(UC.reshape(-1, 1) - u[None], VC.reshape(-1, 1) - v[None]) < P['TOFR']
        zz = np.where(dd, z[None], np.nan); has = dd.any(1)
        if has.any():
            zmin = np.nanmin(np.where(has[:, None], zz, 1.0), 1).reshape(TH, TW); zmax = np.nanmax(np.where(has[:, None], zz, 1.0), 1).reshape(TH, TW)
            hs = has.reshape(TH, TW); tof = hs
            hi = np.where(hs, np.minimum(hi, 1.0 / np.maximum(0.9 * zmin - 0.03, 0.08)), hi)
            lo = np.where(hs, np.maximum(lo, 1.0 / (1.1 * zmax + 0.03)), lo)
    hi = np.maximum(hi, 1.5 * lo); lo = np.minimum(lo, hi)
    return lo, hi, tof


def ego_decide(pairs, lo, hi, P, info=None, still_ok=True, ahi=None):
    """pairs (tj, ti, D[3] full px, sig, p[3] px per unit rho, sT px per unit rho (f sigma_t)): one inverse depth rho* in [lo, hi]
    fitted to all pairs, residual R = D - rho* p -> t45 traj_decide with allowance TNK sT hi. 'still' needs the band
    max |p| (hi - lo) < T0S. -> verdict, stats"""
    if len(pairs) < 2: return 'none', {}
    D = np.array([p[2] for p in pairs], float); Pp = np.array([p[4] for p in pairs], float); w = 1.0 / np.maximum([p[3] for p in pairs], 0.1) ** 2
    den = float((w[:, None] * Pp * Pp).sum())
    rho = float(np.clip((w[:, None] * Pp * D).sum() / den, lo, hi)) if den > 1e-9 else float(np.clip(0.0, lo, hi))
    Rr = D - rho * Pp
    pr = [(p[0], p[1], tuple(Rr[n]), p[3], P['TNK'] * p[5] * (hi if ahi is None else ahi)) for n, p in enumerate(pairs)]
    v, st = G.traj_decide(pr, P, info)
    band = float(np.max(np.hypot(Pp[:, 0], Pp[:, 1]) + np.abs(Pp[:, 2])) * (hi - lo))
    st = dict(st, rho=round(rho, 3), lo=round(lo, 3), hi=round(hi, 3), band=round(band, 2))
    if v == 'rej' and (band >= P['T0S'] or not still_ok): v = 'unk'; st['why'] = 'band'
    return v, st


def outline_zone(rgbh, u, v, r, P):
    """candidate region from the colour-edge outline: closed non-edge component (half res) containing the start point; fallback small
    disk when the component leaks to the ROI border / is tiny or huge. -> (zone bool half res, kind)"""
    H2, W2 = rgbh.shape[:2]; cx, cy = int(round(u / 2)), int(round(v / 2))
    X0, X1, Y0, Y1 = max(0, cx - 50), min(W2, cx + 51), max(0, cy - 60), min(H2, cy + 61)
    z = np.zeros((H2, W2), bool)
    def disk():
        m = np.zeros((H2, W2), np.uint8); cv2.circle(m, (cx, cy), int(max(3, min(r / 2, 6))), 1, -1); return m > 0
    if not (0 <= cx < W2 and 0 <= cy < H2) or X1 - X0 < 10 or Y1 - Y0 < 10: return disk(), 'disk'
    _, _, mag = G.grad(rgbh[Y0:Y1, X0:X1].astype(np.float32)); edge = mag > max(4.0, 0.3 * float(np.percentile(mag, 90)))
    edge = cv2.dilate(edge.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    nl, lab, st, _ = cv2.connectedComponentsWithStats((~edge).astype(np.uint8), connectivity=4)
    px, py = cx - X0, cy - Y0; j = lab[py, px]
    if j == 0:
        ys, xs = np.nonzero(lab[max(0, py - 4):py + 5, max(0, px - 4):px + 5])
        if len(xs):
            q = np.argmin((ys - min(4, py)) ** 2 + (xs - min(4, px)) ** 2); j = lab[max(0, py - 4) + ys[q], max(0, px - 4) + xs[q]]
    if j == 0: return disk(), 'disk'
    x, y, w, h, a = st[j]
    leak = x <= 0 or y <= 0 or x + w >= X1 - X0 or y + h >= Y1 - Y0
    if a < 12 or a > P['ZMAXC'] or leak: return disk(), 'disk'
    reg = (lab == j).astype(np.uint8)
    reg = cv2.morphologyEx(reg, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)); reg = cv2.dilate(reg, np.ones((5, 5), np.uint8))
    z[Y0:Y1, X0:X1] = reg > 0
    return z, 'outline'


class Look2(G.Look):
    def __init__(self, K, P=None):
        super().__init__(K, P); self.P = dict(P_DEF); self.P.update(P or {}); self.excl = np.zeros((TH, TW), bool); self.E = {}

    def ego(self, lo, hi):
        """per lag: tile flows, translation parallax p per tile, image-common affine residual (IRLS, movers excluded) ->
        self.E[L] = dict(d (TH,TW,2) half px after the affine, p (TH,TW,2) half px per unit rho, A (2,3), sT full px per rho)"""
        P = self.P; F = self.flows_half(); self.E = {}
        if len(self.lags) < 2: return False
        gx, gy, mag = self.gradh(); H2, W2 = mag.shape
        edge = mag > max(P['TEM'], 0.3 * float(np.percentile(mag[::2, ::2], 90)))
        E = edge[:TH * 8, :TW * 8].reshape(TH, 8, TW, 8); cnt = E.sum((1, 3)); self.tested = cnt >= P['TCN']
        f = self.K[0, 0]; xn = (UC - self.K[0, 2]) / f; yn = (VC - self.K[1, 2]) / f
        xs, ys = (UC / 2 - 90) / 100, (VC / 2 - 160) / 100
        Xd = np.stack([np.ones_like(xs), xs, ys], -1)[self.tested & ~self.excl]
        rmid = np.sqrt(lo * hi); self.lo, self.hi = lo, hi
        Rc, Cc = self.buf[-1][3], self.buf[-1][4]
        for L in self.lags:
            U = F[L][:TH * 8, :TW * 8].reshape(TH, 8, TW, 8, 2)
            tv = (U * E[..., None]).sum((1, 3)) / np.maximum(cnt, 1)[..., None]
            t = Rc.T @ (Cc - self.buf[-1 - L][4]); tau_ = self.buf[-1][1] - self.buf[-1 - L][1]
            st_ = P['TN0'] * math.sqrt(2.0 * (1.0 - math.exp(-max(tau_, 1e-3) / P['TAUN']))) + P['TNS'] * float(np.linalg.norm(t))   # pose-noise growth over the lag
            p = np.stack([-f * (t[0] - xn * t[2]), -f * (t[1] - yn * t[2])], -1) / 2.0
            sel = self.tested & ~self.excl
            if sel.sum() < 8: sel = self.tested
            y = (tv - rmid[..., None] * p)[sel]; Xs = np.stack([np.ones_like(xs), xs, ys], -1)[sel]
            wb = 1.0 / (0.25 ** 2 + (np.hypot(p[..., 0], p[..., 1]) * (hi - lo) / 2)[sel] ** 2)
            A = np.zeros((2, 3)); w = wb.copy()
            for _ in range(3):
                M_ = (Xs * w[:, None]).T @ Xs + 1e-3 * np.eye(3)
                A = np.linalg.solve(M_, (Xs * w[:, None]).T @ y).T
                e = np.hypot(*(y - Xs @ A.T).T); s0 = max(1.4826 * float(np.median(e)), 0.1)
                w = wb * np.minimum(1.0, 1.5 * s0 / np.maximum(e, 1e-6))
            d = tv - np.stack([np.ones_like(xs), xs, ys], -1) @ A.T
            self.E[L] = dict(d=d, p=p, A=A, sT=f * st_, tau=self.buf[-1][1] - self.buf[-1 - L][1])
        return True

    def tiles2(self):
        """full-frame mover tiles: excess of the tile residual beyond the own-motion depth band, growing over lags"""
        P = self.P; lo, hi = self.lo, self.hi; Ms = []; Vs = []; THs = []
        for L in self.lags:
            e = self.E[L]; d, p = e['d'], e['p']; pp = (p * p).sum(-1)
            rho = np.clip(np.where(pp > 1e-9, (d * p).sum(-1) / np.maximum(pp, 1e-9), 0.0), lo, hi)
            ex = d - rho[..., None] * p; a = P['TNK'] * e['sT'] / 2.0 * hi
            m = np.hypot(ex[..., 0], ex[..., 1]); mm = np.maximum(m - a, 0.0)
            sel = self.tested & ~self.excl
            sig = max(0.1, 1.4826 * float(np.median(m[sel]))) if sel.sum() >= 8 else 1.0
            Ms.append(mm); Vs.append(ex * (mm / np.maximum(m, 1e-6))[..., None]); THs.append(max(P['TT0'] * 0.5, P['TKS'] * sig)); e['sig'] = sig
        M = np.array(Ms); V = np.array(Vs); TH_ = np.array(THs)[:, None, None]
        tau = np.array([self.E[L]['tau'] for L in self.lags]); il = len(self.lags) - 1; js = int(np.argmin(np.abs(tau[:il] - tau[il] / 3)))
        above = M > TH_; nab = above.sum(0); ratio = M[il] / np.maximum(M[js], 0.5 * TH_[js])
        half = M >= 0.5 * TH_; un = V / np.maximum(M, 1e-6)[..., None]
        res = np.hypot((un[..., 0] * half).sum(0), (un[..., 1] * half).sum(0)) / np.maximum(half.sum(0), 1)
        return self.tested & above[il] & (nab >= 2) & (ratio >= P['TGR']) & (res >= P['TDC']) & (half.sum(0) >= 2)

    def region_abs(self, zone):
        """candidate own test: colour-edge normal flow of the zone minus the ego affine, shift + zoom fit (aperture-safe) per lag
        -> pairs [(L, D3 full px, sig, p3, sT)], info"""
        P = self.P; ys, xs = np.nonzero(zone)
        if len(xs) == 0 or not self.E: return [], dict(why='nomask')
        H2, W2 = zone.shape; x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max(); mw, mh = x1 - x0 + 1, y1 - y0 + 1
        border = int((x0 <= 1) + (x1 >= W2 - 2) + (y0 <= 1) + (y1 >= H2 - 2))
        s0 = 1.0 if (len(xs) < P['AFULL'] and P['OWNS']) else 0.5
        mg = 6 if s0 == 0.5 else max(24, mw, mh); U0, U1, V0, V1 = max(0, x0 - mg), min(W2, x1 + mg + 1), max(0, y0 - mg), min(H2, y1 + mg + 1)
        s = s0; f = 2 * s
        if s == 0.5:
            gx, gy, mag = (g[V0:V1, U0:U1] for g in self.gradh()); zc = zone[V0:V1, U0:U1]
            F = self.flows_crop(int(U0), int(V0), int(U1 - U0), int(V1 - V0), 0.5)
        else:
            X0, Y0, Wc, Hc = 2 * int(U0), 2 * int(V0), 2 * int(U1 - U0), 2 * int(V1 - V0)
            gx, gy, mag = G.grad(self.buf[-1][2][Y0:Y0 + Hc, X0:X0 + Wc].astype(np.float32))
            zc = cv2.resize(zone[V0:V1, U0:U1].astype(np.uint8), (Wc, Hc), interpolation=cv2.INTER_NEAREST) > 0
            F = self.flows_crop(X0, Y0, Wc, Hc, 1.0)
        thr = max(4.0, 0.3 * float(np.percentile(mag[::2, ::2], 90))); edge = mag > thr
        k3 = max(3, int(round(3 * f)) | 1)
        cand = edge & (cv2.dilate(zc.astype(np.uint8), np.ones((k3, k3), np.uint8)) > 0)
        info = dict(border=border, s=s, npx=int(len(xs)), nc=int(cand.sum()))
        if info['nc'] < P['NMIN'] * f: info['why'] = 'nocand'; return [], info
        yc, xc = np.nonzero(cand)
        if len(yc) > 600: q = np.linspace(0, len(yc) - 1, 600).astype(int); yc, xc = yc[q], xc[q]
        g = np.maximum(mag[yc, xc], 1e-3); ncx, ncy = gx[yc, xc] / g, gy[yc, xc] / g
        info['spread'] = round(G.spread(mag[yc, xc], ncx, ncy), 3)
        cc = np.array([(x0 + x1 + 1) / 2.0 - U0, (y0 + y1 + 1) / 2.0 - V0]) * f; R0 = 50.0 * f; Rreg = math.sqrt(len(xs) / math.pi) * f
        Ac = np.c_[ncx, ncy, (ncx * (xc - cc[0]) + ncy * (yc - cc[1])) / R0]
        regc = np.diag([P['LAMD'] * len(yc), P['LAMD'] * len(yc), P['LAM'] * 0.1])
        hx = (U0 + xc / f - 90) / 100; hy = (V0 + yc / f - 160) / 100   # half-res coords of the edge pixels for the affine
        ucf = 2.0 * (x0 + x1 + 1) / 2.0; vcf = 2.0 * (y0 + y1 + 1) / 2.0; fk = self.K[0, 0]
        xn, yn = (ucf - self.K[0, 2]) / fk, (vcf - self.K[1, 2]) / fk; Rr_full = Rreg / s / 2.0 * 2.0
        Rc, Cc = self.buf[-1][3], self.buf[-1][4]; out = []
        for L in self.lags:
            e = self.E.get(L)
            if e is None: continue
            A = e['A']; mx = A[0, 0] + A[0, 1] * hx + A[0, 2] * hy; my = A[1, 0] + A[1, 1] * hx + A[1, 2] * hy
            Uf = F[L]; sc = (Uf[yc, xc, 0] - s * 2 * mx) * ncx + (Uf[yc, xc, 1] - s * 2 * my) * ncy
            th, er = G.irls(Ac, sc, regc)
            t = Rc.T @ (Cc - self.buf[-1 - L][4])
            p3 = (-fk * (t[0] - xn * t[2]), -fk * (t[1] - yn * t[2]), Rr_full * t[2])
            sig = max(0.2, e.get('sig', 0.5))
            out.append((L, (float(th[0]) / s, float(th[1]) / s, float(th[2]) * Rreg / R0 / s), sig, p3, e['sT']))
        return out, info


def region_rel(L2, zone, K, lo, hi, zmin=None):
    """candidate own test RELATIVE to its colour-edge ring (t45 Look.region: shift + zoom vs the ring's shift + zoom model) with the
    own-motion prediction for the depth DIFFERENCE region - ring: pairs [(L, D3, sig, p3, sT)], info, (dlo, dhi) interval of rho_z - rho_ring"""
    ev = L2.region(zone, None)
    if not ev.get('pairs'): return [], ev, None
    ys, xs = np.nonzero(zone); zt = zone_tiles(zone)
    if not zt.any(): return [], dict(ev, why='notile'), None
    rg = (cv2.dilate(zt.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0) & ~zt
    zlo, zhi = float(lo[zt].min()), float(hi[zt].max())
    if zmin: zhi = min(zhi, 1.0 / zmin); zlo = min(zlo, zhi)   # FOOT: zone not nearer than 0.7 x its floor-contact depth (rel43b)
    rlo, rhi = (float(lo[rg].min()), float(hi[rg].max())) if rg.any() else (L2.P['RFAR'], 1 / L2.P['ZNEAR'])
    ucf, vcf = 2.0 * xs.mean(), 2.0 * ys.mean(); fk = K[0, 0]; xn, yn = (ucf - K[0, 2]) / fk, (vcf - K[1, 2]) / fk
    Rr = math.sqrt(len(xs) / math.pi) * 2.0; Rc, Cc = L2.buf[-1][3], L2.buf[-1][4]; out = []
    for (L, tau, dx, dy, dz, sg, a) in ev['pairs']:
        e = L2.E.get(L)
        if e is None: continue
        t = Rc.T @ (Cc - L2.buf[-1 - L][4])
        out.append((L, (dx, dy, dz), sg, (-fk * (t[0] - xn * t[2]), -fk * (t[1] - yn * t[2]), Rr * t[2]), e['sT']))
    return out, ev, (zlo - rhi, zhi - rlo, max(zhi, rhi))


class Tracks:
    """tile regions tracked across frames; each track: pairs over time, depth interval, verified flag"""
    def __init__(self, P): self.P = P; self.tr = []; self.prev = None

    def reset(self): self.tr = []; self.prev = None

    def update(self, L2, mv, k, t):
        P = self.P; acc = mv | self.prev if (self.prev is not None and P['TRK'] >= 2) else mv; self.prev = mv
        nl, lab = cv2.connectedComponents(acc.astype(np.uint8), connectivity=8); comps = [lab == j for j in range(1, nl)]
        comps = sorted([c for c in comps if c.sum() >= 2], key=lambda c: -c.sum())[:P['MAXREG']]
        alive = []
        for c in comps:
            dl = cv2.dilate(c.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            m = next((q for q in self.tr if q['k'] >= k - 3 and (q['mask'] & dl).any() and q not in alive), None)
            if m is None: m = dict(id=len(self.tr) + 1000 * k, pairs=[], lo=9.0, hi=0.0, nf=0, ver=None, k0=k); self.tr.append(m)
            m['mask'] = c; m['k'] = k; m['nf'] += 1; alive.append(m)
            m['lo'] = min(m['lo'], float(L2.lo[c].min())); m['hi'] = max(m['hi'], float(L2.hi[c].max()))
            for L in L2.lags:
                e = L2.E[L]; D = 2.0 * np.median(e['d'][c], 0); pp = 2.0 * np.median(e['p'][c], 0)
                m['pairs'].append((t, t - e['tau'], (float(D[0]), float(D[1]), 0.0), max(0.2, 2.0 * e['sig']), (float(pp[0]), float(pp[1]), 0.0), e['sT']))
            if m['ver'] is None and m['nf'] >= P['FVER']:
                v, _ = ego_decide(m['pairs'], m['lo'], m['hi'], dict(P, T0=P['TA0']), dict(spread=1.0, border=0))
                if v == 'ok': m['ver'] = k
        self.tr = [q for q in self.tr if q['k'] >= k - 3]
        L2.excl = cv2.dilate(acc.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        return [q for q in alive if q['ver'] is not None]


def tilemask(m):
    """full-res bool mask -> 40 x 22 tile map"""
    return m[:640, :352].reshape(40, 16, 22, 16).max((1, 3)) > 0


def zone_tiles(zone):
    z = cv2.resize(zone.astype(np.uint8), (360, 640), interpolation=cv2.INTER_NEAREST) > 0
    return cv2.dilate(tilemask(z).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0


def emul_C(Ce, T, seed, sig=0.0007, tau=0.5):
    """kinematic translation estimate: emulated sensor position + AR(1) noise per axis (sig m, tau s), seeded"""
    rng = np.random.default_rng(seed); n = len(T); e = np.zeros((n, 3))
    for i in range(1, n):
        a = math.exp(-max(T[i] - T[i - 1], 1e-3) / tau); e[i] = a * e[i - 1] + math.sqrt(1 - a * a) * sig * rng.normal(size=3)
    return Ce + e


# ======================================================================== twin case runner (diag45 sets)
if __name__ == '__main__':
    sys.path.insert(0, f'{N}/seg44'); import render44 as R4
    tag = sys.argv[1]; D45 = f'{N}/diag45/out'; RUNS = f'{N}/t34/runs'; OUT = f'{N}/t45b/out'
    PS = pset(os.environ.get('P_SET')); PP = dict(P_DEF); PP.update(PS)
    ONLY = os.environ.get('ONLY'); SFX = os.environ.get('OUTSFX', '')
    K = np.array([[434.55844123, 0, 179.5], [0, 434.55844123, 319.5], [0, 0, 1]])
    Z = np.load(f'{D45}/{tag}.pose45.npz'); T = Z['sim_t']; n = len(T)
    CE = Z['Ct'] if os.environ.get('TRUEC') == '1' else emul_C(Z['Ce'], T, 4545 + int(tag.split('_s')[-1]))
    TWD = None if os.environ.get('NOTOF') == '1' else tof_world(tag, RUNS)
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

    def wstart(i0): return next((k for k in range(i0, min(n, i0 + 40)) if Z['we'][k] < PP['WMAX']), None)

    def wframes(ws):
        fr = []; walk = 0
        for k in range(ws, n):
            if T[k] - T[ws] > WIN[-1] + 1e-6: break
            walk = walk + 1 if Z['vb'][k] > 0.08 else 0
            if walk >= 5: break
            fr.append(k)
        return fr

    def tmask(k): return R4.mask_of(S, k) if Z['npx'][k] > 0 and Z['pok'][k] else None

    def run_case(ci, c):
        nod = {f'G{int(W * 10)}': 'none' for W in WIN}
        ws = wstart(c['i0'])
        if ws is None: return dict(ci=ci, kind=c['kind'], lab=c['lab'], res=c.get('res'), why='nostand', dec=nod, tile=nod)
        rw = ROWS.get(ci, {}).get(ws)
        if rw is None or not (-8 <= rw['u'] < 368 and -8 <= rw['v'] < 648):
            return dict(ci=ci, ws=ws, kind=c['kind'], lab=c['lab'], res=c.get('res'), why='nopoint', dec=nod, tile=nod)
        fr = wframes(ws); allowed = {k for k in fr if Z['we'][k] < PP['WMAX']}
        L2 = Look2(K, PS); TR = Tracks(PP); zone = None; zkind = None; pairs = []; infos = []; rows = []; tms = []; regs = []; raw = []
        for k in fr:
            L2.push(k, T[k], rgb_at(k), Z['Re'][k], CE[k], ws, allowed)
            a = time.perf_counter()
            if zone is None: zone, zkind = outline_zone(L2.buf[-1][6], rw['u'], rw['v'], rw['r'], PP)
            else: zone = L2.follow(zone)
            ver = []; own = []; inf = {}
            if k in allowed and len(L2.lags) >= 2:
                lo, hi, tof = tile_rho(K, PP, Z['Re'][k], CE[k], cells=tof_cells(TWD, T[k], Z['Re'][k], CE[k], K))
                if L2.ego(lo, hi):
                    mv = L2.tiles2(); ver = TR.update(L2, mv, k, T[k])
                    zt = zone_tiles(zone)
                    if PP['OWNM'] == 1:
                        zm = G.foot_zmin(K, zone, Z['Re'][k], CE[k]) if PP['FOOT'] else None
                        own, inf, iv = region_rel(L2, zone, K, lo, hi, zm)
                        zlo, zhi, zah = iv if iv else (0, 0, 0)
                    else:
                        own, inf = L2.region_abs(zone)
                        zlo, zhi = (float(lo[zt].min()), float(hi[zt].max())) if zt.any() else (PP['RFAR'], 1 / PP['ZNEAR']); zah = zhi
                    for (L, D, sg, p3, sT) in own: pairs.append((T[k], T[k - L], D, sg, p3, sT, zlo, zhi, zah))
                    if inf.get('spread') is not None: infos.append((T[k], inf['spread'], inf['border']))
                    mk = tmask(k)
                    if mk is not None:
                        m8 = tilemask(cv2.dilate(mk.astype(np.uint8), np.ones((17, 17), np.uint8)) > 0)
                        raw.append((T[k] - T[ws], bool((mv & m8).sum() >= 2)))
                    for q in ver:
                        rg = q['mask']; ys, xs = np.nonzero(rg)
                        if mk is not None:
                            m16 = tilemask(cv2.dilate(mk.astype(np.uint8), np.ones((33, 33), np.uint8)) > 0)
                            hit = int((rg & m8).sum()); fal = not (rg & m16).any()
                        else: hit, fal = 0, True
                        regs.append(dict(k=k, t=round(T[k] - T[ws], 3), id=q['id'], nt=int(rg.sum()), cx=round((xs.mean() + 0.5) * 16), cy=round((ys.mean() + 0.5) * 16),
                                         hit=hit, false=bool(fal), cand=bool((rg & zt).any()), tiles=np.flatnonzero(rg).tolist(), tof=bool(tof[rg].any()),
                                         lo=round(q['lo'], 2), hi=round(q['hi'], 2)))
            tms.append((time.perf_counter() - a) * 1000 + L2.ms.get('flow_h', 0))
            ys, xs = np.nonzero(zone)
            row = dict(k=k, t=round(T[k] - T[ws], 3), st=int(k in allowed), why=inf.get('why'), cx=round(2 * float(xs.mean()), 1) if len(xs) else None,
                       cy=round(2 * float(ys.mean()), 1) if len(xs) else None, area=int(len(xs)), nown=len(own))
            mk = tmask(k)
            if mk is not None and len(xs):
                zf = cv2.resize(zone.astype(np.uint8), (360, 640), interpolation=cv2.INTER_NEAREST) > 0
                row['ov'] = round(float((zf & mk).sum()) / max(int(zf.sum()), 1), 3)
            rows.append(row)
        dec = {}; stt = {}; tile = {}
        for W in WIN:
            tW = T[ws] + W + 1e-6; pw = [p[:6] for p in pairs if p[0] <= tW]; iw = [x for x in infos if x[0] <= tW]
            info = dict(spread=float(np.median([x[1] for x in iw])) if iw else 0.0, border=int(np.median([x[2] for x in iw]) >= 1) if iw else 1)
            zlo = min([p[6] for p in pairs if p[0] <= tW], default=PP['RFAR']); zhi = max([p[7] for p in pairs if p[0] <= tW], default=1 / PP['ZNEAR'])
            zah = max([p[8] for p in pairs if p[0] <= tW], default=1 / PP['ZNEAR'])
            v, st = ego_decide(pw, zlo, zhi, PP, info, ahi=zah); key = f'G{int(W * 10)}'; dec[key] = v; st.pop('X', None); stt[key] = st
            tile[key] = 'ok' if any(q['cand'] for q in regs if q['t'] <= W + 1e-6) else 'unk'
        res = {}
        for W in WIN:
            used = [k for k in fr if T[k] - T[ws] <= W + 1e-6]
            vis = np.array([Z['npx'][k] >= 40 and Z['tspeed'][k] >= 0.05 for k in used]); tgt = bool(vis.mean() >= 0.5) if len(vis) else False
            iw = [q for q in regs if q['t'] <= W + 1e-6]
            fm = np.zeros(TH * TW, bool)
            for q in iw:
                if q['false']: fm[q['tiles']] = True
            nf = cv2.connectedComponents(fm.reshape(TH, TW).astype(np.uint8), connectivity=8)[0] - 1
            res[f'D{int(W * 10)}'] = dict(avail=bool(T[fr[-1]] - T[ws] >= W - 0.15) if fr else False, tgt=tgt, found=any(q['hit'] >= 2 for q in iw),
                                         nfalse=int(nf), dist=round(float(np.median(Z['dist'][used])), 2) if used else None,
                                         cand_hit=any(q['cand'] for q in iw), n_else=sum(1 for q in iw if not q['cand']), raw=any(h for t_, h in raw if t_ <= W + 1e-6))
        for q in regs: q.pop('tiles')
        return dict(ci=ci, ws=ws, kind=c['kind'], lab=c['lab'], res=c.get('res'), i0=c['i0'], zkind=zkind, dec=dec, tile=tile, st=stt, rows=rows,
                    full=dict(ws=ws, res=res, regs=regs, ms=round(float(np.median(tms)), 1) if tms else None), ms=round(float(np.median(tms)), 1) if tms else None,
                    nst=len(allowed))

    t_s = time.time(); idx = range(len(CS)) if not ONLY else [int(x) for x in ONLY.split(',')]; seen = set()
    with open(f'{OUT}/{tag}.g45b{SFX}.jsonl', 'w') as fo:
        for ci in idx:
            c = CS[ci]; r = run_case(ci, c); ws = r.get('ws')
            r['dwin'] = c['kind'] == 'fix' or (ws is not None and ws not in seen)
            if ws is not None: seen.add(ws)
            fo.write(json.dumps(r, default=float) + '\n')
    print(tag, 'cases', len(idx), f'{time.time() - t_s:.0f}s', flush=True)
