"""t45c/grow45c.py: design 055 T45c DEPTH-FREE "stop and look" test (offline, round 3). See HANDOFF.md.
A still point's image motion (after rotation compensation) = rho x p(t): p = unit-inverse-depth parallax from the camera translation
history (direction: epipolar / radial from the FOE; rhythm: sway + settling drift), rho = ONE unknown constant per region. Mover =
residual growing in one direction beyond the best constant; still = small residual and the growth bound tight; the epipolar ambiguity
(motion along p in sync with the camera) shows up as a large se -> cannot tell.
Library: Look3 (T45b Look2 + depth-free whole-image fit: per lag affine + per tile rho, alternating; joint per-tile (rho, v) mover test),
Tracks3 (tile tracks verified by epi_decide), epi_decide (joint fit X(t) = b + rho Pc(t) + v t).
Case runner (main TAG): diag45 cases as t45b/grow45b.py -> out/TAG.g45c{OUTSFX}.jsonl.
Env: P_SET 'K:V;..', ONLY, OUTSFX, TRUEC=1 (true translation = upper bound), CNOISE (AR(1) sigma m of the emulated sensor translation, 0.0007)."""
import sys, os, json, time, math
os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np, cv2
cv2.setNumThreads(1)
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; sys.path.insert(0, f'{N}/t45b'); sys.path.insert(0, f'{N}/t45')
import grow45b as B
G = B.G
P_DEF = dict(B.P_DEF); P_DEF.update(T0=2.0, T0S=1.5, RHOSD=8.0, RHOMAX=12.5, TZT=3.0, RS0=0.6, TDEC=0.6, TNK=2.0, TN0=0.0007, TNS=0.2,
                                   TT0=0.8, FVER=3, TA0=2.0, ZT=3.0, ZW=0.5, NIT=2, OWNM=0, BVAL=2, RMV=0.2)
TH, TW = B.TH, B.TW
pset = lambda spec: {k: type(P_DEF[k])(float(v)) for k, v in (x.split(':') for x in filter(None, (spec or '').split(';')))}
XS, YS = (B.UC / 2 - 90) / 100, (B.VC / 2 - 160) / 100
XD = np.stack([np.ones_like(XS), XS, YS], -1)


def traj_ls(pairs, ts, ix, col, w):
    """least-squares trajectory X(t) (anchor X(now) = 0) of column col of the pairs"""
    J = len(ts); n = len(pairs); A = np.zeros((n + 1, J)); Bm = np.zeros((n + 1, 3))
    for r, p in enumerate(pairs): A[r, ix[p[0]]] = 1; A[r, ix[p[1]]] = -1; Bm[r] = p[col]
    A[n, J - 1] = 1; ww = np.r_[w, 1e3]
    M_ = (A * ww[:, None]).T @ A + 1e-9 * np.eye(J)
    return np.linalg.solve(M_, (A * ww[:, None]).T @ Bm), A, Bm


def epi_decide(pairs, P, info=None):
    """pairs (tj, ti, D[3] full px, sig, p[3] full px per unit rho, sT full px per unit rho of pose noise over the lag) ->
    trajectories X(t), Pc(t); joint fit X = b + rho Pc + v t (rho shared by x / y / zoom, weak prior N(0, RHOSD^2)) -> verdict, stats"""
    if len(pairs) < 2: return 'none', {}
    ts = sorted({p[0] for p in pairs} | {p[1] for p in pairs}); J = len(ts)
    if J < 3: return 'none', {}
    ix = {t: n for n, t in enumerate(ts)}; n = len(pairs)
    w0 = 1.0 / np.maximum([p[3] for p in pairs], 0.1) ** 2; w = w0.copy()
    for _ in range(4):   # robust trajectory of the region
        X, A, Bm = traj_ls(pairs, ts, ix, 2, w)
        e = Bm[:n] - A[:n] @ X; en = np.hypot(e[:, 0], e[:, 1]) + np.abs(e[:, 2])
        s0 = max(1.4826 * float(np.median(en)), 0.2); w = w0 * np.minimum(1.0, 2.0 * s0 / np.maximum(en, 1e-6))
    Pc, _, _ = traj_ls(pairs, ts, ix, 4, w)
    tt = np.array(ts) - ts[-1]; T = float(ts[-1] - ts[0]); sigm = float(np.median([p[3] for p in pairs]))
    # joint model rows: (j, c): X[j,c] = b_c + rho Pc[j,c] + v_c t_j ; unknowns [b0 b1 b2 rho v0 v1 v2]
    M = np.zeros((3 * J, 7)); y = X.reshape(-1)
    for c in range(3):
        M[c::3, c] = 1.0; M[c::3, 3] = Pc[:, c]; M[c::3, 4 + c] = tt
    cw = np.array([1.0, 1.0, P['ZW']])   # zoom channel weight (noisier)
    sc = np.array([max(sigm, 0.3)] * 3); wr = np.ones(J)
    for it in range(3):
        W = (np.tile(cw / sc ** 2, J) * np.repeat(wr, 3))
        Q = (M * W[:, None]).T @ M; Q[3, 3] += 1.0 / P['RHOSD'] ** 2
        try: Cov = np.linalg.inv(Q)
        except np.linalg.LinAlgError: return 'none', {}
        th = Cov @ ((M * W[:, None]).T @ y); res = (y - M @ th).reshape(J, 3)
        dof = max(3 * J - 7, 1)
        st_ = math.sqrt(float((res[:, :2] ** 2).sum()) / max(2 * J - 5, 1)); sz_ = math.sqrt(float((res[:, 2] ** 2).sum()) / max(J - 2, 1))
        sc = np.array([max(st_, 0.5 * sigm, 0.15)] * 2 + [max(sz_, 0.5 * sigm, 0.15)])
        rn = np.hypot(res[:, 0], res[:, 1]); s1 = max(1.4826 * float(np.median(rn)), 0.15); wr = np.minimum(1.0, 2.5 * s1 / np.maximum(rn, 1e-6))
    rho = float(th[3]); se_rho = math.sqrt(max(Cov[3, 3], 0)); v = th[4:7]; Cv = Cov[4:6, 4:6]
    vt = float(np.hypot(v[0], v[1])); vz = abs(float(v[2]))
    try: mt = math.sqrt(max(float(v[:2] @ np.linalg.solve(Cv, v[:2])), 0))
    except np.linalg.LinAlgError: mt = 0.0
    se_max = math.sqrt(max(float(np.linalg.eigvalsh(Cv)[-1]), 0)); se_z = math.sqrt(max(Cov[6, 6], 0))
    sTm = max(p[5] for p in pairs); reff = min(abs(rho) + 2 * se_rho, P['RHOMAX'])
    a = P['TNK'] * sTm * reff
    At, Az = vt * T, vz * T; thr = max(P['T0'], a); thr_s = max(P['T0S'], a)
    epair = float(np.median(np.hypot(e[:, 0], e[:, 1]))); epz = float(np.median(np.abs(e[:, 2])))
    Pr = (M @ np.r_[th[:4], 0, 0, 0]).reshape(J, 3)   # still-hypothesis track b + rho Pc
    st = dict(J=J, T=round(T, 3), At=round(At, 2), Az=round(Az, 2), zt=round(mt, 2), zz=round(vz / max(se_z, 1e-6), 2), se=round(se_max * T, 2),
              rho=round(rho, 2), srho=round(se_rho, 2), a=round(a, 2), thr=round(thr, 2), res=round(st_, 2), ep=round(epair, 2), Pn=round(float(np.abs(Pc[:, :2]).max()), 2),
              X=[[round(float(q), 2) for q in x] for x in X], Pr=[[round(float(q), 2) for q in x] for x in Pr], tt=[round(float(q), 3) for q in tt])
    if At >= thr and mt >= P['ZT'] and epair <= P['PC'] * At + P['PF'] and st_ <= P['RMV'] * At + P['PF']: st['ch'] = 't'; return 'ok', st
    if Az >= thr and vz / max(se_z, 1e-6) >= P['ZT'] and epz <= P['PC'] * Az + P['PF']: st['ch'] = 'z'; return 'ok', st
    info = info or {}
    if J < P['SLAG']: return 'unk', dict(st, why='short')
    if info.get('border', 0): return 'unk', dict(st, why='border')
    if info.get('spread', 1.0) < P['CMIN']: return 'unk', dict(st, why='aper')
    if st_ > P['RS0'] + P['PF']: return 'unk', dict(st, why='resid')
    if (vt + 2 * se_max) * T < thr_s and (vz + 2 * se_z) * T < thr_s and epair <= P['PF'] + 0.5 and epz <= P['PF'] + 0.5: return 'rej', st
    return 'unk', dict(st, why='ambig' if se_max * T > 0.5 * thr_s else 'mixed')


class Look3(B.Look2):
    def __init__(self, K, P=None):
        super().__init__(K, P); self.P = dict(P_DEF); self.P.update(P or {}); self.rho = None
        self.Sn = np.zeros((TH, TW)); self.Sd = np.zeros((TH, TW)); self.SM = np.zeros((TH, TW, 3, 3)); self.SB = np.zeros((TH, TW, 3))

    def ego(self, rho0):
        """depth-free whole-image fit. Per lag: tile flows tv, unit-rho parallax p; alternating: affine A_L on tv - rho p (movers excluded),
        rho per tile = LS over lags (+ decayed sums of past frames). -> self.E[L] = dict(d = tv - affine (half px), p (half px / rho), A, sT, tau)"""
        P = self.P; F = self.flows_half(); self.E = {}
        if len(self.lags) < 2: return False
        gx, gy, mag = self.gradh()
        edge = mag > max(P['TEM'], 0.3 * float(np.percentile(mag[::2, ::2], 90)))
        E = edge[:TH * 8, :TW * 8].reshape(TH, 8, TW, 8); cnt = E.sum((1, 3)); self.tested = cnt >= P['TCN']
        if P['BVAL']:   # tiles whose rotation-warped past frame (longest lag) is fully inside the image (no border-replicate flow)
            Lm = max(self.lags); one = np.ones(mag.shape, np.float32)
            vw = cv2.warpPerspective(one, self.Hrot(Lm, 0.5), (mag.shape[1], mag.shape[0]), flags=cv2.INTER_NEAREST, borderValue=0)
            vt_ = vw[:TH * 8, :TW * 8].reshape(TH, 8, TW, 8).min((1, 3)) > 0.5
            vt_ = cv2.erode(vt_.astype(np.uint8), np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0 if P['BVAL'] >= 2 else vt_
            self.tested = self.tested & vt_
        if self.rho is None: self.rho = np.asarray(rho0, float).copy()
        f = self.K[0, 0]; xn = (B.UC - self.K[0, 2]) / f; yn = (B.VC - self.K[1, 2]) / f
        Rc, Cc = self.buf[-1][3], self.buf[-1][4]; TV = {}; PP_ = {}
        for L in self.lags:
            U = F[L][:TH * 8, :TW * 8].reshape(TH, 8, TW, 8, 2)
            TV[L] = (U * E[..., None]).sum((1, 3)) / np.maximum(cnt, 1)[..., None]
            t = Rc.T @ (Cc - self.buf[-1 - L][4]); tau_ = self.buf[-1][1] - self.buf[-1 - L][1]
            st_ = P['TN0'] * math.sqrt(2.0 * (1.0 - math.exp(-max(tau_, 1e-3) / P['TAUN']))) + P['TNS'] * float(np.linalg.norm(t))
            PP_[L] = np.stack([-f * (t[0] - xn * t[2]), -f * (t[1] - yn * t[2])], -1) / 2.0
            self.E[L] = dict(p=PP_[L], sT=f * st_, tau=tau_)
        sel = self.tested & ~self.excl
        if sel.sum() < 8: sel = self.tested
        Xs = XD[sel]; rho = self.rho
        for it in range(P['NIT']):
            num = np.zeros((TH, TW)); den = np.zeros((TH, TW))
            for L in self.lags:
                p = PP_[L]; y = (TV[L] - rho[..., None] * p)[sel]; w = np.ones(len(y)); A = np.zeros((2, 3))
                for _ in range(3):
                    M_ = (Xs * w[:, None]).T @ Xs + 1e-3 * np.eye(3)
                    A = np.linalg.solve(M_, (Xs * w[:, None]).T @ y).T
                    e = np.hypot(*(y - Xs @ A.T).T); s0 = max(1.4826 * float(np.median(e)), 0.1)
                    w = np.minimum(1.0, 1.5 * s0 / np.maximum(e, 1e-6))
                d = TV[L] - XD @ A.T; self.E[L]['d'] = d; self.E[L]['A'] = A
                num += (d * p).sum(-1); den += (p * p).sum(-1)
            rho = (P['TDEC'] * self.Sn + num + rho0 * 0.25) / (P['TDEC'] * self.Sd + den + 0.25)   # weak pull to the floor/default prior
        self.Sn = P['TDEC'] * self.Sn + num; self.Sd = P['TDEC'] * self.Sd + den; self.rho = rho
        return True

    def tiles3(self):
        """full-frame mover tiles: per tile joint (rho, v) fit over this frame's lags + decayed past sums; v significant and large"""
        P = self.P; lags = self.lags; Mt = np.zeros((TH, TW, 3, 3)); Bt = np.zeros((TH, TW, 3))
        sel = self.tested & ~self.excl
        if sel.sum() < 8: sel = self.tested
        for L in lags:
            e = self.E[L]; d, p, tau = e['d'], e['p'], e['tau']
            ex = d - self.rho[..., None] * p; m = np.hypot(ex[..., 0], ex[..., 1])
            sig = max(0.1, 1.4826 * float(np.median(m[sel]))); e['sig'] = sig
            w = 1.0 / (sig ** 2 + (P['TNK'] * np.minimum(np.abs(self.rho), P['RHOMAX']) * e['sT'] / 2.0) ** 2)
            pp = (p * p).sum(-1)
            Mt[..., 0, 0] += w * pp; Mt[..., 0, 1] += w * tau * p[..., 0]; Mt[..., 0, 2] += w * tau * p[..., 1]
            Mt[..., 1, 1] += w * tau * tau; Mt[..., 2, 2] += w * tau * tau
            Bt[..., 0] += w * (d * p).sum(-1); Bt[..., 1] += w * tau * d[..., 0]; Bt[..., 2] += w * tau * d[..., 1]
        Mt[..., 1, 0] = Mt[..., 0, 1]; Mt[..., 2, 0] = Mt[..., 0, 2]
        Ma = Mt + P['TDEC'] * self.SM; Ba = Bt + P['TDEC'] * self.SB; self.SM, self.SB = Ma, Ba
        Mr = Ma.copy(); Mr[..., 0, 0] += 1.0 / P['RHOSD'] ** 2; Mr += 1e-6 * np.eye(3)
        Cov = np.linalg.inv(Mr); th = (Cov @ Ba[..., None])[..., 0]; v = th[..., 1:]; Cv = Cov[..., 1:, 1:]
        det = Cv[..., 0, 0] * Cv[..., 1, 1] - Cv[..., 0, 1] ** 2
        chi = (v[..., 0] ** 2 * Cv[..., 1, 1] - 2 * v[..., 0] * v[..., 1] * Cv[..., 0, 1] + v[..., 1] ** 2 * Cv[..., 0, 0]) / np.maximum(det, 1e-12)
        taum = max(self.E[L]['tau'] for L in lags)
        disp = np.hypot(v[..., 0], v[..., 1]) * taum   # half px over the longest lag
        a = P['TNK'] * np.minimum(np.abs(th[..., 0]) + 2 * np.sqrt(np.maximum(Cov[..., 0, 0], 0)), P['RHOMAX']) * max(self.E[L]['sT'] for L in lags) / 2.0
        self.tv_ = v; self.trho = th[..., 0]
        return self.tested & (chi >= P['TZT'] ** 2) & (disp >= np.maximum(P['TT0'] * 0.5, a))


class Tracks3(B.Tracks):
    def update(self, L2, mv, k, t):
        P = self.P; acc = mv | self.prev if (self.prev is not None and P['TRK'] >= 2) else mv; self.prev = mv
        nl, lab = cv2.connectedComponents(acc.astype(np.uint8), connectivity=8); comps = [lab == j for j in range(1, nl)]
        comps = sorted([c for c in comps if c.sum() >= 2], key=lambda c: -c.sum())[:P['MAXREG']]
        alive = []
        for c in comps:
            dl = cv2.dilate(c.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            m = next((q for q in self.tr if q['k'] >= k - 3 and (q['mask'] & dl).any() and q not in alive), None)
            if m is None: m = dict(id=len(self.tr) + 1000 * k, pairs=[], nf=0, ver=None, k0=k, rho=0.0); self.tr.append(m)
            m['mask'] = c; m['k'] = k; m['nf'] += 1; alive.append(m); m['rho'] = float(np.median(L2.trho[c]))
            for L in L2.lags:
                e = L2.E[L]; D = 2.0 * np.median(e['d'][c], 0); pp = 2.0 * np.median(e['p'][c], 0)
                m['pairs'].append((t, t - e['tau'], (float(D[0]), float(D[1]), 0.0), max(0.2, 2.0 * e['sig']), (float(pp[0]), float(pp[1]), 0.0), e['sT']))
            if m['ver'] is None and m['nf'] >= P['FVER']:
                v, vs = epi_decide(m['pairs'], dict(P, T0=P['TA0']), dict(spread=1.0, border=0))
                if v == 'ok': m['ver'] = k; m['vst'] = {x: vs.get(x) for x in ('J', 'At', 'zt', 'se', 'rho', 'srho', 'a', 'res', 'ep', 'Pn')}
        self.tr = [q for q in self.tr if q['k'] >= k - 3]
        L2.excl = cv2.dilate(acc.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        return [q for q in alive if q['ver'] is not None]


def rho_init(K, PP, R=None, C=None, fl=None):
    """prior per tile: floor inverse depth below the horizon (lower bound), RFAR elsewhere (gauge start only)"""
    lo, _, _ = B.tile_rho(K, dict(PP, ZNEAR=0.1), R, C, fl=fl)
    return lo


def own_pairs(L2, zone):
    """candidate pairs (L, D3, sig, p3, sT) from T45b region_abs (colour-edge normal flow, absolute, minus the affine)"""
    if L2.P['OWNM'] == 2:   # median of the half-res tile residuals over the zone's tiles
        z = cv2.resize(zone.astype(np.uint8), (360, 640), interpolation=cv2.INTER_NEAREST) > 0; zt = B.tilemask(z) & L2.tested
        ys, xs = np.nonzero(zone); H2, W2 = zone.shape
        if not len(xs): return [], dict(why='nomask')
        border = int((xs.min() <= 1) + (xs.max() >= W2 - 2) + (ys.min() <= 1) + (ys.max() >= H2 - 2))
        if zt.sum() < 1: return [], dict(why='notile', border=border)
        out = []
        for L in L2.lags:
            e = L2.E[L]; D = 2.0 * np.median(e['d'][zt], 0); pp = 2.0 * np.median(e['p'][zt], 0)
            out.append((L, (float(D[0]), float(D[1]), 0.0), max(0.2, 2.0 * e['sig']), (float(pp[0]), float(pp[1]), 0.0), e['sT']))
        return out, dict(spread=1.0, border=border)
    out, inf = L2.region_abs(zone)
    return out, inf


# ======================================================================== twin case runner (diag45 sets)
if __name__ == '__main__':
    sys.path.insert(0, f'{N}/seg44'); import render44 as R4
    tag = sys.argv[1]; D45 = f'{N}/diag45/out'; RUNS = f'{N}/t34/runs'; OUT = f'{N}/t45c/out'
    PS = pset(os.environ.get('P_SET')); PP = dict(P_DEF); PP.update(PS)
    ONLY = os.environ.get('ONLY'); SFX = os.environ.get('OUTSFX', '')
    K = np.array([[434.55844123, 0, 179.5], [0, 434.55844123, 319.5], [0, 0, 1]])
    Z = np.load(f'{D45}/{tag}.pose45.npz'); T = Z['sim_t']; n = len(T)
    CE = Z['Ct'] if os.environ.get('TRUEC') == '1' else B.emul_C(Z['Ce'], T, 4545 + int(tag.split('_s')[-1]), sig=float(os.environ.get('CNOISE', '0.0007')))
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
        L2 = Look3(K, PS); TR = Tracks3(PP); zone = None; zkind = None; pairs = []; infos = []; rows = []; tms = []; regs = []; raw = []
        for k in fr:
            L2.push(k, T[k], rgb_at(k), Z['Re'][k], CE[k], ws, allowed)
            a = time.perf_counter()
            if zone is None: zone, zkind = B.outline_zone(L2.buf[-1][6], rw['u'], rw['v'], rw['r'], PP)
            else: zone = L2.follow(zone)
            ver = []; own = []; inf = {}
            if k in allowed and len(L2.lags) >= 2:
                if L2.ego(rho_init(K, PP, Z['Re'][k], CE[k])):
                    mv = L2.tiles3(); ver = TR.update(L2, mv, k, T[k])
                    zt = B.zone_tiles(zone)
                    own, inf = own_pairs(L2, zone)
                    for (L, D, sg, p3, sT) in own: pairs.append((T[k], T[k - L], D, sg, p3, sT))
                    if inf.get('spread') is not None: infos.append((T[k], inf['spread'], inf['border']))
                    mk = tmask(k)
                    if mk is not None:
                        m8 = B.tilemask(cv2.dilate(mk.astype(np.uint8), np.ones((17, 17), np.uint8)) > 0)
                        raw.append((T[k] - T[ws], bool((mv & m8).sum() >= 2)))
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
            row = dict(k=k, t=round(T[k] - T[ws], 3), st=int(k in allowed), why=inf.get('why'), cx=round(2 * float(xs.mean()), 1) if len(xs) else None,
                       cy=round(2 * float(ys.mean()), 1) if len(xs) else None, area=int(len(xs)), nown=len(own))
            mk = tmask(k)
            if mk is not None and len(xs):
                zf = cv2.resize(zone.astype(np.uint8), (360, 640), interpolation=cv2.INTER_NEAREST) > 0
                row['ov'] = round(float((zf & mk).sum()) / max(int(zf.sum()), 1), 3)
            rows.append(row)
        dec = {}; stt = {}; tile = {}
        for W in WIN:
            tW = T[ws] + W + 1e-6; pw = [p for p in pairs if p[0] <= tW]; iw = [x for x in infos if x[0] <= tW]
            info = dict(spread=float(np.median([x[1] for x in iw])) if iw else 0.0, border=int(np.median([x[2] for x in iw]) >= 1) if iw else 1)
            v, st = epi_decide(pw, PP, info); key = f'G{int(W * 10)}'; dec[key] = v; stt[key] = st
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
    with open(f'{OUT}/{tag}.g45c{SFX}.jsonl', 'w') as fo:
        for ci in idx:
            c = CS[ci]; r = run_case(ci, c); ws = r.get('ws')
            r['dwin'] = c['kind'] == 'fix' or (ws is not None and ws not in seen)
            if ws is not None: seen.add(ws)
            fo.write(json.dumps(r, default=float) + '\n')
    print(tag, 'cases', len(idx), f'{time.time() - t_s:.0f}s', flush=True)
