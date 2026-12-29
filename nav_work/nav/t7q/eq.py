"""t7q/eq.py: design 055 T7q - a minimal edge-motion tracker (Python prototype, no net).

Epi cue (vision-sim/epi_cue.py, T7f): every EPI_EVERY-th frame at 90 x 160 (the net's size), score s = max(z_1frame,
min(z_long, z_mid)) (long baseline = the most recent frame >= 3 cm away while walking), confidence c = 1-frame
confidence. Evidence pixels: s >= S_HI and c >= C_MIN (low confidence = unknown, never evidence). If evidence covers more
than GLOBAL_FRAC of the confident pixels the frame is unknown (global light change / timing error).

1. Discovery: evidence pixels grouped by 8-connectivity (after a 3x3 dilation) into clusters >= NPIX pixels. A cluster's
   floor point = its lowest pixel's ray on the floor (world/odometry frame); above the horizon only its ray direction.
   Clusters are chained into candidates across epi frames when the floor point is where the candidate's last one
   (+ its velocity) predicts (tolerance grows with range and time) or, without floor points, the world ray is within an
   angle. A candidate becomes the lock when it has CONS_N hits in the last CONS_W epi frames, there is no lock and it is
   not in a ban zone. Saccadic suppression: while the camera turns faster than SACC deg/s clusters neither start nor
   feed candidates (the lock itself is never suppressed).
2. Hold: the lock's own points (Shi-Tomasi corners inside its evidence cluster; cluster pixels if no corners), followed
   every frame by pyramidal LK seeded with the still-world prediction (sensor rotation + translation parallax at the
   lock's depth from its floor point) + the lock's last residual motion; forward-backward check. Residual =
   observed - still-world prediction. If enough points move (residual > MOV_TOL + ROT_FRAC x rotation shift) they form
   the group (median residual, inliers within GRP_TOL); points that stay still or move otherwise while the group moves
   are dropped after 2 strikes. On epi frames evidence clusters touching the lock box add corners (refresh).
3. Drop: still (1 s residual path < STILL_PX and scale change < STILL_SCALE, no epi support) for STILL_S (3 s) -> drop
   + ban the spot BAN_S s; probation: a new lock must show PROB_PX of residual motion within PROB_S or it is dropped
   + banned (q2: PROB_ROT - the residual path must also beat PROB_ROT x the summed rotation shift of the points, since
   gyro timing errors accumulate along the turn; TENT=1 - the lock is reported only once confirmed); points lost (< MIN_PTS) -> coast up to COAST_N frames (re-seeded by a cluster near the prediction), then
   drop; left the view -> drop.
No truth is used."""
import sys, time, math, numpy as np, cv2
from collections import deque
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/vision-sim')
import epi_cue as EC

DEF = dict(EPI_EVERY=2, S_HI=4.0, C_MIN=3.0, GLOBAL_FRAC=0.25, NPIX=4,
           CONS_N=3, CONS_W=4, CAND_TTL=3, W_TOL0=0.20, W_TOL_R=0.15, W_VMAX=1.2, ANG_TOL=6.0,
           SACC=120.0,
           MAXPTS=40, MIN_PTS=3, FB_TOL=1.0, MOV_TOL=1.0, ROT_FRAC=0.1, GRP_TOL=2.0, STRIKES=2,
           STILL_PX=3.0, STILL_SCALE=0.03, STILL_S=3.0, SUPPORT_PX=6,
           PROB_S=1.0, PROB_PX=4.0, PROB_ROT=0.0, TENT=0, BAN_S=5.0, BAN_R=0.4,
           COAST_N=6, REACQ_PX=40.0, REF_MARGIN=15, DEPTH0=1.5)
NW, NH = 90, 160     # epi size (the net's)
SC = 4.0             # full / epi


def pix_ray(K, Rc, u, v):
    d = np.linalg.inv(K) @ np.array([u, v, 1.0])
    d = Rc @ d
    return d / np.linalg.norm(d)


def floor_pt(K, Rc, C, u, v):
    d = pix_ray(K, Rc, u, v)
    if d[2] > -0.02:
        return None
    lam = -C[2] / d[2]
    p = C + lam * d
    if np.hypot(p[0] - C[0], p[1] - C[1]) > 10:
        return None
    return p


class EdgeTracker:
    def __init__(self, K, P=None):
        self.P = dict(DEF); self.P.update(P or {})
        self.K = K.astype(float)
        self.Kn = K.astype(float).copy(); self.Kn[:2] *= NW / 360.0
        self.HF = deque(maxlen=EC.LONG_CAP + 1); self.HS = deque(maxlen=EC.LONG_CAP + 1); self.HL = deque(maxlen=EC.LONG_CAP + 1)
        self.prev_gray = None; self.prev = None; self.nf = 0
        self.cands = []; self.bans = []; self.lock = None; self.t = 0.0
        self.last = {}

    # ---------------------------------------------------------------- epi
    def epi(self, fr):
        """-> s, c (NH, NW) or None"""
        if len(self.HF) < 2 or self.HS[-1] is None:
            return None
        prev, R1, t1, n1, h1, past, mid = EC.history_pairs(list(self.HF), list(self.HS), list(self.HL))
        now = self.HF[-1]
        z1, c1 = EC.epi_evidence(now, prev, R1, t1, self.Kn, n1, h1)
        s = z1
        if past is not None:
            zk, _ = EC.epi_evidence(now, past[0], past[1], past[2], self.Kn, past[3], past[4], levels=3)
            zm = EC.epi_evidence(now, mid[0], mid[1], mid[2], self.Kn, mid[3], mid[4], levels=3)[0] if mid is not None else z1
            s = np.maximum(z1, np.minimum(zk, zm))
        return s, c1

    def clusters(self, s, c, fr):
        P = self.P
        conf = c >= P['C_MIN']
        E = (s >= P['S_HI']) & conf
        frac = E.sum() / max(conf.sum(), 1)
        if frac > P['GLOBAL_FRAC']:
            return [], E, True
        Ed = cv2.dilate(E.astype(np.uint8), np.ones((3, 3), np.uint8))
        nl, lab, st, _ = cv2.connectedComponentsWithStats(Ed, connectivity=8)
        out = []
        for k in range(1, nl):
            m = (lab == k) & E
            npx = int(m.sum())
            if npx < P['NPIX']:
                continue
            ys, xs = np.nonzero(m)
            u = (xs + 0.5) * SC - 0.5; v = (ys + 0.5) * SC - 0.5
            vb = v.max(); ub = float(np.median(u[v >= vb - SC]))
            fp = floor_pt(self.K, fr['Rc'], fr['C'], ub, vb + 0.5 * SC)
            cu, cv_ = float(u.mean()), float(v.mean())
            out.append(dict(u=cu, v=cv_, npx=npx, bb=(u.min() - 2, v.min() - 2, u.max() + 2, v.max() + 2), xs=xs, ys=ys,
                            fp=fp, ray=pix_ray(self.K, fr['Rc'], cu, cv_), smean=float(s[m].mean())))
        return out, E, False

    # ---------------------------------------------------------------- discovery
    def _match(self, cd, cl, t):
        P = self.P
        dt = t - cd['t']
        if cd['fp'] is not None and cl['fp'] is not None:
            pred = cd['fp'] + cd['vel'] * dt
            rng = np.hypot(cl['fp'][0] - self.C[0], cl['fp'][1] - self.C[1])
            d = np.hypot(*(cl['fp'] - pred)[:2])
            tol = P['W_TOL0'] + P['W_TOL_R'] * rng + P['W_VMAX'] * dt
            return d / tol if d <= tol else None
        ang = math.degrees(math.acos(np.clip(cd['ray'] @ cl['ray'], -1, 1)))
        tol = P['ANG_TOL'] + 40.0 * dt
        return ang / tol if ang <= tol else None

    def discover(self, cls, t, ei, sacc):
        P = self.P
        self.cands = [cd for cd in self.cands if ei - cd['last_ei'] <= P['CAND_TTL']]
        if sacc:
            return
        used = set()
        for cd in sorted(self.cands, key=lambda c: -len(c['hits'])):
            best = None
            for j, cl in enumerate(cls):
                if j in used: continue
                m = self._match(cd, cl, t)
                if m is not None and (best is None or m < best[0]): best = (m, j)
            if best is not None:
                cl = cls[best[1]]; used.add(best[1])
                if cl['fp'] is not None and cd['fp'] is not None and t > cd['t']:
                    v = (cl['fp'] - cd['fp']) / (t - cd['t']); sp = np.hypot(v[0], v[1])
                    v = v * min(1.0, 2.0 / max(sp, 1e-6)); v[2] = 0
                    cd['vel'] = 0.5 * cd['vel'] + 0.5 * v
                cd.update(fp=cl['fp'] if cl['fp'] is not None else cd['fp'], ray=cl['ray'], t=t, last_ei=ei, cl=cl)
                cd['hits'].append(ei)
        for j, cl in enumerate(cls):
            if j not in used:
                self.cands.append(dict(fp=cl['fp'], ray=cl['ray'], vel=np.zeros(3), t=t, last_ei=ei, hits=[ei], cl=cl))

    def banned(self, cd, t):
        P = self.P
        self.bans = [b for b in self.bans if b['until'] > t]
        for b in self.bans:
            if b['fp'] is not None and cd['fp'] is not None:
                if np.hypot(*(b['fp'] - cd['fp'])[:2]) < P['BAN_R']: return True
            elif math.degrees(math.acos(np.clip(b['ray'] @ cd['ray'], -1, 1))) < 5: return True
        return False

    # ---------------------------------------------------------------- hold
    def _seed_pts(self, gray, cls, box, existing=None):
        """corners inside the clusters' pixels (dilated) within box; cluster pixels if no corners"""
        P = self.P
        m = np.zeros((NH, NW), np.uint8)
        for cl in cls: m[cl['ys'], cl['xs']] = 1
        mf = cv2.resize(m, (360, 640), interpolation=cv2.INTER_NEAREST)
        mf = cv2.dilate(mf, np.ones((7, 7), np.uint8))
        if box is not None:
            bm = np.zeros_like(mf); x0, y0, x1, y1 = [int(round(q)) for q in box]
            bm[max(0, y0):max(0, y1 + 1), max(0, x0):max(0, x1 + 1)] = 1; mf &= bm
        need = P['MAXPTS'] - (0 if existing is None else len(existing))
        if need <= 0 or not mf.any():
            return np.zeros((0, 2), np.float32)
        if existing is not None and len(existing):
            for p in existing: cv2.circle(mf, (int(p[0]), int(p[1])), 4, 0, -1)
        c = cv2.goodFeaturesToTrack(gray, need, 0.01, 5, mask=mf)
        pts = c.reshape(-1, 2) if c is not None else np.zeros((0, 2), np.float32)
        if len(pts) < 4:
            ys, xs = np.nonzero(mf[::4, ::4]); extra = np.stack([xs * 4 + 1.5, ys * 4 + 1.5], 1).astype(np.float32)
            if len(extra) > need - len(pts): extra = extra[np.linspace(0, len(extra) - 1, max(need - len(pts), 0)).astype(int)]
            pts = np.vstack([pts, extra])
        return pts.astype(np.float32)

    def _depth(self, cl, fr):
        if cl is not None and cl['fp'] is not None:
            z = (fr['Rc'].T @ (cl['fp'] - fr['C']))[2]
            if 0.15 < z < 10: return float(z)
        return None

    def start_lock(self, cd, gray, fr, t):
        cl = cd['cl']
        pts = self._seed_pts(gray, [cl], None)
        if len(pts) < self.P['MIN_PTS']:
            return
        self.lock = dict(pts=pts, strike=np.zeros(len(pts), int), vres=np.zeros(2), depth=self._depth(cl, fr) or self.P['DEPTH0'],
                         t0=t, still_t=0.0, ring=deque(maxlen=17), sring=deque(maxlen=17), prob_path=np.zeros(2), prob_max=0.0,
                         prob_ok=False, prob_rot=0.0, coast=0, pos=np.array([cl['u'], cl['v']]), fp=cd['fp'], ray=cd['ray'], support_t=t,
                         bb=cl['bb'])
        self.cands = [c for c in self.cands if c is not cd]

    def drop(self, why, t, ban):
        L = self.lock
        if ban:
            self.bans.append(dict(fp=L['fp'], ray=L['ray'], until=t + self.P['BAN_S']))
        self.last['drop'] = why
        self.lock = None

    def predict_still(self, pts, fr, depth):
        """still-world position now of points seen in the previous frame at z-depth depth"""
        Ki = np.linalg.inv(self.K)
        X = (np.c_[pts, np.ones(len(pts))] @ Ki.T) * depth
        Xn = X @ fr['rel'].T + fr['stp']
        z = np.maximum(Xn[:, 2], 0.05)
        return np.stack([self.K[0, 0] * Xn[:, 0] / z + self.K[0, 2], self.K[1, 1] * Xn[:, 1] / z + self.K[1, 2]], 1).astype(np.float32)

    def hold(self, gray, fr, dt):
        P = self.P; L = self.lock
        if L['coast'] > 0 or len(L['pts']) == 0:
            # coasting: predicted position only
            L['pos'] = self.predict_still(L['pos'][None].astype(np.float32), fr, L['depth'])[0] + L['vres']
            L['vres'] = L['vres'] * 0.85
            return
        p0 = L['pts']
        ps = self.predict_still(p0, fr, L['depth'])
        seed = (ps + L['vres']).astype(np.float32)
        p1, st1, _ = cv2.calcOpticalFlowPyrLK(self.prev_gray, gray, p0, seed.copy(), winSize=(15, 15), maxLevel=3,
                                             flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
        pb, st2, _ = cv2.calcOpticalFlowPyrLK(gray, self.prev_gray, p1, p0.copy(), winSize=(15, 15), maxLevel=3,
                                             flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
        ok = (st1[:, 0] == 1) & (st2[:, 0] == 1) & (np.linalg.norm(pb - p0, axis=1) < P['FB_TOL'])
        ok &= (p1[:, 0] >= 0) & (p1[:, 0] < 360) & (p1[:, 1] >= 0) & (p1[:, 1] < 640)
        r = p1 - ps
        tol = P['MOV_TOL'] + P['ROT_FRAC'] * np.linalg.norm(ps - p0, axis=1)
        mov = ok & (np.linalg.norm(r, axis=1) > tol)
        nv = int(ok.sum())
        strike = L['strike'].copy()
        moving = nv >= P['MIN_PTS'] and mov.sum() >= max(P['MIN_PTS'], 0.3 * nv)
        if moving:
            gm = np.median(r[mov], 0)
            inl = mov & (np.linalg.norm(r - gm, axis=1) < max(P['GRP_TOL'], 0.3 * np.linalg.norm(gm)))
            strike[ok & ~inl] += 1; strike[inl] = 0
        else:
            gm = np.median(r[ok], 0) if nv else np.zeros(2)
            inl = ok
        keep = ok & (strike < P['STRIKES'])
        # scale change of the kept points vs their still prediction
        if keep.sum() >= 3:
            a = p1[keep]; b = ps[keep]
            sa = np.median(np.linalg.norm(a - np.median(a, 0), axis=1)); sb = np.median(np.linalg.norm(b - np.median(b, 0), axis=1))
            dls = math.log(max(sa, 0.5) / max(sb, 0.5)) if sb > 3 else 0.0
        else:
            dls = 0.0
        L['pts'] = p1[keep]; L['strike'] = strike[keep]
        L['vres'] = gm if moving else 0.5 * gm
        L['ring'].append(gm); L['sring'].append(dls)
        L['prob_path'] = L['prob_path'] + gm
        L['prob_rot'] += float(np.median(np.linalg.norm(ps - p0, axis=1))) if len(p0) else 0.0
        L['prob_max'] = max(L['prob_max'], float(np.linalg.norm(L['prob_path'])) - P['PROB_ROT'] * L['prob_rot'])
        L['moving_now'] = bool(moving)
        if len(L['pts']) >= P['MIN_PTS']:
            src = p1[keep & inl] if (keep & inl).sum() >= P['MIN_PTS'] else L['pts']
            L['pos'] = np.median(src, 0)
            L['bb'] = (float(src[:, 0].min()), float(src[:, 1].min()), float(src[:, 0].max()), float(src[:, 1].max()))
        else:
            L['coast'] = 1
            L['pos'] = np.median(ps, 0) + L['vres'] if len(ps) else L['pos']

    def refresh(self, cls, gray, fr, t):
        """epi frame: clusters touching the lock box support it, add corners, update depth / floor point; coast re-seed"""
        P = self.P; L = self.lock
        if L['coast'] > 0:
            best = None
            for cl in cls:
                d = np.hypot(cl['u'] - L['pos'][0], cl['v'] - L['pos'][1])
                if d < P['REACQ_PX'] + 2 * np.linalg.norm(L['vres']) and (best is None or d < best[0]): best = (d, cl)
            if best is not None:
                pts = self._seed_pts(gray, [best[1]], None)
                if len(pts) >= P['MIN_PTS']:
                    L.update(pts=pts, strike=np.zeros(len(pts), int), coast=0, pos=np.array([best[1]['u'], best[1]['v']]), bb=best[1]['bb'], support_t=t)
                    d_ = self._depth(best[1], fr)
                    if d_: L['depth'] = d_
                    if best[1]['fp'] is not None: L['fp'] = best[1]['fp']
                    L['ray'] = best[1]['ray']
            return []
        x0, y0, x1, y1 = L['bb']; m = P['REF_MARGIN']
        box = (x0 - m, y0 - m, x1 + m, y1 + m)
        sup = [cl for cl in cls if not (cl['bb'][2] < box[0] or cl['bb'][0] > box[2] or cl['bb'][3] < box[1] or cl['bb'][1] > box[3])]
        npx = sum(cl['npx'] for cl in sup)
        if npx >= P['SUPPORT_PX']:
            L['support_t'] = t
        if sup:
            add = self._seed_pts(gray, sup, (box[0] - 15, box[1] - 15, box[2] + 15, box[3] + 15), L['pts'])
            if len(add):
                L['pts'] = np.vstack([L['pts'], add]).astype(np.float32); L['strike'] = np.r_[L['strike'], np.zeros(len(add), int)]
            low = max(sup, key=lambda c: c['bb'][3])
            d_ = self._depth(low, fr)
            if d_: L['depth'] = d_
            if low['fp'] is not None: L['fp'] = low['fp']
        L['ray'] = pix_ray(self.K, fr['Rc'], float(L['pos'][0]), float(L['pos'][1]))
        return sup

    # ---------------------------------------------------------------- frame
    def update(self, fr):
        t0 = time.perf_counter()
        P = self.P; t = fr['sim_t']; dt = (t - self.t) if self.prev_gray is not None else 0.06; self.t = t
        self.C = fr['C']
        gray = cv2.cvtColor(fr['bgr'], cv2.COLOR_BGR2GRAY)
        small = cv2.resize(cv2.cvtColor(fr['bgr'], cv2.COLOR_BGR2RGB), (NW, NH), interpolation=cv2.INTER_AREA)
        if fr['gap']:
            self.HF.clear(); self.HS.clear(); self.HL.clear(); self.prev_gray = None
            if self.lock is not None: self.drop('gap', t, False)
        self.HF.append(small); self.HS.append(None if fr['gap'] else (fr['rel'], fr['stp'])); self.HL.append((fr['normal'], fr['height']))
        rot = math.degrees(math.acos(np.clip((np.trace(fr['rel']) - 1) / 2, -1, 1))) / max(dt, 1e-3)
        sacc = rot > P['SACC']
        self.last = {'rot': round(rot, 1), 'sacc': bool(sacc)}
        # hold
        if self.lock is not None and self.prev_gray is not None:
            self.hold(gray, fr, dt)
        # epi frame
        ep = None; t_e = 0.0
        if self.nf % P['EPI_EVERY'] == 0:
            te = time.perf_counter()
            r = self.epi(fr)
            t_e = (time.perf_counter() - te) * 1000
            if r is not None:
                cls, E, glob = self.clusters(r[0], r[1], fr)
                self.last.update(ncl=len(cls), glob=bool(glob))
                lock_cls = []
                if self.lock is not None:
                    lock_cls = self.refresh(cls, gray, fr, t)
                free = [cl for cl in cls if not any(cl is c for c in lock_cls)]
                self.ei = getattr(self, 'ei', 0) + 1
                self.discover(free, t, self.ei, sacc)
                if self.lock is None and not sacc:
                    ok = [cd for cd in self.cands if sum(1 for h in cd['hits'] if h > self.ei - P['CONS_W']) >= P['CONS_N']
                          and cd['last_ei'] == self.ei and not self.banned(cd, t)]
                    if ok:
                        cd = max(ok, key=lambda c: (len(c['hits']), c['cl']['npx']))
                        self.start_lock(cd, gray, fr, t)
                ep = True
        self.nf += 1
        # drop rules
        if self.lock is not None:
            L = self.lock
            if L['coast'] > 0:
                L['coast'] += 1
                if L['coast'] > P['COAST_N']: self.drop('lost', t, False)
                elif not (-20 <= L['pos'][0] < 380 and -20 <= L['pos'][1] < 660): self.drop('left', t, False)
            if self.lock is not None and L['coast'] == 0:
                ring = np.array(L['ring']) if len(L['ring']) else np.zeros((1, 2))
                path = float(np.linalg.norm(ring.sum(0))); sc_ = abs(sum(L['sring']))
                supported = (t - L['support_t']) < 0.5
                still = path < P['STILL_PX'] and sc_ < P['STILL_SCALE'] and not supported
                L['still_t'] = L['still_t'] + dt if still else 0.0
                if L['still_t'] >= P['STILL_S']: self.drop('still', t, True)
                elif not L['prob_ok']:
                    if L['prob_max'] >= P['PROB_PX']: L['prob_ok'] = True
                    elif t - L['t0'] >= P['PROB_S']: self.drop('probation', t, True)
        self.prev_gray = gray
        ms = (time.perf_counter() - t0) * 1000
        L = self.lock
        if L is None or (P['TENT'] and not L['prob_ok']):
            return dict(st='search', u=None, v=None, half=None, misses=0, still=0, ntg=0, bb=None, ms=ms, epi_ms=t_e, ep=ep is not None)
        x0, y0, x1, y1 = L['bb']
        return dict(st='track', u=float(L['pos'][0]), v=float(L['pos'][1]), half=float((x1 - x0) / 2), misses=int(L['coast']),
                    still=int(L['still_t'] / 0.06), ntg=int(len(L['pts'])), bb=[int(x0), int(y0), int(x1), int(y1)], ms=ms, epi_ms=t_e,
                    ep=ep is not None)
