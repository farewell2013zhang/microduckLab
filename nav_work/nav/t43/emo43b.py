"""t43/emo43b.py (T43b diagnosis copy, 2026-12-18): EMO_LOCAL=R -> background edges only in a ring around the ROI (ROI box grown by
R x its size, >= 30 half-res px) at 8x8 tiles, and the camera-compensation correction is a local AFFINE fit (6 params) instead of one
global 2-D shift. EMO_LOCAL unset = identical to emo43.

Original: t43/emo43.py: design 055 T43 colour-edge motion evidence for locks (user rules 2026-12-17).

Own module (T42's fixate42._evidence is one-frame normal flow inside t42/; it was not shared, so T43 builds its own multi-frame test
here; region selection follows the same idea: uniform-colour area(s) the lock mask lies in + their bounding colour edges + texture edges).

Evidence (online: only the current frame and PAST frames):
- Half-res colour (180 x 320). Colour edges = strongest-channel Sobel magnitude > max(4, 0.3 x p90 inside the ROI) (ROI = lock mask box
  + 50 %, >= 10 px). Candidate zone = lock mask + the non-edge 4-connected components touching it (the uniform-colour area(s) it lies in),
  dilated 3 px; candidate edges = edge pixels in the zone (bounding colour edges + texture edges inside). Never the mask outline itself.
- Pieces = candidate edge pixels per 8 x 8 tile (<= 6 strongest pixels sampled). Edge pixels whose 8-connected edge component runs mostly
  OUTSIDE the candidate zone (a line passing by / an occluder's edge, T-junction) are flagged 'occ' and never vote.
- Test against past frames at lags LAGS (2, 5, 10, 15 frames ~ 0.13 / 0.33 / 0.67 / 1 s) by EDGE MATCHING along the edge normal (1-D
  profile search, +-R px, only the normal component is measurable = aperture): delta = where the edge was in the past frame warped by the
  measured camera rotation (sensors' step, integrated). Still hypothesis = translation parallax only: delta inside the interval spanned by
  depths [Zmin, inf) along the epipolar direction (Zmin = 0.7 x the depth of the lock's floor contact, >= 0.25 m; 0.5 m without a contact).
  Residual r = distance of (delta - n.d) from that interval, d = global 2-D correction fitted on background edges (outside the ROI), noise
  sigma from the same background residuals; a piece moves if |median r| > tm = max(TM0, 3 sigma). A piece whose interval is wider than
  max(2, 3 tm) cannot testify 'still' (parallax-wide) but can still show motion. Growing / shrinking edges move along their normals -> counted.
- Per lag: weights of moving / still / wide / occ pieces, counts, orientation spread of the still pieces (aperture), noise.

EMO=log (log only; EMOLOG=path.npz) | EMO=MODE:WIN:T:BAN_S:BAN_DEG[:...]  (gating; see t43/README.md, set after the measurement)."""
import math, os
import numpy as np, cv2
from collections import deque

LAGS = (2, 5, 10, 15)
W2, H2 = 180, 320
S_PROF = 2      # current profile half length (5 samples)
R_SRCH = 6      # search range along the normal (half-res px)
TM0 = 0.5


def _rot_deg(rel):
    return math.degrees(math.acos(max(-1.0, min(1.0, (float(np.trace(rel)) - 1) / 2))))


class EdgeMotion:
    """per-frame colour-edge motion evidence for the lock region; frame buffer of past half-res frames and integrated poses"""

    def __init__(self, K, nbuf=16):
        self.K = np.asarray(K, float); S = np.diag([0.5, 0.5, 1.0]); self.Kh = S @ self.K; self.Khi = np.linalg.inv(self.Kh)
        self.buf = deque(maxlen=nbuf)   # (t, img half-res float32, R, C)
        self.R = np.eye(3); self.C = np.zeros(3); self.prev_t = None; self.w = 0.0
        self.k3 = np.ones((3, 3), np.uint8); self.k7 = np.ones((7, 7), np.uint8); self.k21 = np.ones((21, 21), np.uint8)
        self.ms = []

    def push(self, rgb, sim_t, gap, rel, stp):
        """every frame (tracking or not): integrate the sensors' step, keep the half-res frame"""
        t = float(sim_t) if sim_t is not None else ((self.prev_t or 0.0) + 1 / 15)
        if gap or rel is None:
            self.buf.clear(); self.w = 0.0
        else:
            rel = np.asarray(rel, float); self.R = self.R @ rel.T; self.C = self.C - self.R @ np.asarray(stp, float)
            if self.prev_t is not None and t > self.prev_t: self.w = _rot_deg(rel) / (t - self.prev_t)
        self.prev_t = t
        self.H2, self.W2 = rgb.shape[0] // 2, rgb.shape[1] // 2
        img = cv2.resize(rgb, (self.W2, self.H2), interpolation=cv2.INTER_AREA).astype(np.float32)
        self.cur = (t, img, self.R.copy(), self.C.copy())
        self._grad = None

    def commit(self):
        self.buf.append(self.cur)

    def _gradients(self):
        """colour gradient (strongest channel) of the whole half-res frame, computed once per frame; uint8-free float path kept small"""
        if self._grad is None:
            c = self.cur[1]
            gx = cv2.Sobel(c, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(c, cv2.CV_32F, 0, 1, ksize=3)
            m2 = gx * gx + gy * gy
            a01 = m2[..., 1] > m2[..., 0]; b = np.where(a01, 1, 0); mb = np.where(a01, m2[..., 1], m2[..., 0]); a2 = m2[..., 2] > mb
            gxc = np.where(a2, gx[..., 2], np.where(a01, gx[..., 1], gx[..., 0])) * 0.125
            gyc = np.where(a2, gy[..., 2], np.where(a01, gy[..., 1], gy[..., 0])) * 0.125
            self._grad = (gxc, gyc, np.sqrt(np.maximum(mb, m2[..., 2])) * 0.125)
        return self._grad

    def foot_depth(self, u, vb, normal, height):
        d = np.array([(u - self.K[0, 2]) / self.K[0, 0], (vb - self.K[1, 2]) / self.K[1, 1], 1.0])
        nd = float(d @ np.asarray(normal, float))
        if nd <= 1e-3: return None
        z = float(height) / nd
        return z if z < 8.0 else None

    def evidence(self, om, zmin):
        """om: lock mask (any size, bool); zmin: m. -> dict or None (no mask). Per lag tuple (LOGF)."""
        gxc, gyc, mag = self._gradients(); W2, H2 = self.W2, self.H2
        m = om if om.shape == (H2, W2) else cv2.resize(om.astype(np.uint8), (W2, H2), interpolation=cv2.INTER_NEAREST)
        m = m > 0
        ys, xs = np.nonzero(m)
        if len(xs) == 0: return None
        x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max(); mw, mh = x1 - x0 + 1, y1 - y0 + 1
        ex_, ey_ = max(10, mw // 2), max(10, mh // 2)
        X0, X1, Y0, Y1 = max(0, x0 - ex_), min(W2, x1 + ex_ + 1), max(0, y0 - ey_), min(H2, y1 + ey_ + 1)
        out = dict(bx=[int(x0), int(y0), int(x1), int(y1)], border=int((x0 <= 1) + (x1 >= W2 - 2) + (y0 <= 1) + (y1 >= H2 - 2)),
                   area=round(float(len(xs)) / (W2 * H2), 4))
        sub = (slice(Y0, Y1), slice(X0, X1)); mg = mag[sub]; ms = m[sub]
        thr = max(4.0, 0.3 * float(np.percentile(mg[::2, ::2], 90)))
        edge = mg > thr
        nl, lab = cv2.connectedComponents((~edge).astype(np.uint8), connectivity=4)
        touch = np.unique(lab[ms & ~edge]); touch = touch[touch > 0]
        reg = (np.isin(lab, touch) if len(touch) else np.zeros_like(ms)) | ms
        zone = cv2.dilate(reg.astype(np.uint8), self.k7) > 0
        cand = edge & zone
        out['reg'] = round(float(reg.sum()) / max(1, ms.sum()), 2)
        nc = int(cand.sum()); out['ne'] = nc
        if nc < 15:
            out['lags'] = None; return out
        # occluder / passing-line flag: a THIN (line-like) edge component that runs mostly outside the zone
        ne_, el, stt, _cen = cv2.connectedComponentsWithStats(edge.astype(np.uint8), connectivity=8)
        cin = np.bincount(el[cand], minlength=ne_); cout = np.bincount(el[edge & ~zone], minlength=ne_)
        diag = np.hypot(stt[:, 2], stt[:, 3]); thin = stt[:, 4] <= 4.0 * diag
        occc = (cout > np.maximum(cin, 15)) & thin; occc[0] = False
        occ = occc[el] & cand
        out['nocc'] = int(occ.sum())
        ya, xa = np.nonzero(cand); oca = occ[ya, xa]; ya = ya + Y0; xa = xa + X0
        ga = mag[ya, xa]
        keya = (((ya // 8) * 64 + (xa // 8)) * 2 + oca).astype(np.int64)
        uk, kinv = np.unique(keya, return_inverse=True); pw = np.bincount(kinv, ga); npc = len(uk)
        # <= 6 strongest pixels per piece
        o = np.lexsort((-ga, kinv)); ks = kinv[o]
        first = np.r_[True, ks[1:] != ks[:-1]]; idx = np.arange(len(ks)); rank = idx - np.maximum.accumulate(np.where(first, idx, 0))
        o = o[rank < 6]; yy, xx, pid = ya[o], xa[o], kinv[o]
        pocc = (uk % 2) == 1
        # background pixels: strongest edge per 16x16 tile outside the dilated ROI, <= 160
        roi = np.zeros((H2, W2), np.uint8); roi[Y0:Y1, X0:X1] = 1
        far = cv2.dilate(roi, self.k21) == 0
        thrb = max(4.0, 0.3 * float(np.percentile(mag[::4, ::4], 90)))
        LOC = float(os.environ.get('EMO_LOCAL', '0')); TS = 16
        if LOC > 0:
            gx_ = max(30, int(LOC * (X1 - X0))); gy_ = max(30, int(LOC * (Y1 - Y0)))
            ring = np.zeros((H2, W2), bool); ring[max(0, Y0 - gy_):Y1 + gy_, max(0, X0 - gx_):X1 + gx_] = True
            far = far & ring; TS = 8
        by, bx = np.nonzero((mag > thrb) & far)
        if len(by):
            gb = mag[by, bx]; kb = (by // TS) * 64 + (bx // TS); o = np.lexsort((-gb, kb)); by, bx, kb = by[o], bx[o], kb[o]
            f = np.r_[True, kb[1:] != kb[:-1]]; by, bx = by[f], bx[f]
            if len(by) > 100:
                s = np.linspace(0, len(by) - 1, 100).astype(int); by, bx = by[s], bx[s]
        npo = len(yy); Pi = np.r_[np.c_[xx, yy], np.c_[bx, by]]
        Nn = np.c_[gxc[Pi[:, 1], Pi[:, 0]], gyc[Pi[:, 1], Pi[:, 0]]]
        Nn = Nn / np.maximum(np.sqrt((Nn * Nn).sum(1, keepdims=True)), 1e-3)
        P = Pi.astype(np.float64)
        ts = np.arange(-S_PROF, S_PROF + 1, dtype=np.float64); tp = np.arange(-S_PROF - R_SRCH, S_PROF + R_SRCH + 1, dtype=np.float64)
        cx = (P[:, 0:1] + Nn[:, 0:1] * ts[None]).astype(np.float32); cy = (P[:, 1:2] + Nn[:, 1:2] * ts[None]).astype(np.float32)
        cp = cv2.remap(self.cur[1], cx, cy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)   # (N, 5, 3)
        cp = cp - cp.mean(1, keepdims=True)
        ph = np.c_[P, np.ones(len(P))]
        qx = P[:, 0:1] + Nn[:, 0:1] * tp[None]; qy = P[:, 1:2] + Nn[:, 1:2] * tp[None]
        t, _, Rc, Cc = self.cur
        nd = 2 * R_SRCH + 1; npf = 2 * S_PROF + 1; ar = np.arange(len(P))
        # per-piece accumulators
        cntp = np.bincount(pid, minlength=npc).astype(float)
        nxp = np.bincount(pid, Nn[:npo, 0], minlength=npc); nyp = np.bincount(pid, Nn[:npo, 1], minlength=npc)
        nrm = np.maximum(np.hypot(nxp, nyp), 1e-6); nxp, nyp = nxp / nrm, nyp / nrm
        lags = []; nb = len(self.buf)
        if getattr(self, 'debug', False): self.dbg = []; self.dpix = (ya, xa, kinv)
        for L in LAGS:
            if nb < L: lags.append(None); continue
            tj, img, Rj, Cj = self.buf[-L]
            if t - tj > 1.4 * L / 15 + 0.05: lags.append(None); continue
            Rcj = Rc.T @ Rj; c = Rc.T @ (Cj - Cc)
            Hinv = self.Kh @ Rcj.T @ self.Khi            # current pixel -> past pixel (measured rotation)
            den = Hinv[2, 0] * qx + Hinv[2, 1] * qy + Hinv[2, 2]
            mx = ((Hinv[0, 0] * qx + Hinv[0, 1] * qy + Hinv[0, 2]) / den).astype(np.float32)
            my = ((Hinv[1, 0] * qx + Hinv[1, 1] * qy + Hinv[1, 2]) / den).astype(np.float32)
            pp = cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(-999., -999., -999.))  # (N, 17, 3)
            valid = pp[:, :, 0].min(1) > -500
            # SSD of mean-removed 5-sample profiles at each shift (cumulative sums over the past profile)
            cs1 = np.concatenate([np.zeros((len(P), 1, 3), np.float32), np.cumsum(pp, 1)], 1)
            cs2 = np.concatenate([np.zeros((len(P), 1)), np.cumsum((pp.astype(np.float64) ** 2).sum(2), 1)], 1)
            s1 = cs1[:, npf:] - cs1[:, :-npf]                         # (N, nd, 3) window sums
            s2 = cs2[:, npf:] - cs2[:, :-npf]                         # (N, nd)
            cross = np.zeros((len(P), nd))
            for k in range(npf): cross += (pp[:, k:k + nd, :] * cp[:, k:k + 1, :]).sum(2)
            ssd = s2 - (s1 * s1).sum(2) / npf - 2 * cross + (cp * cp).sum((1, 2))[:, None]
            j = ssd.argmin(1); smin = ssd[ar, j]; smed = np.median(ssd, 1)
            jj = np.clip(j, 1, nd - 2); a_ = ssd[ar, jj - 1]; b_ = ssd[ar, jj]; c_ = ssd[ar, jj + 1]
            den2 = a_ - 2 * b_ + c_; sb = np.where(den2 > 1e-6, 0.5 * (a_ - c_) / np.maximum(den2, 1e-6), 0.0)
            delta = (jj - R_SRCH) + np.clip(sb, -0.5, 0.5)
            good = valid & (smin < 0.5 * smed) & (smed > 1.0)
            # parallax interval of a still point (depth Zmin .. inf), along the normal
            X = (ph @ self.Khi.T) * zmin; qt = (X - c) @ self.Kh.T
            okz = qt[:, 2] > 0.05
            q = qt[:, :2] / np.where(okz, qt[:, 2], 1.0)[:, None]
            vpar = np.where(okz, ((q - P) * Nn).sum(1), 1e3)
            lo = np.minimum(0, vpar); hi = np.maximum(0, vpar)
            bg = np.arange(npo, len(P))[good[npo:]]
            dcor = np.zeros(2); sig = 0.3; nbg = len(bg)
            AFF = float(os.environ.get('EMO_LOCAL', '0')) > 0 and nbg >= 30
            if AFF:
                pc = P[bg].mean(0); sc = max(float(np.abs(P[bg] - pc).max()), 1.0)
                def _des(ii):
                    dx = (P[ii] - pc) / sc; n_ = Nn[ii]
                    return np.c_[n_, n_[:, 0:1] * dx, n_[:, 1:2] * dx]
            if nbg >= 20:
                rb = delta[bg] - np.clip(delta[bg], lo[bg], hi[bg]); A = _des(bg) if AFF else Nn[bg]; wts = np.ones(nbg)
                for _ in range(3):
                    AtA = (A * wts[:, None]).T @ A
                    if np.linalg.cond(AtA) > 1e4: dcor = np.zeros(A.shape[1]); break
                    dcor = np.linalg.solve(AtA, (A * wts[:, None]).T @ rb)
                    e = np.abs(rb - A @ dcor); s0 = max(1.4826 * np.median(e), 0.1); wts = np.minimum(1.0, 1.5 * s0 / np.maximum(e, 1e-6))
                dd = delta[bg] - A @ dcor; sig = float(1.4826 * np.median(np.abs(dd - np.clip(dd, lo[bg], hi[bg]))))
            tm = max(TM0, 3.0 * sig)
            dl = delta[:npo] - ((_des(np.arange(npo)) @ dcor) if (AFF and len(dcor) == 6) else (Nn[:npo] @ dcor[:2])); r = dl - np.clip(dl, lo[:npo], hi[:npo]); wid = (hi - lo)[:npo]
            gd = good[:npo].astype(float)
            ng = np.bincount(pid, gd, minlength=npc)
            rp = np.bincount(pid, r * gd, minlength=npc) / np.maximum(ng, 1); wp_ = np.bincount(pid, wid * gd, minlength=npc) / np.maximum(ng, 1)
            ok = ng >= 2; mov = ok & (np.abs(rp) > tm); wmax = max(2.0, 3.0 * tm)
            no = ok & ~pocc
            stl = no & ~mov & (wp_ <= wmax); wide = no & ~mov & (wp_ > wmax)
            Wm = float(pw[no & mov].sum()); Ws = float(pw[stl].sum()); Wwide = float(pw[wide].sum())
            Wom = float(pw[ok & pocc & mov].sum()); Wos = float(pw[ok & pocc & ~mov].sum())
            def spread(sel):
                if not sel.any(): return 0.0
                w = pw[sel]; a = (w * nxp[sel] ** 2).sum(); b = (w * nxp[sel] * nyp[sel]).sum(); d = (w * nyp[sel] ** 2).sum()
                tr = a + d; det = a * d - b * b; l0 = tr / 2 - math.sqrt(max(tr * tr / 4 - det, 0.0))
                return l0 / max(tr, 1e-6)
            if getattr(self, 'debug', False): self.dbg.append(dict(L=L, ok=ok, mov=mov, stl=stl, wide=wide, pocc=pocc, rp=rp, tm=tm))
            lags.append((round(Wm, 1), round(Ws, 1), round(Wwide, 1), round(Wom, 1), round(Wos, 1), int((no & mov).sum()), int(stl.sum()),
                         round(spread(stl), 3), round(spread(no), 3), round(tm, 3), nbg, int(gd.sum()), round(float(np.median(wid[gd > 0])) if gd.any() else -1, 2)))
        out['lags'] = lags
        return out


LOGF = ('Wm', 'Ws', 'Wwide', 'Wom', 'Wos', 'nm', 'ns', 'cs', 'ca', 'tm', 'nbg', 'ngood', 'wid')


class EMO:
    """tracker hook. EMO=log: evidence logged for every tracked frame (rows unchanged). Gating modes: see gate()."""

    def __init__(self, spec, K, tag=''):
        self.spec = spec; self.tag = tag; self.em = EdgeMotion(K)
        p = spec.split(':'); self.mode = p[0]
        self.log = os.environ.get('EMOLOG'); self.L = []
        self.last_id = None; self.age = 0; self.ms = []
        self.gate = None
        if self.mode != 'log':
            import gate43; self.gate = gate43.Gate(spec, self)
        self.drop_next = False
        self.maskd = {} if os.environ.get('EMOMASK') else None

    def frame(self, i, sim_t, gap, rel, stp, normal, height, rgb, track, lock_id, om, bb, u, v, Rc=None):
        """-> report (bool). Call after the tracker update; sets self.drop_next when the tracker must drop its lock next frame."""
        import time
        t0 = time.perf_counter()
        self.em.push(rgb, sim_t, gap, rel, stp)
        ev = None; zmin = None; fd = None
        if track:
            if lock_id != self.last_id: self.last_id = lock_id; self.age = 0
            else: self.age += 1
            if om is not None and bb is not None and (self.gate is None or self.gate.need(lock_id)):
                fd = self.em.foot_depth(0.5 * (bb[0] + bb[2]), bb[3], normal, height) if bb[3] < rgb.shape[0] - 2 else None
                zmin = max(0.25, 0.7 * fd) if fd is not None else 0.5
                ev = self.em.evidence(om, zmin)
                if self.maskd is not None: self.maskd[i] = np.packbits(cv2.resize(om.astype(np.uint8), (self.em.W2, self.em.H2), interpolation=cv2.INTER_NEAREST) > 0)
        else:
            self.last_id = None
        rep = True
        if self.gate is not None:
            rep = self.gate.frame(i, self.em.prev_t, track, lock_id, self.age, ev, fd, self.em.w, u, v, bb, normal, height, Rc)
        self.em.commit()
        dt = (time.perf_counter() - t0) * 1000
        if track: self.ms.append(dt)
        if self.log is not None and track:
            self.L.append(dict(i=i, id=lock_id, age=self.age, w=round(self.em.w, 1), fd=None if fd is None else round(fd, 2), ev=ev, ms=round(dt, 2), rep=rep))
        return rep

    def close(self):
        if self.maskd: np.savez_compressed(os.environ['EMOMASK'], i=np.array(sorted(self.maskd)), m=np.stack([self.maskd[k] for k in sorted(self.maskd)]))
        if self.log is not None:
            import json
            with open(self.log, 'w') as f:
                for r in self.L: f.write(json.dumps(r) + '\n')
        ms = np.array(self.ms) if self.ms else np.zeros(1)
        s = dict(ms_mean=round(float(ms.mean()), 2), ms_p95=round(float(np.percentile(ms, 95)), 2), n=len(self.ms))
        if self.gate is not None: s.update(self.gate.stats())
        return s
