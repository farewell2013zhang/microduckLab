"""t43b/rel43b.py: design 055 T43b RELATIVE colour-edge motion test (user principle 2026-12-18: a human sees whether a region moves
relative to its surroundings, over time). Online-capable: current frame + past frames only, half-res, ROI only.

Why (T43b task 1, res/res43b.txt, floor43b.txt): on slow frames the robot mostly stands, but the head sways +-1.5 mm (true C) and the
sensor pose has 0.2 deg play; a near object (0.2-0.5 m) then shifts 2-6 px against an ABSOLUTE still prediction (camera rotation +
parallax with a guessed depth bound), so still things look 'moving'. Its own surroundings (floor next to it, neighbouring edges)
share the same camera error and nearly the same parallax.

Evidence (per lock frame):
- Candidate = as t43/emo43: lock mask + the non-edge 4-connected components touching it, dilated 3 px; candidate edges = colour edges
  in it (strongest-channel Sobel > max(4, 0.3 x p90 of the OUTER ROI)). Edge components running mostly outside the zone (lines passing
  by / occluder edges) are surroundings, not candidate.
- Surroundings (ring) = colour edges of the outer ROI (box + max(16 px, 1 x box size) each side) outside the zone dilated 4 px more,
  plus those passing lines. Same threshold, same matcher -> measured the same way.
- Both: 1-D normal-profile matching (5 samples, +-R px) against past frames at lags RLAGS after warping by the sensors' rotation
  (only to centre the search). Ring motion model per lag: normal displacement = n.(d + s (p - c)) (2-D shift + zoom about the box
  centre, ridge on s), IRLS; noise sigma = robust spread of ring piece residuals. Needs >= NR ring pieces with orientation spread
  >= RSP, else that lag has no reference (cannot tell).
- Candidate piece (8x8 tile) relative residual rp = median over its pixels of (delta - ring model); moving if |rp| > max(TM0, 3 sigma)
  + PK |parallax(zmin)|. Growing / shrinking edges move against the ring along their normals -> counted.
- Over time: a piece is a CONSISTENT mover if it moves at >= 2 lags with the same sign. Frame verdict:
  'move'  = consistent-mover weight >= MF of the tested candidate weight and >= NMIN consistent pieces, or (ANYMF > 0) pieces
            moving at any lag weigh >= ANYMF of it (>= NMIN pieces);
  'still' = >= 2 lags with reference incl. one >= SLAG frames, every tested lag moving share < MF/2, >= NS still pieces with
            orientation spread >= CMIN, box not at the border / near;
  else cannot tell (no reference, too few edges, mixed, border/near) - never counted as move or still."""
import math, numpy as np, cv2, sys
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t43')
import emo43

RP = dict(RLAGS=(1, 2, 5, 10, 15), R=6, TM0=0.5, PK=0.0, NR=6, RSP=0.08, MF=0.3, NMIN=3, NS=3, CMIN=0.08, SLAG=10, LAM=50.0,
          NEAR=0.45, AREA=0.25, NLAGC=2, ANYMF=0.0)
# T43b chosen setting (NEW 12 tuning, res/grid_new_v1.txt): parallax allowance 0.5 x |parallax(zmin)|, MF 0.1, NMIN 4, any-lag share 0.35
REL_SET = dict(PK=0.5, MF=0.1, NMIN=4, ANYMF=0.35)


def _spread(w, nx, ny):
    if len(w) == 0: return 0.0
    a = (w * nx ** 2).sum(); b = (w * nx * ny).sum(); d = (w * ny ** 2).sum()
    tr = a + d; det = a * d - b * b; l0 = tr / 2 - math.sqrt(max(tr * tr / 4 - det, 0.0)); return l0 / max(tr, 1e-6)


def _pieces(ya, xa, ga, per):
    """tiles 8x8, <= per strongest pixels each -> (indices into ya/xa, piece id, n pieces, piece weight)"""
    key = ((ya // 8) * 64 + (xa // 8)).astype(np.int64)
    uk, kinv = np.unique(key, return_inverse=True); pw = np.bincount(kinv, ga)
    o = np.lexsort((-ga, kinv)); ks = kinv[o]
    first = np.r_[True, ks[1:] != ks[:-1]]; idx = np.arange(len(ks)); rank = idx - np.maximum.accumulate(np.where(first, idx, 0))
    o = o[rank < per]; return o, kinv[o], len(uk), pw


class RelMotion(emo43.EdgeMotion):
    """EdgeMotion buffer / gradients + the relative test (evidence_rel). nbuf 16 frames covers lag 15."""

    def evidence_rel(self, om, zmin, p=RP):
        gxc, gyc, mag = self._gradients(); W2, H2 = self.W2, self.H2
        m = om if om.shape == (H2, W2) else cv2.resize(om.astype(np.uint8), (W2, H2), interpolation=cv2.INTER_NEAREST)
        m = m > 0; ys, xs = np.nonzero(m)
        if len(xs) == 0: return None
        x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max(); mw, mh = x1 - x0 + 1, y1 - y0 + 1
        out = dict(border=int((x0 <= 1) + (x1 >= W2 - 2) + (y0 <= 1) + (y1 >= H2 - 2)), area=round(float(len(xs)) / (W2 * H2), 4))
        ex_, ey_ = max(10, mw // 2), max(10, mh // 2)
        X0, X1, Y0, Y1 = max(0, x0 - ex_), min(W2, x1 + ex_ + 1), max(0, y0 - ey_), min(H2, y1 + ey_ + 1)
        eo, fo = max(16, mw), max(16, mh)
        U0, U1, V0, V1 = max(0, x0 - eo), min(W2, x1 + eo + 1), max(0, y0 - fo), min(H2, y1 + fo + 1)
        mg = mag[V0:V1, U0:U1]; thr = max(4.0, 0.3 * float(np.percentile(mg[::2, ::2], 90)))
        edge = mg > thr
        # zone inside the inner ROI (as emo43)
        iy0, iy1, ix0, ix1 = Y0 - V0, Y1 - V0, X0 - U0, X1 - U0
        ei = edge[iy0:iy1, ix0:ix1]; mi = m[Y0:Y1, X0:X1]
        nl, lab = cv2.connectedComponents((~ei).astype(np.uint8), connectivity=4)
        touch = np.unique(lab[mi & ~ei]); touch = touch[touch > 0]
        reg = (np.isin(lab, touch) if len(touch) else np.zeros_like(mi)) | mi
        zone = np.zeros(edge.shape, np.uint8); zone[iy0:iy1, ix0:ix1] = cv2.dilate(reg.astype(np.uint8), self.k7)
        zone = zone > 0
        cand = edge & zone
        ne_, el, stt, _c = cv2.connectedComponentsWithStats(edge.astype(np.uint8), connectivity=8)
        cin = np.bincount(el[cand], minlength=ne_); cout = np.bincount(el[edge & ~zone], minlength=ne_)
        diag = np.hypot(stt[:, 2], stt[:, 3]); thin = stt[:, 4] <= 4.0 * diag
        occc = (cout > np.maximum(cin, 15)) & thin; occc[0] = False
        occ = occc[el] & cand; cand = cand & ~occ
        ring = (edge & ~(cv2.dilate(zone.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)) | occ
        out['nc'] = int(cand.sum()); out['nr'] = int(ring.sum())
        if out['nc'] < 15:
            out['lags'] = None; out['why'] = 'nocand'; return out
        ya, xa = np.nonzero(cand); ga = mg[ya, xa]; o, pid, npc, pw = _pieces(ya, xa, ga, 6)
        yy, xx = ya[o] + V0, xa[o] + U0
        yr, xr = np.nonzero(ring)
        if len(yr):
            gr = mg[yr, xr]; orr, rid, nrp, rw = _pieces(yr, xr, gr, 4)
            if nrp > 80:   # cap the ring pieces (cost): keep every k-th piece
                keep = (np.arange(nrp) % int(math.ceil(nrp / 80))) == 0; sel = keep[rid]; orr, rid = orr[sel], rid[sel]
            yr2, xr2 = yr[orr] + V0, xr[orr] + U0
        else:
            rid = np.zeros(0, int); nrp = 0; rw = np.zeros(0); yr2 = xr2 = np.zeros(0, int)
        npo = len(yy); Pi = np.r_[np.c_[xx, yy], np.c_[xr2, yr2]].astype(int)
        Nn = np.c_[gxc[Pi[:, 1], Pi[:, 0]], gyc[Pi[:, 1], Pi[:, 0]]]
        Nn = Nn / np.maximum(np.sqrt((Nn * Nn).sum(1, keepdims=True)), 1e-3)
        P = Pi.astype(np.float64); cc = np.array([(x0 + x1) / 2.0, (y0 + y1) / 2.0])
        R = p['R']; S = emo43.S_PROF
        ts = np.arange(-S, S + 1, dtype=np.float64); tp = np.arange(-S - R, S + R + 1, dtype=np.float64)
        cx = (P[:, 0:1] + Nn[:, 0:1] * ts[None]).astype(np.float32); cy = (P[:, 1:2] + Nn[:, 1:2] * ts[None]).astype(np.float32)
        cp = cv2.remap(self.cur[1], cx, cy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE); cp = cp - cp.mean(1, keepdims=True)
        qx = P[:, 0:1] + Nn[:, 0:1] * tp[None]; qy = P[:, 1:2] + Nn[:, 1:2] * tp[None]
        t, _, Rc, Cc = self.cur; nd = 2 * R + 1; npf = 2 * S + 1; ar = np.arange(len(P))
        nxp = np.bincount(pid, Nn[:npo, 0], minlength=npc); nyp = np.bincount(pid, Nn[:npo, 1], minlength=npc)
        nrm = np.maximum(np.hypot(nxp, nyp), 1e-6); nxp, nyp = nxp / nrm, nyp / nrm
        Nr = Nn[npo:]; Ar = np.c_[Nr, (Nr * (P[npo:] - cc)).sum(1) / 50.0]   # zoom column scaled (s per 50 px)
        rnx = np.bincount(rid, Nr[:, 0], minlength=max(nrp, 1)); rny = np.bincount(rid, Nr[:, 1], minlength=max(nrp, 1))
        rnn = np.maximum(np.hypot(rnx, rny), 1e-6); rnx, rny = rnx / rnn, rny / rnn
        ph = np.c_[P[:npo], np.ones(npo)]
        nb = len(self.buf); lags = []; RPm = []; MVm = []; OKm = []
        for L in p['RLAGS']:
            if nb < L: lags.append(None); continue
            tj, img, Rj, Cj = self.buf[-L]
            if t - tj > 1.4 * L / 15 + 0.05: lags.append(None); continue
            Rcj = Rc.T @ Rj; c = Rc.T @ (Cj - Cc)
            Hinv = self.Kh @ Rcj.T @ self.Khi
            den = Hinv[2, 0] * qx + Hinv[2, 1] * qy + Hinv[2, 2]
            mx = ((Hinv[0, 0] * qx + Hinv[0, 1] * qy + Hinv[0, 2]) / den).astype(np.float32)
            my = ((Hinv[1, 0] * qx + Hinv[1, 1] * qy + Hinv[1, 2]) / den).astype(np.float32)
            pp = cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(-999., -999., -999.))
            valid = pp[:, :, 0].min(1) > -500
            cs1 = np.concatenate([np.zeros((len(P), 1, 3), np.float32), np.cumsum(pp, 1)], 1)
            cs2 = np.concatenate([np.zeros((len(P), 1)), np.cumsum((pp.astype(np.float64) ** 2).sum(2), 1)], 1)
            s1 = cs1[:, npf:] - cs1[:, :-npf]; s2 = cs2[:, npf:] - cs2[:, :-npf]
            cross = np.zeros((len(P), nd))
            for k in range(npf): cross += (pp[:, k:k + nd, :] * cp[:, k:k + 1, :]).sum(2)
            ssd = s2 - (s1 * s1).sum(2) / npf - 2 * cross + (cp * cp).sum((1, 2))[:, None]
            j = ssd.argmin(1); smin = ssd[ar, j]; smed = np.median(ssd, 1)
            jj = np.clip(j, 1, nd - 2); a_ = ssd[ar, jj - 1]; b_ = ssd[ar, jj]; c_ = ssd[ar, jj + 1]
            den2 = a_ - 2 * b_ + c_; sb = np.where(den2 > 1e-6, 0.5 * (a_ - c_) / np.maximum(den2, 1e-6), 0.0)
            delta = (jj - R) + np.clip(sb, -0.5, 0.5)
            good = valid & (smin < 0.5 * smed) & (smed > 1.0) & (j > 0) & (j < nd - 1)
            # ring model
            gr = good[npo:]; ngr = np.bincount(rid, gr.astype(float), minlength=max(nrp, 1)); rok = ngr >= 2
            nrok = int(rok.sum()); rsp = _spread(rw[:len(rok)][rok] if nrp else np.zeros(0), rnx[rok], rny[rok]) if nrok else 0.0
            if nrok < p['NR'] or rsp < p['RSP']:
                lags.append(('noref', nrok, round(rsp, 3))); continue
            dr = delta[npo:][gr]; A = Ar[gr]; wts = np.ones(len(dr)); th = np.zeros(3)
            reg = np.diag([0, 0, p['LAM']])
            for _ in range(4):
                AtA = (A * wts[:, None]).T @ A + reg
                th = np.linalg.solve(AtA, (A * wts[:, None]).T @ dr)
                e = np.abs(dr - A @ th); s0 = max(1.4826 * np.median(e), 0.1); wts = np.minimum(1.0, 1.5 * s0 / np.maximum(e, 1e-6))
            er = np.zeros(len(gr)); er[gr] = dr - A @ th
            rpr = np.bincount(rid, er * gr, minlength=max(nrp, 1)) / np.maximum(ngr, 1)
            sig = max(0.15, float(1.4826 * np.median(np.abs(rpr[rok]))))
            tm = max(p['TM0'], 3.0 * sig)
            # candidate relative residual
            model = Nn[:npo] @ th[:2] + th[2] * (Nn[:npo] * (P[:npo] - cc)).sum(1) / 50.0
            rr = delta[:npo] - model
            gd = good[:npo].astype(float); ng = np.bincount(pid, gd, minlength=npc)
            rp = np.bincount(pid, rr * gd, minlength=npc) / np.maximum(ng, 1); ok = ng >= 2
            if p['PK'] > 0:
                X = (ph @ self.Khi.T) * zmin; qt = (X - c) @ self.Kh.T; okz = qt[:, 2] > 0.05
                q = qt[:, :2] / np.where(okz, qt[:, 2], 1.0)[:, None]; vpar = np.abs(np.where(okz, ((q - P[:npo]) * Nn[:npo]).sum(1), 0.0))
                vp = np.bincount(pid, vpar * gd, minlength=npc) / np.maximum(ng, 1)
            else:
                vp = np.zeros(npc)
            mov = ok & (np.abs(rp) > tm + p['PK'] * vp)
            Wm = float(pw[mov].sum()); Wt = float(pw[ok].sum()); stl = ok & ~mov
            lags.append((round(Wm, 1), round(Wt, 1), int(mov.sum()), int(stl.sum()), round(_spread(pw[stl], nxp[stl], nyp[stl]), 3),
                         round(tm, 3), nrok, round(rsp, 3), round(float(th[0]), 2), round(float(th[1]), 2), round(float(th[2]), 3)))
            RPm.append(np.where(ok, rp, 0.0)); MVm.append(mov); OKm.append(ok)
        out['lags'] = lags
        if len(MVm) >= 2:
            MV = np.array(MVm); SG = np.sign(np.array(RPm))
            cons = np.zeros(npc, bool)
            for a in range(len(MVm)):
                for b in range(a + 1, len(MVm)):
                    cons |= MV[a] & MV[b] & (SG[a] == SG[b])
            okany = np.array(OKm).any(0)
            out['cons'] = (round(float(pw[cons].sum()), 1), round(float(pw[okany].sum()), 1), int(cons.sum()))
            anym = MV.any(0); out['any'] = (round(float(pw[anym].sum()), 1), int(anym.sum()))
            if getattr(self, 'debug', False): self.dbg = dict(yy=yy, xx=xx, pid=pid, cons=cons, okany=okany, yr=yr2, xr=xr2, mv=MV)
        else:
            out['cons'] = None
        return out


def verdict_rel(ev, fd, p=RP):
    """-> ('move' | 'still' | None, reason)"""
    if ev is None: return None, 'nomask'
    why = 'out' if ev.get('border', 0) >= 1 else ('near' if ((fd is not None and fd < p['NEAR']) or ev.get('area', 0) > p['AREA']) else None)
    lags = ev.get('lags')
    if not lags: return None, ev.get('why', 'nocand')
    co = ev.get('cons')
    if co is not None and co[2] >= p['NMIN'] and co[0] >= p['MF'] * max(co[1], 1e-6): return 'move', None
    an = ev.get('any')
    if p.get('ANYMF', 0) > 0 and co is not None and an is not None and an[1] >= p['NMIN'] and an[0] >= p['ANYMF'] * max(co[1], 1e-6):
        return 'move', None
    tested = [(L, x) for L, x in zip(p['RLAGS'], lags) if x is not None and x[0] != 'noref']
    if len(tested) < 2: return None, why or 'noref'
    if why is not None: return None, why
    if not any(L >= p['SLAG'] for L, _ in tested): return None, 'short'
    if any(x[0] >= 0.5 * p['MF'] * max(x[1], 1e-6) for _, x in tested): return None, 'mixed'
    best = max(tested, key=lambda q: q[0])[1]
    if best[3] >= p['NS'] and best[4] >= p['CMIN']: return 'still', None
    return None, 'aper'


NV = 7 + 5 * 6 + 2


def vec(ev, fd, p=RP):
    """fixed-length evidence summary for post-hoc verdict settings: border, area, fd, nc, cons W, cons Wtot, cons n,
    per RLAGS lag (up to 5): state (0 none, 1 noref, 2 tested), Wm, Wt, nm, ns, cs"""
    v = [np.nan] * NV
    if ev is None: return v
    v[0] = ev.get('border', 0); v[1] = ev.get('area', 0); v[2] = np.nan if fd is None else fd; v[3] = ev.get('nc', 0)
    co = ev.get('cons')
    if co is not None: v[4:7] = list(co)
    for k, x in enumerate((ev.get('lags') or [])[:5]):
        b = 7 + 6 * k
        if x is None: v[b] = 0
        elif x[0] == 'noref': v[b] = 1
        else: v[b] = 2; v[b + 1:b + 6] = [x[0], x[1], x[2], x[3], x[4]]
    if ev.get('any') is not None: v[37:39] = list(ev['any'])
    return v
