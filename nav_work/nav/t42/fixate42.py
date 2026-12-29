"""t42/fixate42.py: design 055 T42 "stop and look" - active confirmation of new locks (user idea, approved 2026-12-17).

FIXATE=HI:LO:WIN:TMAX:THR[:BAN_S:BAN_DEG:MODE:CMIN:EX]   (default off; e.g. 45:15:4:1.5:0.25:3:6:turn:0.08)
- A new lock id (any route: own net birth, ACQ chain force, SHOLD memory relock) born while the camera turns >= HI deg/s
  (MODE 'turn'; MODE 'all' = every new lock) is a CANDIDATE: not reported (row st 'fixate', live track False) and the
  sidecar sends a fixate request ('fix': [b_r, id], trunk-frame azimuth of the candidate's lock point at render time) to
  vnav-twin (follow.rs FOLLOW_FIXATE=1), which stops the body and holds the head on that world direction.
- Evidence while the camera is still (user 2026-12-17: motion evidence only exists at COLOUR-CHANGE boundaries): every
  frame whose camera turn (sensors' step / dt) is < LO deg/s is tested by _evidence (colour edges of the uniform-colour
  area the blob lies in + texture edges inside; normal displacement after camera compensation, piece by piece). Frame
  verdict: 'move' if the moving share mf >= |THR| (0 -> 0.25) or |expansion| >= 0.02; 'still' if mf < |THR|/2 and the
  edges run in >= 2 directions (cond >= CMIN, aperture); else cannot tell. After WIN still frames: majority move ->
  CONFIRMED; majority still -> REJECTED (THR < 0: log only, confirmed); else cannot tell -> reported ('unk').
- TMAX s after the birth with fewer than WIN still frames: >= 2 still frames -> decide on them; else TIMEOUT -> reported
  (fallback = the baseline behaviour, e.g. when the controller cannot stop: retreat / try / exit).
- Rejected: hidden for its life, the tracker's lock is dropped (trk.force_drop next frame) and its world direction
  (camera pose ray through the lock point, yaw) is banned for BAN_S s: a new lock within BAN_DEG of a ban is rejected at
  once (hidden + dropped, no fixation).
- Priority: a new lock within CONT_S (1.0 s) after a CONFIRMED / reported lock ended and within CONT_DEG (10 deg) of its
  last world direction is a continuation (reported at once, no fixation): following is never interrupted.
- The tracker itself, trust, SHOLD holds and the 3 s stop hold are unchanged; only the output and the drop on reject.
"""
import math, json
import numpy as np, cv2


def yaw_of(Rc, P, pix_dir, u, v):
    d = pix_dir(Rc @ P.T, np.array([float(u)]), np.array([float(v)]))[0]
    return math.atan2(d[1], d[0])


def wrapd(a):
    return (a + 180.0) % 360.0 - 180.0


class Fixate:
    CONT_S = 1.0; CONT_DEG = 10.0

    def __init__(self, spec):
        p = spec.split(':')
        self.hi, self.lo = float(p[0]), float(p[1]); self.win = int(p[2]); self.tmax = float(p[3]); self.thr = float(p[4])
        self.ban_s = float(p[5]) if len(p) > 5 else 3.0; self.ban_deg = float(p[6]) if len(p) > 6 else 6.0
        self.mode = p[7] if len(p) > 7 else 'turn'
        self.mf = abs(self.thr) if self.thr != 0 else 0.25   # moving share of candidate colour edges for a 'move' frame
        self.cmin = float(p[8]) if len(p) > 8 else 0.08      # orientation spread needed for a 'still' frame (aperture)
        self.ex = float(p[9]) if len(p) > 9 else 1.0         # |expansion fit| for 'move' on its own (1.0 = off: noisy on W; expansion already moves the edges)
        self.w = 0.0; self.prev_t = None
        self.last_id = None; self.cand = None; self.verdict = {}   # id -> 'ok' | 'rej'
        self.bans = []        # (sim_t, world yaw deg)
        self.last_rep = None  # (sim_t, world yaw deg) of the last reported frame
        self.drop_next = False
        self.prev_g = None    # half-res grey of the previous frame (kept only while a candidate is pending)
        self.recs = []        # one record per candidate
        self.n = dict(births=0, cand=0, ok=0, rej=0, unk=0, timeout=0, banned=0, cont=0, replaced=0, force=0, force_ok=0)
        self.key = 0; self.pre_ok = None; self.force_next = None; self.trust_now = False

    def rate(self, rel, sim_t, gap):
        if not gap and rel is not None and self.prev_t is not None and sim_t is not None and sim_t > self.prev_t:
            a = float(np.degrees(np.arccos(np.clip((np.trace(rel) - 1) / 2, -1, 1))))
            self.w = a / (sim_t - self.prev_t)
        if sim_t is not None: self.prev_t = sim_t
        return self.w

    def _evidence(self, rgb, Hm, om):
        """Colour-edge motion test (user 2026-12-17: motion evidence exists only at colour-change boundaries, not at the
        net blob outline). Half-res colour (180x320). Edge candidates = colour gradient (strongest RGB channel) above a
        threshold relative to the region's own contrast (0.3 x its 90th percentile, >= 4 grey/px), grouped into pieces
        (connected, >= 5 px). Candidate region = the uniform-colour area(s) the lock mask lies in (non-edge components
        touching the mask inside the ROI = mask box + 50 %) plus the mask; candidate edges = edge pixels within 3 px of it
        (bounding colour edges + texture edges inside). Normal displacement per edge pixel after camera compensation
        (previous frame warped by Hm): s = -dI / |g| (only the component across the edge is measurable). A piece moves if
        its median |s| > tm = max(0.35 px, 2.5 x background noise (median |s| on edges outside the ROI)). Returns dict:
        mf = gradient-weighted share of candidate edge pixels in moving pieces, cond = orientation spread of the candidate
        edges (min eigenvalue of the normal tensor / trace; ~0 = all one direction -> a still verdict is impossible,
        aperture), ne = candidate edge pixels, ex = expansion rate fit (px/px), tm, nb. None = cannot tell."""
        c = cv2.resize(rgb, (180, 320), interpolation=cv2.INTER_AREA).astype(np.float32)
        pc = self.prev_g; self.prev_g = c
        if pc is None or om is None or not om.any(): return None
        S = np.diag([0.5, 0.5, 1.0]); Hh = S @ np.asarray(Hm, float) @ np.linalg.inv(S)
        wp = cv2.warpPerspective(pc, Hh, (180, 320), flags=cv2.INTER_LINEAR, borderValue=(-1.0, -1.0, -1.0))
        val = wp[..., 0] >= 0
        gx = cv2.Sobel(c, cv2.CV_32F, 1, 0, ksize=3) / 8.0; gy = cv2.Sobel(c, cv2.CV_32F, 0, 1, ksize=3) / 8.0
        m2 = gx * gx + gy * gy; ch = m2.argmax(-1)[..., None]
        gxc = np.take_along_axis(gx, ch, -1)[..., 0]; gyc = np.take_along_axis(gy, ch, -1)[..., 0]
        mag = np.sqrt(gxc * gxc + gyc * gyc)
        dI = np.take_along_axis(c - wp, ch, -1)[..., 0]
        m = om.astype(np.uint8) if om.shape == (320, 180) else cv2.resize(om.astype(np.uint8), (180, 320), interpolation=cv2.INTER_NEAREST)
        ys, xs = np.nonzero(m)
        if len(xs) == 0: return None
        x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max(); mw, mh = x1 - x0 + 1, y1 - y0 + 1
        ex_, ey_ = max(10, mw // 2), max(10, mh // 2)
        X0, X1, Y0, Y1 = max(0, x0 - ex_), min(180, x1 + ex_ + 1), max(0, y0 - ey_), min(320, y1 + ey_ + 1)
        roi = np.zeros(m.shape, bool); roi[Y0:Y1, X0:X1] = True
        thr = max(4.0, 0.3 * float(np.percentile(mag[roi], 90)))
        edge = (mag > thr) & val
        lab_n, lab = cv2.connectedComponents((~edge & roi).astype(np.uint8), connectivity=4)
        touch = np.unique(lab[(m > 0) & ~edge & roi]); touch = touch[touch > 0]
        reg = np.isin(lab, touch) | (m > 0)
        cand = edge & roi & (cv2.dilate(reg.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0)
        # edge pieces = candidate edge pixels per 8x8 half-res tile (short pieces: one verdict per piece over its pixels)
        sn = np.clip(-dI / np.maximum(mag, 1e-3), -4.0, 4.0)
        bge = edge & (cv2.dilate(roi.astype(np.uint8), np.ones((21, 21), np.uint8)) == 0)
        nb = int(bge.sum()); sig = float(np.median(np.abs(sn[bge]))) if nb >= 30 else 0.15
        tm = max(0.35, 2.5 * sig)
        ne = 0; wm = 0.0; wt = 0.0; T = np.zeros((2, 2)); A = []; bv = []; ww = []; tiles = []
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        yy, xx = np.nonzero(cand)
        if len(xx) == 0: return None
        key = (yy // 8) * 32 + (xx // 8)
        o = np.argsort(key, kind='stable'); yy, xx, key = yy[o], xx[o], key[o]
        cuts = np.flatnonzero(np.diff(key)) + 1
        for ys_, xs_ in zip(np.split(yy, cuts), np.split(xx, cuts)):
            n = len(xs_)
            if n < 4: continue
            g = mag[ys_, xs_]; s_ = sn[ys_, xs_]; w = float(g.sum()); ne += n; wt += w
            med = float(np.median(np.abs(s_)))
            if med > tm: wm += w
            nx, ny = gxc[ys_, xs_] / np.maximum(g, 1e-3), gyc[ys_, xs_] / np.maximum(g, 1e-3)
            t2 = [float((g * nx * nx).sum()), float((g * nx * ny).sum()), float((g * ny * ny).sum())]
            T += np.array([[t2[0], t2[1]], [t2[1], t2[2]]])
            A.append(np.stack([nx, ny, nx * (xs_ - cx) + ny * (ys_ - cy)], -1)); bv.append(s_); ww.append(g)
            if self.mode == 'probe': tiles.append([n, round(w, 1), round(med, 3)] + [round(v, 1) for v in t2])
        if ne < 15 or wt <= 0: return None
        cond = float(np.linalg.eigvalsh(T)[0] / max(np.trace(T), 1e-6))
        A = np.concatenate(A); bv = np.concatenate(bv); ww = np.concatenate(ww)
        try:
            sol = np.linalg.lstsq(A * ww[:, None], bv * ww, rcond=None)[0]; exr = float(sol[2])
        except Exception:
            exr = 0.0
        r = dict(mf=round(float(wm / wt), 3), cond=round(cond, 3), ne=ne, ex=round(exr, 4), tm=round(tm, 3), nb=nb, sig=round(sig, 3))
        if self.mode == 'probe': r['tiles'] = tiles
        return r

    def frame(self, sim_t, gap, rel, track, lock_id, u, v, om, rgb, Hm, Rc, P, pix_dir, trk):
        """-> (report, fix_req, info). report False hides this frame's lock; fix_req True = a candidate is pending (the
        controller keeps fixating its world direction, also after the tracker lost the lock: the robot looks at the spot).
        Side outputs for the caller: drop_next (force_drop before the next update), force_next (u, v) (set_force a confirmed
        spot whose lock had died), trust_now (mark the reported lock trusted: confirmed by still-camera motion)."""
        w = self.rate(rel, sim_t, gap)
        t = sim_t if sim_t is not None else (self.prev_t or 0.0)
        self.trust_now = False
        if self.pre_ok is not None and t - self.pre_ok[0] > 0.4: self.pre_ok = None
        if self.pre_ok is None: self.force_next = None
        if self.mode == 'probe':   # offline calibration: no gating, the evidence of every tracked still frame logged
            if not track: self.prev_g = None; return False, False, None
            ev = self._evidence(rgb, Hm, om)
            return True, False, ({'ev': ev, 'w': round(w, 1)} if w < self.lo else None)
        self.bans = [b for b in self.bans if t - b[0] < self.ban_s]
        near = lambda a, b, d: a is not None and b is not None and abs(wrapd(a - b)) <= d
        wy = yaw_of(Rc, P, pix_dir, u, v) * 180 / math.pi if (track and Rc is not None and u is not None) else None
        info = None
        if not track:
            self.last_id = None
        elif lock_id != self.last_id:
            self.last_id = lock_id; self.n['births'] += 1
            c = self.cand
            if self.pre_ok is not None and t - self.pre_ok[0] <= 0.4 and near(wy, self.pre_ok[1], self.CONT_DEG):
                self.verdict[lock_id] = 'ok'; self.trust_now = True; self.n['force_ok'] += 1; self.pre_ok = None
            elif c is not None and near(wy, c['wy'], self.CONT_DEG):
                c['lid'] = lock_id; c['relock'] += 1
            elif any(near(wy, b[1], self.ban_deg) for b in self.bans):
                self.verdict[lock_id] = 'rej'; self.n['banned'] += 1
                self.recs.append(dict(id=lock_id, t0=t, w0=round(w, 1), wy=wy, res='banned', t1=t, ev=[]))
            elif self.last_rep is not None and t - self.last_rep[0] <= self.CONT_S and near(wy, self.last_rep[1], self.CONT_DEG):
                self.n['cont'] += 1; self.verdict[lock_id] = 'ok'
            elif self.mode == 'all' or w >= self.hi:
                if c is not None: self._end(t, 'replaced')
                self.n['cand'] += 1; self.key += 1
                self.cand = dict(key=self.key, id=lock_id, lid=lock_id, t0=t, w0=round(w, 1), wy=wy, ev=[], nst=0, relock=0, m=None, b_r0=None, alive_n=0)
                self.prev_g = None
            else:
                self.verdict[lock_id] = 'ok'
        c = self.cand
        if c is not None:
            alive = track and c['lid'] == lock_id
            if alive:
                c['m'] = cv2.resize(om.astype(np.uint8), (180, 320), interpolation=cv2.INTER_NEAREST) if om is not None else c['m']
                c['wy'] = wy if wy is not None else c['wy']; c['alive_n'] += 1
            elif c['m'] is not None:   # the spot carried by the camera motion (pure rotation + floor homography)
                S = np.diag([0.5, 0.5, 1.0]); Hh = S @ np.asarray(Hm, float) @ np.linalg.inv(S)
                c['m'] = cv2.warpPerspective(c['m'], Hh, (180, 320), flags=cv2.INTER_NEAREST)
            ev = self._evidence(rgb, Hm, c['m'])
            if w < self.lo:
                c['nst'] += 1; c['ev'].append(None if ev is None else ev | {'w': round(w, 1), 'a': int(alive)})
            n = c['nst']; res = None
            if n >= self.win: res = self._decide(c)
            elif t - c['t0'] >= self.tmax: res = self._decide(c) if n >= 2 else 'timeout'
            if res is None:
                info = {'s': 'fix', 'n': n, 'w': round(w, 1), 'a': int(alive)}
                if alive: return False, True, info
                return False, True, info
            self._end(t, res)
            info = {'s': res, 'a': int(alive)}
            if res == 'rej' and c['wy'] is not None: self.bans.append((t, c['wy']))
            if alive:
                self.verdict[lock_id] = 'rej' if res == 'rej' else 'ok'
                if res == 'ok': self.trust_now = True
            elif res == 'ok' and c['m'] is not None and c['m'].any():
                ys, xs = np.nonzero(c['m']); self.force_next = (2.0 * float(xs.mean()), 2.0 * float(ys.mean()))
                self.pre_ok = (t, c['wy']); self.n['force'] += 1
        if not track: return False, False, info
        if self.verdict.get(lock_id) == 'rej':
            self.drop_next = True
            return False, False, info or {'s': 'hid'}
        if wy is not None: self.last_rep = (t, wy)
        return True, False, info

    def _verdict(self, e):
        """one still frame: 'move' (moving colour edges), 'still' (edges in >= 2 directions, none moving), None = cannot tell"""
        if e is None: return None
        if e['mf'] >= self.mf or abs(e['ex']) >= self.ex: return 'move'
        if e['mf'] < 0.5 * self.mf and e['cond'] >= self.cmin: return 'still'
        return None

    def _decide(self, c):
        """majority of the still frames: moving -> ok; still -> rej (only with THR >= 0; THR < 0 = log only, confirm all);
        otherwise cannot tell -> 'unk' (reported as the baseline: cannot-tell is never evidence against)"""
        v = [self._verdict(e) for e in c['ev']]; n = len(v)
        nm, ns = v.count('move'), v.count('still'); c['score'] = [nm, ns, n]
        if nm * 2 >= n and nm > 0: return 'ok'
        if ns * 2 > n: return 'rej' if self.thr >= 0 else 'ok'
        return 'unk'

    def _end(self, t, res):
        c = self.cand; self.cand = None; self.prev_g = None
        self.n[res] += 1
        c['res'] = res; c['t1'] = t
        self.recs.append({k: c[k] for k in ('key', 'id', 'lid', 't0', 't1', 'w0', 'wy', 'res', 'ev', 'relock', 'alive_n') if k in c} | ({'score': c['score']} if 'score' in c else {}))

    def summary(self):
        return dict(n=self.n, recs=self.recs)
