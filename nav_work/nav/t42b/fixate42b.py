"""t42b/fixate42b.py: design 055 T42b - the T42 ban acts only where the banned spot shows NO colour change.

User rule 2026-12-18: "禁区必须在那个位置没有出现颜色变化才实行，如果有变化得判断是不是运动物体".
Flag BAN42B=K:FR:NMIN:FOOT_M:DMIN (with FIXATE=... as T42; default off). Everything of T42 is unchanged (trigger, fixation
controller, evidence, verdicts, priorities, holds) except the ban:
1. At a rejection the SPOT is stored: the rejected candidate's half-res mask (as carried by the frame homography), the half-res
   colour frame as reference appearance, the accumulated frame homography (reference -> now), and the floor foot point (bottom
   centre of the mask on the floor, when the mask does not touch the image bottom; <= 6 m). Life 3 s (BAN_S) as before.
2. Every frame while a spot is alive (only then: robot cost): the reference is warped to the current frame (box of the spot +
   margin only) and the colour residual d = how far the current colour lies outside the reference's 3x3 min..max range (1 px
   misregistration tolerated), max over RGB. Noise unit = median d on the ring around the spot (box + max(16 px, size) minus the
   spot dilated); a pixel changed if d > max(DMIN, K x noise); spot 'chg' if the changed share in the spot >= FR. Spot not in view,
   < NMIN visible pixels or < 30 % of its first area -> 'unk' (cannot tell).
3. A new lock whose point falls in a spot (current box + 25 %) or whose foot is within FOOT_M of the spot's foot:
   - any hit spot changed (in the last 2 tests) -> judged with the T42 moving-object test: forced candidate (fixation + colour-edge
     evidence, any camera rate): move -> reported, the hit spots are lifted; still -> rejected (dropped, new spot); cannot tell ->
     reported (unknown is not evidence).
   - else any hit spot tested 'same' -> banned as before (hidden + dropped).
   - else (only untestable spots) -> no ban: the normal T42 path (continuation / turn candidate / reported).
The world-direction column ban (+-6 deg) is not used in this mode.
"""
import math, time
import numpy as np, cv2
import sys
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t42')
import fixate42
from fixate42 import yaw_of, wrapd

S2 = np.diag([0.5, 0.5, 1.0]); S2i = np.linalg.inv(S2)
K3 = np.ones((3, 3), np.uint8)


class FixateB(fixate42.Fixate):
    def __init__(self, spec, bspec):
        super().__init__(spec)
        q = [x for x in bspec.split(':') if x != '']
        self.bk = float(q[0]) if len(q) > 0 else 3.0
        self.bfr = float(q[1]) if len(q) > 1 else 0.2
        self.bmin = int(q[2]) if len(q) > 2 else 20
        self.bfoot = float(q[3]) if len(q) > 3 else 0.3
        self.dmin = float(q[4]) if len(q) > 4 else 12.0
        self.spots = []; self.oldbans = []; self.skey = 0; self.C_now = None; self.bz_ms = []; self.spot_log = []
        self.n.update(wasban=0, spots=0, spot_nomask=0, bhit=0, b_same=0, b_chg=0, b_unk=0, lift=0,
                      chg_ok=0, chg_rej=0, chg_unk=0, chg_timeout=0, chg_replaced=0, f_same=0, f_chg=0, f_unk=0)

    # ---------- geometry ----------
    def _foot(self, m_half, Rc, P, pix_dir):
        """floor point under the bottom centre of a half-res mask (None if the mask touches the image bottom / no floor hit / > 6 m)"""
        if m_half is None or self.C_now is None or Rc is None: return None
        ys, xs = np.nonzero(m_half)
        if len(xs) == 0 or ys.max() >= m_half.shape[0] - 2: return None
        u = 2.0 * 0.5 * (xs.min() + xs.max()); v = 2.0 * ys.max()
        d = pix_dir(Rc @ P.T, np.array([u]), np.array([v]))[0]; C = np.asarray(self.C_now, float)
        if d[2] > -1e-3: return None
        s = -C[2] / d[2]; X = C + s * d
        if math.hypot(X[0] - C[0], X[1] - C[1]) > 6.0: return None
        return X[:2].copy()

    # ---------- spots ----------
    def _add_spot(self, t, c, cimg, Rc, P, pix_dir):
        m = c.get('m')
        if m is None or not m.any() or cimg is None: self.n['spot_nomask'] += 1; return
        self.skey += 1; self.n['spots'] += 1
        ref = np.concatenate([cimg, np.full(cimg.shape[:2] + (1,), 255, np.uint8)], -1)
        ys, xs = np.nonzero(m)
        self.spots.append(dict(k=self.skey, t=t, cid=c['key'], m0=m.copy(), a0=int(m.sum()), ref=ref, H=np.eye(3), foot=self._foot(m, Rc, P, pix_dir),
                               box=(int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())), st=[], log=[]))

    def _test(self, s, cimg):
        """-> 'same' | 'chg' | 'unk' (+ updates s['box']: current box of the spot or None)"""
        m = cv2.warpPerspective(s['m0'], s['H'], (180, 320), flags=cv2.INTER_NEAREST)
        n = int(m.sum())
        if n < self.bmin or n < 0.3 * s['a0']: s['box'] = None; return 'unk', None
        ys, xs = np.nonzero(m); x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max()); s['box'] = (x0, y0, x1, y1)
        e = max(16, x1 - x0 + 1, y1 - y0 + 1)
        X0, X1, Y0, Y1 = max(0, x0 - e), min(180, x1 + e + 1), max(0, y0 - e), min(320, y1 + e + 1)
        T = np.array([[1.0, 0, -X0], [0, 1.0, -Y0], [0, 0, 1.0]])
        rw = cv2.warpPerspective(s['ref'], T @ s['H'], (X1 - X0, Y1 - Y0), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
        val = cv2.erode(rw[..., 3], K3) == 255
        rmax = cv2.dilate(rw[..., :3], K3).astype(np.int16); rmin = cv2.erode(rw[..., :3], K3).astype(np.int16)
        cur = cimg[Y0:Y1, X0:X1].astype(np.int16)
        d = np.maximum(np.maximum(cur - rmax, rmin - cur), 0).max(-1)
        mc = m[Y0:Y1, X0:X1]
        reg = (cv2.dilate(mc, K3, iterations=2) > 0) & val
        ring = val & (cv2.dilate(mc, np.ones((9, 9), np.uint8)) == 0)
        nr = int(reg.sum())
        if nr < self.bmin: return 'unk', None
        nu = float(np.median(d[ring])) if ring.sum() >= 30 else 0.0
        thr = max(self.dmin, self.bk * nu)
        sh = float((d[reg] > thr).mean())
        return ('chg' if sh >= self.bfr else 'same'), (round(sh, 3), round(nu, 1), nr)

    def _spots_update(self, t, rgb, Hm):
        for s in self.spots:
            if t - s['t'] >= self.ban_s: self._log_spot(s, 'end')
        self.spots = [s for s in self.spots if t - s['t'] < self.ban_s]
        if not self.spots: return
        t0 = time.perf_counter()
        cimg = cv2.resize(rgb, (180, 320), interpolation=cv2.INTER_AREA)
        Hh = S2 @ np.asarray(Hm, float) @ S2i
        for s in self.spots:
            H = Hh @ s['H']; s['H'] = H / H[2, 2] if abs(H[2, 2]) > 1e-9 else H
            r, x = self._test(s, cimg); s['st'] = (s['st'] + [r])[-2:]; self.n['f_' + r] += 1
            s['log'].append([round(t - s['t'], 2), r, s.get('box')] + (list(x) if x is not None else []))
        self.bz_ms.append((time.perf_counter() - t0) * 1000)

    def _log_spot(self, s, how):
        self.spot_log.append(dict(k=s['k'], cid=s['cid'], t=s['t'], end=how, foot=None if s['foot'] is None else [round(float(x), 2) for x in s['foot']], log=s['log']))

    def _status(self, s):
        if 'chg' in s['st']: return 'chg'
        if s['st'] and s['st'][-1] == 'same': return 'same'
        return 'unk'

    def _hits(self, u, v, om, Rc, P, pix_dir):
        if u is None: return []
        uh, vh = 0.5 * float(u), 0.5 * float(v); f = None; fdone = False; H = []
        for s in self.spots:
            hit = False
            if s.get('box') is not None:
                x0, y0, x1, y1 = s['box']; ex, ey = max(4, 0.25 * (x1 - x0 + 1)), max(4, 0.25 * (y1 - y0 + 1))
                hit = x0 - ex <= uh <= x1 + ex and y0 - ey <= vh <= y1 + ey
            if not hit and s['foot'] is not None:
                if not fdone:
                    fdone = True
                    if om is not None and om.any():
                        f = self._foot(cv2.resize(om.astype(np.uint8), (180, 320), interpolation=cv2.INTER_NEAREST), Rc, P, pix_dir)
                hit = f is not None and float(np.hypot(*(f - s['foot']))) <= self.bfoot
            if hit: H.append(s)
        return H

    # ---------- per frame (copy of Fixate.frame with the spot ban) ----------
    def frame(self, sim_t, gap, rel, track, lock_id, u, v, om, rgb, Hm, Rc, P, pix_dir, trk):
        w = self.rate(rel, sim_t, gap)
        t = sim_t if sim_t is not None else (self.prev_t or 0.0)
        self.trust_now = False
        if self.pre_ok is not None and t - self.pre_ok[0] > 0.4: self.pre_ok = None
        if self.pre_ok is None: self.force_next = None
        self._spots_update(t, rgb, Hm)
        near = lambda a, b, d: a is not None and b is not None and abs(wrapd(a - b)) <= d
        wy = yaw_of(Rc, P, pix_dir, u, v) * 180 / math.pi if (track and Rc is not None and u is not None) else None
        info = None
        if not track:
            self.last_id = None
        elif lock_id != self.last_id:
            self.last_id = lock_id; self.n['births'] += 1
            c = self.cand
            hs = None; force_cand = False
            if self.pre_ok is not None and t - self.pre_ok[0] <= 0.4 and near(wy, self.pre_ok[1], self.CONT_DEG):
                self.verdict[lock_id] = 'ok'; self.trust_now = True; self.n['force_ok'] += 1; self.pre_ok = None
            elif c is not None and near(wy, c['wy'], self.CONT_DEG):
                c['lid'] = lock_id; c['relock'] += 1
            else:
                hs = self._hits(u, v, om, Rc, P, pix_dir)
                sts = [self._status(s) for s in hs]
                bst = None
                if hs:
                    self.n['bhit'] += 1
                    bst = 'chg' if 'chg' in sts else ('same' if 'same' in sts else 'unk'); self.n['b_' + bst] += 1
                if bst == 'same':
                    self.verdict[lock_id] = 'rej'; self.n['banned'] += 1
                    self.recs.append(dict(id=lock_id, t0=t, w0=round(w, 1), wy=wy, res='banned', t1=t, ev=[], spots=[s['k'] for s in hs]))
                elif bst == 'chg':
                    force_cand = True
                elif bst == 'unk':
                    self.recs.append(dict(id=lock_id, t0=t, w0=round(w, 1), wy=wy, res='bpass', t1=t, ev=[], spots=[s['k'] for s in hs]))
                self.oldbans = [x for x in self.oldbans if t - x[0] < self.ban_s]
                if bst != 'same' and any(near(wy, x[1], self.ban_deg) for x in self.oldbans):   # log only: the T42 column ban would have dropped it
                    self.n['wasban'] += 1; self.recs.append(dict(id=lock_id, t0=t, w0=round(w, 1), wy=wy, res='wasban', t1=t, ev=[], bst=bst))
                if bst != 'same':
                    if not force_cand and self.last_rep is not None and t - self.last_rep[0] <= self.CONT_S and near(wy, self.last_rep[1], self.CONT_DEG):
                        self.n['cont'] += 1; self.verdict[lock_id] = 'ok'
                    elif force_cand or self.mode == 'all' or w >= self.hi:
                        if c is not None: self._end(t, 'replaced')
                        self.n['cand'] += 1; self.key += 1
                        self.cand = dict(key=self.key, id=lock_id, lid=lock_id, t0=t, w0=round(w, 1), wy=wy, ev=[], nst=0, relock=0, m=None, b_r0=None, alive_n=0,
                                         src='chg' if force_cand else 'turn', hit=[s['k'] for s in hs] if force_cand else [])
                        self.prev_g = None
                    else:
                        self.verdict[lock_id] = 'ok'
        c = self.cand
        if c is not None:
            alive = track and c['lid'] == lock_id
            if alive:
                c['m'] = cv2.resize(om.astype(np.uint8), (180, 320), interpolation=cv2.INTER_NEAREST) if om is not None else c['m']
                c['wy'] = wy if wy is not None else c['wy']; c['alive_n'] += 1
            elif c['m'] is not None:
                Hh = S2 @ np.asarray(Hm, float) @ S2i
                c['m'] = cv2.warpPerspective(c['m'], Hh, (180, 320), flags=cv2.INTER_NEAREST)
            ev = self._evidence(rgb, Hm, c['m'])
            cimg = None if self.prev_g is None else np.clip(self.prev_g, 0, 255).astype(np.uint8)   # this frame's half-res colour (set by _evidence)
            if w < self.lo:
                c['nst'] += 1; c['ev'].append(None if ev is None else ev | {'w': round(w, 1), 'a': int(alive)})
            n = c['nst']; res = None
            if n >= self.win: res = self._decide(c)
            elif t - c['t0'] >= self.tmax: res = self._decide(c) if n >= 2 else 'timeout'
            if res is None:
                info = {'s': 'fix', 'n': n, 'w': round(w, 1), 'a': int(alive)}
                return False, True, info
            if cimg is None: cimg = cv2.resize(rgb, (180, 320), interpolation=cv2.INTER_AREA)
            self._end(t, res)
            info = {'s': res, 'a': int(alive)}
            if c.get('src') == 'chg':
                if res == 'ok':
                    lift = set(c.get('hit', [])); nb = len(self.spots)
                    for s in self.spots:
                        if s['k'] in lift: self._log_spot(s, 'lift')
                    self.spots = [s for s in self.spots if s['k'] not in lift]; self.n['lift'] += nb - len(self.spots)
            if res == 'rej':
                self._add_spot(t, c, cimg, Rc, P, pix_dir)
                if c['wy'] is not None: self.oldbans.append((t, c['wy']))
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

    def _end(self, t, res):
        c = self.cand
        if c is not None and c.get('src') == 'chg': self.n['chg_' + res] += 1
        super()._end(t, res)
        if c is not None and self.recs: self.recs[-1].update(src=c.get('src', 'turn'), hit=c.get('hit', []))

    def summary(self):
        b = np.array(self.bz_ms) if self.bz_ms else np.zeros(1)
        return dict(n=self.n, recs=self.recs, bz_ms=dict(n=len(self.bz_ms), p50=round(float(np.median(b)), 3), p90=round(float(np.percentile(b, 90)), 3), max=round(float(b.max()), 3)),
                    spots=self.spot_log + [dict(k=s['k'], cid=s['cid'], t=s['t'], end='alive', foot=None if s['foot'] is None else [round(float(x), 2) for x in s['foot']], log=s['log']) for s in self.spots])
