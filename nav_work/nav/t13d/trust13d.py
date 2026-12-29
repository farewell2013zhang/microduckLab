"""t13d/trust13d.py: T13a module + T13d fixes (SHW world-still hold, TRX trust interior evidence); flags default off.
t13a/trust13.py: design 055 T13a non-training detection fixes, Python reference (all flags default off).

TRUST=ev:TE:NS:KMAX:BAN[:G]   lock trust (precision)
  A new lock (tracking starts, or the lock path changes: switch / coast / mem relock) starts UNTRUSTED. Each net frame
  its blob (net mask after the gates AND the tracker's object mask, at net resolution) gives motion evidence
  e = mean epi score (vpy.epi_score: how strongly its pixels break the static-scene epipolar geometry; a static thing on
  or above the floor stays ~0 however the camera moves, an independently moving thing does not). A frame with e >= TE is
  'strong'; a net frame without a measured blob is unknown (counted neither way). After NS strong frames the lock is
  TRUSTED for the rest of its life. While untrusted:
    - the appearance model does not learn, so it cannot protect a lock that never showed motion (§44 next step 1);
    - at its KMAX-th net frame still untrusted it is dropped ('untrusted') and its region (carried by the camera) is
      banned for BAN frames: a net blob lying >= 50% inside cannot start a lock or be switched to (vcore set_gate),
      unless the blob itself shows e >= G * TE now (default G = 2).
ACQ=gap:GAP:RP[:TE:NS]        gap-tolerant candidate chain (recall)
  The net misses the target on many net frames, so the tracker's candidate chain (hits >= 3 consecutive net frames,
  travel >= 8 px) keeps restarting (T13a: 56% of the visible-moving-untracked net frames have a target blob, almost all
  with hits 1-2). Here blobs are chained in Python across up to GAP missed net frames (position carried by the camera
  step + the chain's own velocity, reach RP + sqrt(area/pi)); a chain with >= 3 hits and >= 8 px camera-compensated
  travel, seen now, is offered to the tracker (vcore set_force) when no blob passes its own steady test. Such locks are
  ordinary new locks: with TRUST they must earn trust like any other. With TE, NS: a chain is offered only after NS of
  its net frames had epi mean >= TE on its blob (multi-frame motion evidence before the lock; the tracker's own
  acquire is unchanged, so this cannot starve the locks it makes today).
SHOLD=mem:LIFE[:SMIN[:VH[:HS]]]  remembered target (stopped target hold + re-acquire)
  While a lock is trusted its object mask and (if learned) the appearance LLR table are remembered. When the lock ends
  (stopped > 3 s, lost, ...) the memory is kept LIFE frames, its mask carried by the camera. On a net frame with nothing
  locked, a blob overlapping the dilated memory and not against its appearance (mean LLR >= SMIN, default 0; no table
  = cannot tell = allowed) is locked at once (set_force, path 'mem@'); with TRUST it starts trusted if its LLR >= the
  APP TAU (it looks like the remembered target), else untrusted.
  VH = 1: stopped-target hold. A stopped target gives the motion net nothing, and the tracker's own corner points often
  fail on its plain faces, so it is dropped 'net_lost' long before the 3 s stop rule (T13a base: 39 of 68 stops from a
  correct lock). When a trusted lock is dropped 'net_lost' while it was slow (|vel| <= 3 px/frame), the output keeps
  the lock at its remembered mask carried by the camera (predicted position; the target is taken to be still) until
  45 - still_frames frames are used up (the 3 s rule), the carried mask leaves the picture, its pixels stop looking like
  the target on a net frame (mean LLR < HS, default SMIN; no table = cannot tell = keep), or the tracker locks something (a blob on
  the memory is locked at once, see above: re-acquire when it moves again).
"""
import math
import numpy as np
import cv2
import app_g
import vpy   # the caller has put its vpy build on sys.path; image primitives = vcore's (so Rust gives the same numbers)

MINPX = 3
ER_MIN = 12
STEADY_HITS = 3; STEADY_TRAVEL = 8.0; STILL_PX = 1.0; REACH_PX = 22.0


def warp(m, H):
    return vpy.warp_nearest(np.ascontiguousarray(m, np.uint8), np.ascontiguousarray(H, np.float64), m.shape[1], m.shape[0])


def dil(m, k):
    return vpy.morph(np.ascontiguousarray(m, np.uint8), k, True)


def mean32(a):
    """numpy's float32 mean (pairwise sum in float32, / n), as a Python float"""
    return float(a.mean())


def app_score(L, rgb, sel_even):
    """mean LLR of the even-grid pixels in sel_even, summed over the bin counts in bin order (as appear.rs score_counts)"""
    cnt = np.bincount(app_g.bins(rgb)[sel_even], minlength=app_g.NB)
    n = int(cnt.sum()); s = 0.0
    for b in np.nonzero(cnt)[0]:
        s += float(cnt[b]) * float(L[b])
    return s / n


def car(h, x, y):
    w = h[2, 0] * x + h[2, 1] * y + h[2, 2]
    return (h[0, 0] * x + h[0, 1] * y + h[0, 2]) / w, (h[1, 0] * x + h[1, 1] * y + h[1, 2]) / w


# ---------------------------------------------------------------- T13d helpers (integer / explicit-order float: Rust gives the same)
def gray4(rgb):
    """quarter-resolution gray, integers: g = (77 r + 150 g + 29 b) >> 8 per pixel, then 4x4 block sum >> 4 -> int32 (H/4, W/4)"""
    a = rgb.astype(np.int32)
    g = (77 * a[..., 0] + 150 * a[..., 1] + 29 * a[..., 2]) >> 8
    h, w = g.shape[0] // 4, g.shape[1] // 4
    return (g[:h * 4, :w * 4].reshape(h, 4, w, 4).sum(axis=(1, 3)) >> 4).astype(np.int32)


def ncc_at(G, T, x0, y0):
    """NCC of template T (int) placed with its top-left at (x0, y0) in G; None if outside or flat"""
    th, tw = T.shape
    if x0 < 0 or y0 < 0 or x0 + tw > G.shape[1] or y0 + th > G.shape[0]: return None
    P = G[y0:y0 + th, x0:x0 + tw].astype(np.int64); Tt = T.astype(np.int64); n = th * tw
    sx = int(Tt.sum()); sy = int(P.sum()); sxx = int((Tt * Tt).sum()); syy = int((P * P).sum()); sxy = int((Tt * P).sum())
    vx = n * sxx - sx * sx; vy = n * syy - sy * sy
    if vx <= 0 or vy <= 0: return None
    return float(n * sxy - sx * sy) / math.sqrt(float(vx) * float(vy))


def ncc_search(G, T, x0, y0, R):
    """best NCC over integer offsets |dx|,|dy| <= R around (x0, y0), scan order dy then dx, first max wins -> (c, dx, dy) or None"""
    best = None
    for dy in range(-R, R + 1):
        for dx in range(-R, R + 1):
            c = ncc_at(G, T, x0 + dx, y0 + dy)
            if c is not None and (best is None or c > best[0]): best = (c, dx, dy)
    return best


def foot_px(m):
    """foot pixel of a full-res mask: bottom row = the row where the cumulative pixel count from the top reaches 97%,
    column = median column of the pixels in the 8 rows above it (both by integer histograms); None if it touches the bottom edge"""
    rows = np.count_nonzero(m, axis=1); n = int(rows.sum())
    if n < 8: return None
    cum = np.cumsum(rows); yb = int(np.searchsorted(cum * 100, 97 * n))
    if yb >= m.shape[0] - 4: return None
    band = m[max(0, yb - 8):yb + 1] > 0
    cols = np.count_nonzero(band, axis=0); nc = int(cols.sum())
    if nc == 0: return None
    xm = int(np.searchsorted(np.cumsum(cols) * 2, nc))
    return float(xm), float(yb)


def cam_ray(Kd, Rc, u, v):
    """world direction of pixel (u, v): Rc @ K^-1 [u v 1] (K = [[f,0,cx],[0,f,cy]]), explicit order"""
    f, cx, cy = Kd
    a = (u - cx) / f; b = (v - cy) / f
    return [Rc[i][0] * a + Rc[i][1] * b + Rc[i][2] for i in range(3)]


def floor_pt(Kd, Rc, C, u, v):
    d = cam_ray(Kd, Rc, u, v)
    if d[2] >= -1e-3: return None
    t = -C[2] / d[2]
    return (C[0] + t * d[0], C[1] + t * d[1])


def azim(Kd, Rc, u, v):
    d = cam_ray(Kd, Rc, u, v); return math.atan2(d[1], d[0])


def med2(a):
    s = sorted(a); k = len(s)
    return s[k // 2] if k % 2 else 0.5 * (s[k // 2 - 1] + s[k // 2])


def world_motion(hist):
    """moving evidence from the lock's last tracked frames hist = [(foot_xy or None, azimuth)], oldest first:
    fm = |median of the newer half of the foot points - median of the older half| (m), None if < 4 feet;
    br = |azimuth change| / frames (rad / frame), None if < 4 frames"""
    fs = [h[0] for h in hist if h[0] is not None]; fm = None
    if len(fs) >= 4:
        k = len(fs) // 2
        a = (med2([f[0] for f in fs[:k]]), med2([f[1] for f in fs[:k]])); b = (med2([f[0] for f in fs[k:]]), med2([f[1] for f in fs[k:]]))
        fm = math.hypot(b[0] - a[0], b[1] - a[1])
    br = None
    if len(hist) >= 4:
        tot = 0.0
        for j in range(1, len(hist)):
            d = hist[j][1] - hist[j - 1][1]
            while d > math.pi: d -= 2 * math.pi
            while d < -math.pi: d += 2 * math.pi
            tot += d
        br = abs(tot) / len(hist)
    return fm, br


class Trust:
    def __init__(self, trs, shs, acq='0', app=None, app_mode='llr:0.5:0.1:3:c', shw='0', trx='0', Kd=None):
        # T13d SHW=w:FM:BR:NLO:DM:EH[:R]  world-still hold: enter only if the lock's world foot shift <= FM m and world bearing
        #   rate <= BR rad/frame over its last tracked frames (unmeasurable = cannot tell = allowed; 0 = cue unused); during the
        #   hold the target's quarter-res gray patch is matched (NCC, +-R px) where the camera carries it: release when the best
        #   NCC < NLO, the matched foot point drifts > DM m on the floor, or (net frame) the held mask's epi mean >= EH.
        # T13d TRX=x:BW[:WS[:WF:WB]]  trust evidence from the blob's interior: blob pixels within BW quarter-res px of another
        #   moving region (other net blobs, the remembered / held target) are left out (occlusion-edge parallax); a frame whose
        #   blob is all band is 'cannot tell'. With WS: a lock whose own world foot shift < WF m and bearing rate < WB is
        #   measured still -> a strong frame needs e >= WS * TE (independent motion must agree with the epi).
        self.shw = shw != '0'
        if self.shw:
            a = shw.split(':'); assert a[0] == 'w', shw
            self.w_fm, self.w_br, self.w_nlo, self.w_dm, self.w_eh = (float(x) for x in a[1:6])
            self.w_r = int(a[6]) if len(a) > 6 else 3
        self.trx = trx != '0'
        if self.trx:
            a = trx.split(':'); assert a[0] == 'x', trx
            self.x_bw = int(a[1]); self.x_ws = float(a[2]) if len(a) > 2 else 0.0
            self.x_wf = float(a[3]) if len(a) > 3 else 0.05; self.x_wb = float(a[4]) if len(a) > 4 else 0.002
            # ER: evidence from the blob eroded by ER quarter-res px when >= ER_MIN px remain (else the whole blob: a small far
            #   target has no interior); NM: strong frames a memory relock (path mem@, not appearance-confirmed) needs
            self.x_er = int(a[5]) if len(a) > 5 else 0; self.x_nm = int(a[6]) if len(a) > 6 else 0
            self.x_ai = int(a[7]) if len(a) > 7 else 0  # AI=1: an appearance-confirmed memory relock is NOT trusted at once (earns trust like any lock)
        self.Kd = Kd; self.pose = None; self.xlog = None; self.lock_kind = 'net'
        self.on = trs != '0'
        if self.on:
            a = trs.split(':'); assert a[0] == 'ev', trs
            self.te = float(a[1]); self.ns_need = int(a[2]); self.kmax = int(a[3]); self.ban_n = int(a[4])
            self.g = float(a[5]) if len(a) > 5 else 2.0
        self.acq = acq != '0'
        if self.acq:
            a = acq.split(':'); assert a[0] == 'gap', acq
            self.gap = int(a[1]); self.rp = float(a[2])
            self.cte = float(a[3]) if len(a) > 3 else 0.0; self.cns = int(a[4]) if len(a) > 4 else 0
        self.mem_on = shs != '0'
        if self.mem_on:
            a = shs.split(':'); assert a[0] == 'mem', shs
            self.life = int(a[1]); self.smin = float(a[2]) if len(a) > 2 else 0.0
            self.vh = len(a) > 3 and a[3] != '0'
            # VH = 1: slow (|vel| <= 3 px/frame) at the loss; VH = S >= 2: also measured still for >= S frames before it
            self.vh_still = int(a[3]) if (len(a) > 3 and int(a[3]) >= 2) else 0
            self.hs = float(a[4]) if len(a) > 4 else self.smin
        self.app = app
        am = app_mode.split(':'); self.app_tau = float(am[1]) if len(am) > 1 else 0.5; self.app_kmin = int(am[3]) if len(am) > 3 else 3
        self.reset_lock(); self.ban = None; self.ban_left = 0; self.prev_track = False; self.prev_path = ''
        self.chains = []; self.mem = None; self.last_tr = None; self.forced = None; self.n_force = {'chain': 0, 'mem': 0}
        self.hold = None; self.last_kin = None; self.drops_prev = {}; self.n_hold = 0

    def reset_lock(self):
        self.n_net = 0; self.ns = 0; self.trusted = False; self.n_known = 0; self.hist = []

    def set_pose(self, Rc, C):
        """camera pose of this frame (world-from-camera rotation, cv2 axes; position, z = height): world cues of T13d"""
        self.pose = ([[float(Rc[i][j]) for j in range(3)] for i in range(3)], [float(C[0]), float(C[1]), float(C[2])])

    def _hist_add(self, om, u, v):
        if self.pose is None or self.Kd is None or u is None: return
        Rc, C = self.pose; ft = None
        fp = foot_px(om) if om is not None else None
        if fp is not None: ft = floor_pt(self.Kd, Rc, C, fp[0], fp[1])
        self.hist.append((ft, azim(self.Kd, Rc, float(u), float(v))))
        if len(self.hist) > 10: self.hist.pop(0)

    # ---------------------------------------------------------------- before the tracker
    def _comps(self, no):
        m = (np.asarray(no['mask']) > 0).astype(np.uint8)
        lab, st, ce = vpy.components(np.ascontiguousarray(m), True)
        return len(st), lab, st, ce

    def pre(self, trk, no, scs, rgb, Hm, fr):
        H = np.asarray(Hm, float)
        self.forced = None
        if self.ban is not None:
            self.ban = warp(self.ban, H)
            self.ban_left -= 1
            if self.ban_left <= 0 or not self.ban.any(): self.ban = None
        if self.mem is not None:
            self.mem['mask'] = warp(self.mem['mask'], H)
            self.mem['left'] -= 1
            if self.mem['left'] <= 0 or not self.mem['mask'].any(): self.mem = None
        for c in self.chains:
            c['cu'], c['cv'] = car(H, c['cu'], c['cv']); c['k'] += 1
        if self.hold is not None and 'T' in self.hold:
            h = self.hold
            x, y = car(H, h['tx'] * 4.0, h['ty'] * 4.0); h['tx'], h['ty'] = x / 4.0, y / 4.0
            if h['fp'] is not None: h['fp'] = car(H, h['fp'][0], h['fp'][1])
        if no is None:
            return no
        comps = None
        if self.ban is not None or self.acq or (self.mem is not None and not trk.tracking):
            comps = self._comps(no)
        if self.ban is not None:
            nl, lab, stats, cents = comps
            gate = np.zeros(lab.shape, np.uint8)
            if nl > 1:
                b4 = self.ban[::4, ::4] > 0; l4 = lab[::4, ::4]
                for l in range(1, nl):
                    sel = l4 == l; n = int(sel.sum())
                    if n == 0:
                        gate[lab == l] = 1; continue
                    inside = int((sel & b4).sum()) / n
                    e = mean32(scs[sel]) if scs is not None else 0.0
                    if inside < 0.5 or e >= self.g * self.te: gate[lab == l] = 1
            trk.set_gate(np.ascontiguousarray(gate))
        force = None
        if self.mem is not None and not trk.tracking:
            nl, lab, stats, cents = comps
            md = dil(self.mem['mask'], 15)
            best = None
            for l in range(1, nl):
                sel = lab == l; n = int(sel.sum())
                if n < 8: continue
                ov = int((sel & (md > 0)).sum()) / n
                if ov < 0.3: continue
                s = None
                if self.mem['L'] is not None:
                    sl = sel[::2, ::2]
                    if sl.sum() >= app_g.MINPX:
                        s = app_score(self.mem['L'], rgb, sl)
                if s is not None and s < self.smin: continue
                if best is None or ov > best[0]: best = (ov, l, s)
            if best is not None:
                cu, cv = cents[best[1]]
                force = ('mem', float(cu), float(cv), best[2])
        if self.acq:
            nl, lab, stats, cents = comps
            pairs = []
            for l in range(1, nl):
                cx, cy = cents[l]; area = stats[l, 4]
                for j, c in enumerate(self.chains):
                    pu, pv = c['cu'] + c['k'] * c['fu'], c['cv'] + c['k'] * c['fv']
                    d = math.hypot(cx - pu, cy - pv)
                    if d < self.rp + math.sqrt(max(area, 1) / math.pi): pairs.append((d, l, j))
            pairs.sort()
            par = {}; used = set()
            for d, l, j in pairs:
                if l not in par and j not in used: par[l] = j; used.add(j)
            new = []
            l4 = lab[::4, ::4]
            for l in range(1, nl):
                cx, cy = float(cents[l][0]), float(cents[l][1])
                sel4 = l4 == l
                strong = int(self.cns > 0 and scs is not None and sel4.any() and mean32(scs[sel4]) >= self.cte)
                if l in par:
                    c = self.chains[par[l]]; k = c['k']
                    fu, fv = (cx - c['cu']) / k, (cy - c['cv']) / k
                    if math.hypot(c['fu'], c['fv']) <= STILL_PX or fu * c['fu'] + fv * c['fv'] > 0:
                        hits = c['hits'] + 1; trv = c['trv'] + math.hypot(fu, fv) * k
                    else:
                        hits = 1; trv = math.hypot(fu, fv) * k
                    ns = (c.get('ns', 0) if hits > 1 else 0) + strong
                    new.append(dict(cu=cx, cv=cy, fu=fu, fv=fv, hits=hits, trv=trv, k=0, age=0, seen=True, ns=ns))
                else:
                    new.append(dict(cu=cx, cv=cy, fu=0.0, fv=0.0, hits=1, trv=0.0, k=0, age=0, seen=True, ns=strong))
            for j, c in enumerate(self.chains):
                if j not in used and c['age'] + 1 <= self.gap:
                    c = dict(c); c['age'] += 1; c['seen'] = False
                    # keep its position carried by the camera only; k keeps counting frames since it was seen
                    new.append(c)
            self.chains = new
            if force is None and not trk.tracking:
                st = [c for c in self.chains if c['seen'] and c['hits'] >= STEADY_HITS and c['trv'] >= STEADY_TRAVEL and c.get('ns', 0) >= self.cns]
                if st:
                    b = max(st, key=lambda c: math.hypot(c['fu'], c['fv']))
                    force = ('chain', b['cu'], b['cv'], None)
        if force is not None:
            trk.set_force(force[1], force[2], 3.0); self.forced = force
        return no

    # ---------------------------------------------------------------- after the tracker
    def post(self, trk, st, u, v, half, no, scs, rgb, fr):
        tracking = st == 'track'
        dr = trk.drops; new_dr = [k for k in dr if dr[k] != self.drops_prev.get(k, 0)]; self.drops_prev = dict(dr)
        newl = tracking and (not self.prev_track or trk.lock_path != self.prev_path)
        if newl:
            self.reset_lock(); self.lock_kind = self.forced[0] if (self.forced is not None and trk.lock_path.startswith('mem@')) else 'net'
            if trk.lock_path.startswith('mem@') and self.forced is not None:
                self.n_force[self.forced[0]] += 1
                if self.forced[0] == 'mem' and self.forced[3] is not None and self.forced[3] >= self.app_tau and not (self.trx and self.x_ai):
                    self.trusted = True
        if self.prev_track and (not tracking or newl) and self.mem_on and self.last_tr is not None:
            # the trusted lock that just ended becomes the remembered target
            self.mem = dict(mask=self.last_tr[0], L=self.last_tr[1], left=self.life)
        if newl: self.last_tr = None
        virt = None
        if self.mem_on and self.vh:
            if tracking:
                self.hold = None
            elif self.hold is not None or (self.prev_track and 'net_lost' in new_dr and self.last_kin is not None
                                            and self.last_kin[2] and math.hypot(*self.last_kin[0]) <= 3.0
                                            and self.last_kin[1] >= self.vh_still and self._world_still()):
                if self.hold is None and self.last_tr is not None:
                    self.hold = dict(left=max(0, 45 - self.last_kin[1]), half=self.last_kin[3])
                    if self.shw: self._hold_init(rgb)
                virt = self.hold_step(no, rgb, scs)
        info = None
        if tracking:
            if self.on and no is not None and scs is not None:
                self.n_net += 1
                om = trk.object_mask
                known = False
                if om is not None:
                    m4 = np.asarray(no['mask'])[::4, ::4] > 0
                    ob = (om[::4, ::4] > 0) & m4
                    if int(ob.sum()) >= MINPX:
                        if self.trx:
                            e = self._interior_e(ob, m4, scs)
                        else:
                            e = mean32(scs[ob])
                        if e is not None:
                            known = True; need = self.te
                            if self.trx and self.x_ws > 0 and not self.trusted:
                                fm, br = world_motion(self.hist)
                                if fm is not None and br is not None and fm < self.x_wf and br < self.x_wb: need = self.x_ws * self.te
                            if e >= need: self.ns += 1
                self.n_known += int(known)
                need_ns = self.ns_need
                if self.trx and self.x_nm > 0 and trk.lock_path.startswith('mem@') and self.lock_kind == 'mem': need_ns = max(need_ns, self.x_nm)
                if self.ns >= need_ns: self.trusted = True
                kdone = self.n_net >= self.kmax if not self.trx else (self.n_known >= self.kmax or self.n_net >= 2 * self.kmax)
                if not self.trusted and kdone:
                    if om is not None and self.ban_n > 0:
                        self.ban = dil((om > 0).astype(np.uint8), 9); self.ban_left = self.ban_n
                    trk.force_drop('untrusted')
                    st, u, v, half = 'acquire', None, None, 0; tracking = False
            if tracking and (self.shw or (self.trx and self.x_ws > 0)): self._hist_add(trk.object_mask, u, v)
            self.last_kin = (tuple(trk.vel), int(trk.still_frames), bool(self.trusted or not self.on), int(trk.half))
            if tracking and self.mem_on and (self.trusted or not self.on):
                om = trk.object_mask
                if om is not None and om.any():
                    L = self.app_table()
                    self.last_tr = ((om > 0).astype(np.uint8), L)
                    self.mem = None
            info = [self.n_net, self.ns, int(self.trusted)]
        if self.forced is not None:
            info = (info or []) + [self.forced[0]]
        self.prev_track = tracking; self.prev_path = trk.lock_path if tracking else ''
        if virt is not None and not tracking:
            st, u, v, half = 'track', virt[0], virt[1], self.hold['half']; info = (info or []) + ['hold']; self.n_hold += 1
        if not tracking and virt is None: self.last_kin = None
        return st, u, v, half, info

    def _world_still(self):
        """SHW entry test: the lock's own world motion over its last tracked frames (unmeasurable = cannot tell = allowed)"""
        if not self.shw: return True
        fm, br = world_motion(self.hist)
        if self.w_fm > 0 and fm is not None and fm > self.w_fm: self._xl('hold_no_fm'); return False
        if self.w_br > 0 and br is not None and br > self.w_br: self._xl('hold_no_br'); return False
        return True

    def _xl(self, k):
        if self.xlog is not None: self.xlog[k] = self.xlog.get(k, 0) + 1

    def _hold_init(self, rgb):
        h = self.hold; m = self.last_tr[0]
        ys, xs = np.nonzero(m[::4, ::4])
        h['T'] = None; h['fp'] = None; h['f0'] = None; h['ox'] = 0.0; h['oy'] = 0.0; h['tx'] = 0.0; h['ty'] = 0.0
        if len(xs) >= MINPX:
            x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
            if x1 > x0 and y1 > y0:
                G = gray4(rgb); h['T'] = G[y0:y1 + 1, x0:x1 + 1].copy(); h['tx'] = float(x0); h['ty'] = float(y0)
        fp = foot_px(m)
        if fp is not None and self.pose is not None:
            h['fp'] = fp; h['f0'] = floor_pt(self.Kd, self.pose[0], self.pose[1], fp[0], fp[1])

    def hold_step(self, no, rgb, scs=None):
        """one frame of the stopped-target hold on the remembered mask (already carried by the camera in pre). -> (u, v) or None"""
        h = self.hold
        if h is None or self.mem is None or h['left'] <= 0:
            self.hold = None; return None
        m = self.mem['mask']
        ys, xs = np.nonzero(m)
        if len(xs) < 8:
            self.hold = None; return None
        if no is not None and self.mem['L'] is not None:
            sm = m[::2, ::2] > 0
            if int(sm.sum()) >= app_g.MINPX:
                sc = app_score(self.mem['L'], rgb, sm)
                if sc < self.hs:
                    self.hold = None; return None
        if self.shw:
            if self.w_eh > 0 and no is not None and scs is not None:
                s4 = m[::4, ::4] > 0
                if int(s4.sum()) >= MINPX and mean32(scs[s4]) >= self.w_eh:
                    self._xl('rel_epi'); self.hold = None; return None
            if self.w_nlo > 0 and h.get('T') is not None:
                G = gray4(rgb); x0 = int(math.floor(h['tx'] + 0.5)); y0 = int(math.floor(h['ty'] + 0.5))
                b = ncc_search(G, h['T'], x0, y0, self.w_r)
                if b is None or b[0] < self.w_nlo:
                    self._xl('rel_ncc'); self.hold = None; return None
                h['tx'] = float(x0 + b[1]); h['ty'] = float(y0 + b[2]); h['ox'] += 4.0 * b[1]; h['oy'] += 4.0 * b[2]
                if h['fp'] is not None: h['fp'] = (h['fp'][0] + 4.0 * b[1], h['fp'][1] + 4.0 * b[2])
            if self.w_dm > 0 and h.get('f0') is not None and h['fp'] is not None and self.pose is not None:
                f = floor_pt(self.Kd, self.pose[0], self.pose[1], h['fp'][0], h['fp'][1])
                if f is not None and math.hypot(f[0] - h['f0'][0], f[1] - h['f0'][1]) > self.w_dm:
                    self._xl('rel_drift'); self.hold = None; return None
        h['left'] -= 1
        return float(xs.mean()) + h.get('ox', 0.0), float(ys.mean()) + h.get('oy', 0.0)

    def _interior_e(self, ob, m4, scs):
        """TRX: epi mean of the blob's pixels away from other moving regions (other net blobs, the remembered / held target);
        None when every blob pixel lies in that band (cannot tell)"""
        lab, st, ce = vpy.components(np.ascontiguousarray(m4.astype(np.uint8)), True)
        mine = np.unique(lab[ob]); other = m4 & ~np.isin(lab, mine[mine > 0])
        if self.mem is not None: other = other | (self.mem['mask'][::4, ::4] > 0)
        band = dil(other.astype(np.uint8), 2 * self.x_bw + 1) > 0 if other.any() else None
        inner = ob if band is None else (ob & ~band)
        if self.x_er > 0:
            er = vpy.morph(np.ascontiguousarray(ob.astype(np.uint8)), 2 * self.x_er + 1, False) > 0
            if int((er & inner).sum()) >= ER_MIN: inner = er & inner
        if int(inner.sum()) < MINPX:
            self._xl('trx_unk'); return None
        return mean32(scs[inner])

    def app_table(self):
        """the appearance LLR table of the current lock (Python app_g.App or Rust vpy.AppModel), None if not learned"""
        a = self.app
        if a is None or a.k < self.app_kmin: return None
        if hasattr(a, 'table'): return a.table().copy()
        t, n = app_g.smooth(np.asarray(a.t, float)), app_g.smooth(np.asarray(a.n, float))
        return np.array([min(app_g.LCLIP, max(-app_g.LCLIP, math.log((t[i] + app_g.EPS) / (n[i] + app_g.EPS)))) for i in range(app_g.NB)])

    def learn_ok(self, trk):
        return (not self.on) or self.trusted
