"""t13a/trust13.py: design 055 T13a non-training detection fixes, Python reference (all flags default off).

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


class Trust:
    def __init__(self, trs, shs, acq='0', app=None, app_mode='llr:0.5:0.1:3:c'):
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
        self.n_net = 0; self.ns = 0; self.trusted = False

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
            self.reset_lock()
            if trk.lock_path.startswith('mem@') and self.forced is not None:
                self.n_force[self.forced[0]] += 1
                if self.forced[0] == 'mem' and self.forced[3] is not None and self.forced[3] >= self.app_tau:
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
                                            and self.last_kin[1] >= self.vh_still):
                if self.hold is None and self.last_tr is not None:
                    self.hold = dict(left=max(0, 45 - self.last_kin[1]), half=self.last_kin[3])
                virt = self.hold_step(no, rgb)
        info = None
        if tracking:
            if self.on and no is not None and scs is not None:
                self.n_net += 1
                om = trk.object_mask
                if om is not None:
                    ob = (om[::4, ::4] > 0) & (np.asarray(no['mask'])[::4, ::4] > 0)
                    if int(ob.sum()) >= MINPX:
                        e = mean32(scs[ob])
                        if e >= self.te: self.ns += 1
                if self.ns >= self.ns_need: self.trusted = True
                if not self.trusted and self.n_net >= self.kmax:
                    if om is not None and self.ban_n > 0:
                        self.ban = dil((om > 0).astype(np.uint8), 9); self.ban_left = self.ban_n
                    trk.force_drop('untrusted')
                    st, u, v, half = 'acquire', None, None, 0; tracking = False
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

    def hold_step(self, no, rgb):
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
        h['left'] -= 1
        return float(xs.mean()), float(ys.mean())

    def app_table(self):
        """the appearance LLR table of the current lock (Python app_g.App or Rust vpy.AppModel), None if not learned"""
        a = self.app
        if a is None or a.k < self.app_kmin: return None
        if hasattr(a, 'table'): return a.table().copy()
        t, n = app_g.smooth(np.asarray(a.t, float)), app_g.smooth(np.asarray(a.n, float))
        return np.array([min(app_g.LCLIP, max(-app_g.LCLIP, math.log((t[i] + app_g.EPS) / (n[i] + app_g.EPS)))) for i in range(app_g.NB)])

    def learn_ok(self, trk):
        return (not self.on) or self.trusted
