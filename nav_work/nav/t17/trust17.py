"""t17/trust17.py: design 055 T17 = t16/trust16.py (c3 + LW/HLD/OBJ/PSG, all off) + cuts of background locks while the
target is NOT in view. Flags default off; all off = trust16 exactly (= c3 with only TRUST/ACQ/SHOLD).
FEAT17=1 (with trk_r17 FEAT path): per-frame log out/TAG.f17_SUF.jsonl of chain offers, memory offers, holds, lock evidence.

CHW=c:ZC[:W]   chain object evidence before an ACQ chain is handed to the tracker (goal 1). Each chain keeps, per seen net
  frame, its blob's epi mean e, whole-region share w (blob quarter-res pixels with epi >= TE: a mover breaks the static
  geometry over its whole body, an occlusion edge / mis-stepped static edge lights a thin part), the frame's epi floor g
  (p75 of all pixels: a camera step error lifts every static pixel) and its camera-compensated step. Score
  Zc = frac(e >= TE) + min(1, mean w / 0.5) + straightness + min(1, mean (e - g) / TE); the chain is offered only when
  Zc >= ZC (c3 tests unchanged before it). No component decides alone. W: weight of the floor term (default 1).
MPC=m:R0:VR:TT[:OFF]   memory relock by position/motion consistency (goal 2). The remembered target keeps its last
  velocity v (px/frame, tracker) and the frames dt since loss. Predicted point = memory centroid (camera-carried) + v*min(dt,30).
  A memory relock (blob on the dilated memory, appearance not against) is trusted at once only when its LLR >= TAU AND
  its centroid lies within R = R0 + VR*dt (+ blob radius) of the predicted point AND dt <= TT; otherwise it is an ordinary
  untrusted lock. OFF=1: an inconsistent blob is not offered at all.
HSE=h:MS[:NK[:TB]]  stop-hold needs support (goal 2): a held frame continues only while the held mask keeps positive evidence
  (TB=1: a lock without a learned appearance table (young lock) is never held):
  appearance LLR >= MS on net frames (no table = cannot tell); after NK net frames in a row without a measurable mask
  (cannot tell) or MS failed once the hold is released.
CONF=k:NC[:HS]  lock confidence for navigation (goal 3): output 'track' only for locks with >= NC strong frames or a
  consistent (MPC) memory relock; else 'observe' (the head/body search as without a lock). HS=1: holds stay 'track' only
  when the held lock was confident.
"""
import math, os, sys, json
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t16')
import numpy as np
import app_g
import trust13d
import trust16
from trust16 import *  # noqa
_PRE13D = trust13d.Trust.pre


def _q(a, p):
    return float(np.percentile(a, p)) if a is not None and a.size else 0.0


def pre13d_17(self, trk, no, scs, rgb, Hm, fr):
    """trust13d.Trust.pre + T17 chain evidence / chain gate / memory consistency (used only when a T17 flag or FEAT17 is on)"""
    if not getattr(self, 't17', False):
        return _PRE13D(self, trk, no, scs, rgb, Hm, fr)
    H = np.asarray(Hm, float)
    self.forced = None; self.f17_off = None
    if self.ban is not None:
        self.ban = warp(self.ban, H); self.ban_left -= 1
        if self.ban_left <= 0 or not self.ban.any(): self.ban = None
    if self.mem is not None:
        self.mem['mask'] = warp(self.mem['mask'], H); self.mem['left'] -= 1; self.mem['dt'] = self.mem.get('dt', 0) + 1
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
    g75 = _q(scs, 75) if scs is not None else None; self.g75 = g75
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
            m = self.mem; ys, xs = np.nonzero(m['mask'])
            dt = m.get('dt', 0); vu, vv = m.get('v', (0.0, 0.0)); tdt = min(dt, 30)
            pu, pv = float(xs.mean()) + vu * tdt, float(ys.mean()) + vv * tdt
            d = math.hypot(float(cu) - pu, float(cv) - pv); rad = math.sqrt(float(stats[best[1], 4]) / math.pi)
            sel4 = (lab == best[1])[::4, ::4]; e = mean32(scs[sel4]) if (scs is not None and sel4.any()) else None
            cons = None
            if self.mpc:
                cons = d <= self.m_r0 + self.m_vr * dt + rad and dt <= self.m_tt
            self.f17_mem = dict(ov=round(best[0], 2), s=None if best[2] is None else round(best[2], 2), d=round(d, 1), dt=dt,
                                vs=round(math.hypot(vu, vv), 2), rad=round(rad, 1), e=None if e is None else round(e, 2), cons=cons)
            if self.mpc and self.m_off and not cons:
                self.n_lw['mpc_off'] += 1; self.f17_off = 'mem'
            else:
                force = ('mem', float(cu), float(cv), best[2], cons)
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
            em = mean32(scs[sel4]) if (scs is not None and sel4.any()) else None
            strong = int(self.cns > 0 and scs is not None and sel4.any() and em >= self.cte)
            w = float((scs[sel4] >= self.te).mean()) if em is not None else None
            if l in par:
                c = self.chains[par[l]]; k = c['k']
                fu, fv = (cx - c['cu']) / k, (cy - c['cv']) / k
                if math.hypot(c['fu'], c['fv']) <= STILL_PX or fu * c['fu'] + fv * c['fv'] > 0:
                    hits = c['hits'] + 1; trv = c['trv'] + math.hypot(fu, fv) * k
                else:
                    hits = 1; trv = math.hypot(fu, fv) * k
                ns = (c.get('ns', 0) if hits > 1 else 0) + strong
                eh = (c.get('eh', []) if hits > 1 else []) + [(em, w, g75, fu * k, fv * k)]
                new.append(dict(cu=cx, cv=cy, fu=fu, fv=fv, hits=hits, trv=trv, k=0, age=0, seen=True, ns=ns, eh=eh[-12:], area=int(stats[l, 4])))
            else:
                new.append(dict(cu=cx, cv=cy, fu=0.0, fv=0.0, hits=1, trv=0.0, k=0, age=0, seen=True, ns=strong,
                                eh=[(em, w, g75, None, None)], area=int(stats[l, 4])))
        for j, c in enumerate(self.chains):
            if j not in used and c['age'] + 1 <= self.gap:
                c = dict(c); c['age'] += 1; c['seen'] = False
                new.append(c)
        self.chains = new
        if force is None and not trk.tracking:
            st = [c for c in self.chains if c['seen'] and c['hits'] >= STEADY_HITS and c['trv'] >= STEADY_TRAVEL and c.get('ns', 0) >= self.cns]
            if st:
                b = max(st, key=lambda c: math.hypot(c['fu'], c['fv']))
                z, comp = self.chain_z(b)
                self.f17_chain = dict(z=round(z, 3), c=[round(x, 3) for x in comp], hits=b['hits'], trv=round(b['trv'], 1), ns=b['ns'], area=b['area'], n=len(b['eh']))
                if self.chw and z < self.c_zc:
                    self.n_lw['chw_off'] += 1; self.f17_off = 'chain'
                else:
                    force = ('chain', b['cu'], b['cv'], None)
    if force is not None:
        trk.set_force(force[1], force[2], 3.0); self.forced = force[:4]; self.forced_cons = force[4] if len(force) > 4 else None
    return no


trust13d.Trust.pre = pre13d_17


class Trust(trust16.Trust):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        env = os.environ.get
        c = env('CHW', '0'); self.chw = c != '0'
        if self.chw:
            p = c.split(':'); assert p[0] == 'c', c; self.c_zc = float(p[1]); self.c_w = float(p[2]) if len(p) > 2 else 1.0
        else: self.c_w = 1.0
        m = env('MPC', '0'); self.mpc = m != '0'
        if self.mpc:
            p = m.split(':'); assert p[0] == 'm', m
            self.m_r0, self.m_vr, self.m_tt = float(p[1]), float(p[2]), float(p[3]); self.m_off = len(p) > 4 and p[4] == '1'
        h = env('HSE', '0'); self.hse = h != '0'
        if self.hse:
            p = h.split(':'); assert p[0] == 'h', h; self.h_ms = float(p[1]); self.h_nk = int(p[2]) if len(p) > 2 else 3; self.h_tb = len(p) > 3 and p[3] == '1'
        k = env('CONF', '0'); self.conf = k != '0'
        if self.conf:
            p = k.split(':'); assert p[0] == 'k', k; self.k_nc = int(p[1]); self.k_hs = len(p) > 2 and p[2] == '1'
        self.f17 = env('FEAT17', '0') == '1'
        self.t17 = self.chw or self.mpc or self.hse or self.conf or self.f17
        for kk in ('chw_off', 'mpc_off', 'mpc_cons', 'mpc_incons', 'hse_rel', 'conf_obs'): self.n_lw[kk] = 0
        self.f17_mem = None; self.f17_chain = None; self.f17_off = None; self.forced_cons = None; self.g75 = None
        self.fl17 = None; self.r17 = -1; self.lock_cons = False; self.lock_conf = False; self.hold_conf = False; self.h_unk = 0
        self.last_v = (0.0, 0.0); self.mem_id = None; self.obs_now = False

    def open_log(self, path):
        super().open_log(path) if os.environ.get('FEAT') == '1' else None
        if self.f17: self.fl17 = open(path.replace('.feat_', '.f17_'), 'w')

    def chain_z(self, c):
        eh = c.get('eh', []); E = [x for x in eh if x[0] is not None]
        fs = sum(1 for x in E if x[0] >= self.te) / len(E) if E else 0.0
        fw = min(1.0, (sum(x[1] for x in E) / len(E)) / 0.5) if E else 0.0
        ds = [(x[3], x[4]) for x in eh if x[3] is not None]
        sx = sum(d[0] for d in ds); sy = sum(d[1] for d in ds); sl = sum(math.hypot(*d) for d in ds)
        st = math.hypot(sx, sy) / sl if sl > 1e-6 else 0.0
        fr = min(1.0, max(0.0, (sum(x[0] - (x[2] or 0.0) for x in E) / len(E)) / self.te)) if E else 0.0
        return fs + fw + st + self.c_w * fr, (fs, fw, st, fr)

    def pre(self, trk, no, scs, rgb, Hm, fr):
        self.r17 += 1; self.f17_mem = None; self.f17_chain = None
        return super().pre(trk, no, scs, rgb, Hm, fr)

    def post(self, trk, st, u, v, half, no, scs, rgb, fr):
        if not self.t17:
            return super().post(trk, st, u, v, half, no, scs, rgb, fr)
        was_tr = self.prev_track; prev_path = self.prev_path; mem0 = self.mem
        if self.mpc and self.forced is not None and self.forced[0] == 'mem' and not self.forced_cons and self.forced[3] is not None:
            # an inconsistent memory relock is not trusted at once by appearance: hide the LLR from the parent's test
            self.forced = (self.forced[0], self.forced[1], self.forced[2], None)
        hold0 = self.hold is not None
        st, u, v, half, info = super().post(trk, st, u, v, half, no, scs, rgb, fr)
        hold = bool(info) and info[-1] == 'hold'
        tracking = st == 'track' and not hold
        newl = tracking and (not was_tr or trk.lock_path != prev_path)
        if self.mem is not None and self.mem is not mem0 and 'v' not in self.mem:
            self.mem['v'] = self.last_v; self.mem['dt'] = 0; self.mem['conf'] = self.lock_conf
        if tracking: self.last_v = (float(trk.vel[0]), float(trk.vel[1]))
        if newl:
            self.lock_cons = bool(self.forced is not None and self.forced[0] == 'mem' and self.forced_cons)
            if self.forced is not None and self.forced[0] == 'mem' and self.mpc:
                self.n_lw['mpc_cons' if self.forced_cons else 'mpc_incons'] += 1
            self.lock_conf = False
        if tracking:
            self.lock_conf = self.lock_conf or (self.conf and (self.ns >= self.k_nc or self.lock_cons))
        sc = None
        if hold:
            if not hold0: self.hold_conf = self.lock_conf; self.h_unk = 0
            if no is not None and self.mem is not None and self.mem['L'] is not None:
                sm = self.mem['mask'][::2, ::2] > 0
                if int(sm.sum()) >= app_g.MINPX: sc = app_score(self.mem['L'], rgb, sm)
            if self.hse and no is not None:
                if sc is None: self.h_unk += 1
                else: self.h_unk = 0
                if (sc is not None and sc < self.h_ms) or self.h_unk >= self.h_nk or (self.h_tb and (self.mem is None or self.mem['L'] is None)):
                    self.hold = None; self.n_lw['hse_rel'] += 1; self.last_kin = None
                    st, u, v, half = 'acquire', None, None, 0; info = info[:-1] + ['hse']; hold = False
        if self.fl17 is not None and (self.f17_mem or self.f17_chain or (no is not None and (tracking or hold))):
            om = trk.object_mask if tracking else None; e = w = None
            if om is not None and no is not None and scs is not None:
                o4 = om[::4, ::4] > 0; ob = o4 & (np.asarray(no['mask'])[::4, ::4] > 0)
                if int(ob.sum()) >= MINPX: e = round(mean32(scs[ob]), 2)
                if int(o4.sum()) >= MINPX: w = round(float((scs[o4] >= self.te).mean()), 3)
            self.fl17.write(json.dumps(dict(r=self.r17, g=None if self.g75 is None else round(self.g75, 2), ch=self.f17_chain, me=self.f17_mem,
                                            off=self.f17_off, fk=None if self.forced is None else self.forced[0], t=int(tracking), h=int(hold),
                                            nl=int(newl), ns=self.ns, tr=int(self.trusted), e=e, w=w, hs=None if sc is None else round(sc, 2))) + '\n')
        self.obs_now = False
        if self.conf and st == 'track':
            # output-only: the driver writes / sends 'observe' AFTER appearance learning (the tracker itself is unchanged)
            ok = self.lock_conf if not hold else (self.hold_conf or not self.k_hs)
            if not ok:
                self.obs_now = True; self.n_lw['conf_obs'] += 1
        return st, u, v, half, info
