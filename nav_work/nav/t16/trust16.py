"""t16/trust16.py: design 055 T16 = t14/trust14.py (c3 + LW/HLD, all off by default) + per-OBJECT evidence (OBJ) + post-slide
guard (PSG). Flags default off: with OBJ=0 and PSG=0 the module is trust14 exactly (= c3 when only TRUST/ACQ/SHOLD are set).

OBJ=o:NW:ZT:LIFE[:RD]   per-object motion evidence (T14: correct locks are short, a per-lock window never fills)
  Objects outlive locks. Each lock is linked at its start to a remembered object: the object's mask (camera-carried, kept
  LIFE frames after it was last locked) dilated 15 px covers >= 30% of the new lock's object mask and the object's appearance
  table (if it has one) does not object (mean LLR >= SMIN of SHOLD); best overlap wins, else a new object (evidence zero).
  The SHOLD memory relock and the tracker's own relock onto the same place therefore continue the same object.
  Every net frame of a lock appends the lock's features (trust14._feat: epi mean e, whole-region epi share w, camera-
  compensated step) to its object's window (last NW known frames, across losses and re-acquisitions). When an object's
  window holds NW frames its score Z (as T14 LW: frac(e >= TE) + min(1, mean w / 0.5) + straightness + travel) decides:
    Z >= ZT -> CONFIRMED: the lock is trusted; any later lock linked to it starts trusted (no new strong frame needed);
    Z <  ZT -> REJECTED: the lock is dropped and banned (c3 ban); its object mask stays a ban gate while remembered
               (a blob >= 50% inside is not lockable unless its own e >= G*TE now); a later lock linked to it is dropped at
               its first net frame unless that frame is strong (then the object restarts with a fresh window).
  Before the window is full the c3 rules apply unchanged (1 strong frame in 3 -> trusted, learning, memory).
  RD=1: a confirmed object keeps a rolling window and is rejected again when Z < ZT (catches a lock that slid onto background).
PSG=p:P[:A]   post-slide guard (needs HLD for slide detection)
  For P frames after a 'slide' drop, the tracker may only lock (or switch to) a blob that overlaps the remembered target
  (SHOLD memory dilated 15 px, >= 30%, appearance not against it), a confirmed object (with OBJ), or a blob whose own e >= G*TE
  now. Fresh background locks are blocked while the true target is looked for by appearance. A=1: also after any trusted
  lock ends (lost, stopped, ...).
"""
import math, os, sys
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t14')
import numpy as np
import app_g
import trust14
from trust14 import *  # noqa


def zscore(W, nw, te):
    ek = [x for x in W if x['e'] is not None]
    fe = sum(1 for x in ek if x['e'] >= te) / len(ek) if ek else 0.0
    ws = [x['w'] for x in W if x['w'] is not None]; fw = min(1.0, (sum(ws) / len(ws)) / 0.5) if ws else 0.0
    ds = [(x['dx'], x['dy']) for x in W if x['dx'] is not None]
    sx = sum(d[0] for d in ds); sy = sum(d[1] for d in ds); sl = sum(math.hypot(*d) for d in ds)
    st = math.hypot(sx, sy) / sl if sl > 1e-6 else 0.0
    tv = min(1.0, math.hypot(sx, sy) / (8.0 * max(1, nw) / 3.0))
    return fe + fw + st + tv


class Trust(trust14.Trust):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        ob = os.environ.get('OBJ', '0'); self.obj = ob != '0'
        if self.obj:
            p = ob.split(':'); assert p[0] == 'o', ob
            self.o_nw = int(p[1]); self.o_zt = float(p[2]); self.o_life = int(p[3]); self.o_rd = len(p) > 4 and p[4] == '1'
            self.o_lk = len(p) > 5 and p[5] == '1'   # LK=1: link also by predicted position (own velocity) + appearance
            assert self.on, 'OBJ needs TRUST'
        ps = os.environ.get('PSG', '0'); self.psg = ps != '0'
        if self.psg:
            p = ps.split(':'); assert p[0] == 'p', ps
            self.p_n = int(p[1]); self.p_all = len(p) > 2 and p[2] == '1'
            assert self.on and self.mem_on, 'PSG needs TRUST and SHOLD'
        self.objs = []; self.cur = None; self.oser = 0; self.psg_left = 0; self.last_f = None
        for kk in ('objconf', 'objrej', 'objbad1', 'relink', 'relinkconf', 'redeem', 'psg', 'psgblk'): self.n_lw[kk] = 0

    def _feat(self, *a, **k):
        f = super()._feat(*a, **k); self.last_f = f
        return f

    # ------------------------------------------------------------------ before the tracker: carry objects, gates
    def pre(self, trk, no, scs, rgb, Hm, fr):
        if self.obj:
            H = np.asarray(Hm, float); keep = []
            for o in self.objs:
                o['mask'] = warp(o['mask'], H); o['left'] -= 1; o['k'] = o.get('k', 0) + 1
                if o.get('pt') is not None: o['pt'] = car(H, o['pt'][0], o['pt'][1])
                if (o['left'] > 0 and o['mask'].any()) or o is self.cur: keep.append(o)
            self.objs = keep
        if self.psg_left > 0: self.psg_left -= 1
        no = super().pre(trk, no, scs, rgb, Hm, fr)
        bad = [o for o in self.objs if o['st'] < 0] if self.obj else []
        if no is None or (not bad and self.psg_left <= 0):
            return no
        nl, lab, stats, cents = self._comps(no)
        if nl <= 1: return no
        l4 = lab[::4, ::4]; gate = np.zeros(lab.shape, np.uint8)
        b4 = self.ban[::4, ::4] > 0 if self.ban is not None else None
        bad4 = [o['mask'][::4, ::4] > 0 for o in bad]
        if self.psg_left > 0:
            md4 = dil(self.mem['mask'], 15)[::4, ::4] > 0 if self.mem is not None else None
            conf = [(dil(o['mask'], 15)[::4, ::4] > 0, o['L']) for o in self.objs if o['st'] > 0] if self.obj else []
        for l in range(1, nl):
            sel = l4 == l; n = int(sel.sum())
            if n == 0:
                gate[lab == l] = 1; continue
            e = mean32(scs[sel]) if scs is not None else 0.0
            strong = e >= self.g * self.te
            ok = strong or b4 is None or int((sel & b4).sum()) / n < 0.5
            if ok and not strong:
                ok = all(int((sel & m).sum()) / n < 0.5 for m in bad4)
            if ok and not strong and self.psg_left > 0:
                cands = ([(md4, self.mem['L'])] if md4 is not None else []) + conf
                ok = False
                for m, L in cands:
                    if int((sel & m).sum()) / n < 0.3: continue
                    if L is not None:
                        sl = (lab == l)[::2, ::2]
                        if int(sl.sum()) >= app_g.MINPX and app_score(L, rgb, sl) < self.smin: continue
                    ok = True; break
                if not ok: self.n_lw['psgblk'] += 1
            if ok: gate[lab == l] = 1
        trk.set_gate(np.ascontiguousarray(gate))
        return no

    # ------------------------------------------------------------------ objects
    def _link(self, trk, rgb):
        om = trk.object_mask
        if om is not None and om.any():
            o4 = om[::4, ::4] > 0; n = max(int(o4.sum()), 1); best = None
            for o in self.objs:
                ov = int((o4 & (dil(o['mask'], 15)[::4, ::4] > 0)).sum()) / n
                if ov < 0.3: continue
                if o['L'] is not None:
                    sl = om[::2, ::2] > 0
                    if int(sl.sum()) >= app_g.MINPX and app_score(o['L'], rgb, sl) < self.smin: continue
                if best is None or ov > best[0]: best = (ov, o)
            if best is None and self.o_lk:
                ys, xs = np.nonzero(o4); cu, cv = 4.0 * xs.mean(), 4.0 * ys.mean()
                for o in self.objs:
                    if o['L'] is None or o.get('pt') is None: continue
                    k = min(o['k'], 30); pu, pv = o['pt'][0] + o['vu'] * k, o['pt'][1] + o['vv'] * k
                    if math.hypot(cu - pu, cv - pv) > 40.0 + 0.5 * k * math.hypot(o['vu'], o['vv']) + 2.0 * k: continue
                    sl = om[::2, ::2] > 0
                    if int(sl.sum()) < app_g.MINPX: continue
                    a = app_score(o['L'], rgb, sl)
                    if a >= self.app_tau and (best is None or a > best[0]): best = (a, o)
                if best is not None: self.n_lw['linkp'] = self.n_lw.get('linkp', 0) + 1
            if best is not None:
                self.n_lw['relink'] += 1
                return best[1]
        self.oser += 1
        o = dict(id=self.oser, mask=(om > 0).astype(np.uint8) if om is not None else np.zeros((1, 1), np.uint8), L=None, win=[], st=0, left=self.o_life, pt=None, vu=0.0, vv=0.0, k=0)
        self.objs.append(o)
        if len(self.objs) > 24:
            old = [x for x in self.objs if x is not o]
            self.objs.remove(min(old, key=lambda x: x['left']))
        return o

    def _odrop(self, trk, info, why):
        self._drop(trk, 'untrusted')
        self.cur = None
        return 'acquire', None, None, 0, (info or []) + [why]

    def post(self, trk, st, u, v, half, no, scs, rgb, fr):
        was_tr = self.prev_track; prev_path = self.prev_path; was_trusted = self.trusted and was_tr
        ns0 = self.n_lw['slide']; self.last_f = None
        st, u, v, half, info = super().post(trk, st, u, v, half, no, scs, rgb, fr)
        slid = self.n_lw['slide'] > ns0
        tracking = st == 'track' and not (info and info[-1] == 'hold')
        if self.psg and (slid or (self.p_all and was_trusted and (not tracking or trk.lock_path != prev_path))):
            self.psg_left = self.p_n; self.n_lw['psg'] += 1
        if not self.obj:
            return st, u, v, half, info
        if slid:
            if self.cur is not None and self.mem is not None: self.cur['mask'] = self.mem['mask'].copy()
            self.cur = None
            return st, u, v, half, info
        if not tracking:
            self.cur = None
            return st, u, v, half, info
        newl = not was_tr or trk.lock_path != prev_path
        if newl or self.cur is None:
            self.cur = self._link(trk, rgb)
            if self.cur['st'] > 0:
                self.trusted = True; self.n_lw['relinkconf'] += 1
        o = self.cur; f = self.last_f
        if f is None:   # not a net frame
            return st, u, v, half, info
        om = trk.object_mask
        if om is not None and om.any(): o['mask'] = (om > 0).astype(np.uint8)
        o['left'] = self.o_life
        if u is not None:
            if o.get('pt') is not None and 0 < o['k'] <= 4:
                o['vu'] = 0.5 * o.get('vu', 0.0) + 0.5 * (float(u) - o['pt'][0]) / o['k']; o['vv'] = 0.5 * o.get('vv', 0.0) + 0.5 * (float(v) - o['pt'][1]) / o['k']
            o['pt'] = (float(u), float(v)); o['k'] = 0
        if self.trusted:
            L = self.app_table()
            if L is not None: o['L'] = L
        known = f['e'] is not None or f['w'] is not None
        if o['st'] < 0:
            if f['e'] is not None and f['e'] >= self.te:
                o['st'] = 0; o['win'] = [f]; self.n_lw['redeem'] += 1
                return st, u, v, half, info
            if f['e'] is not None:
                self.n_lw['objbad1'] += 1
                return self._odrop(trk, info, 'objbad')
            return st, u, v, half, info
        if known:
            o['win'].append(f); o['win'] = o['win'][-self.o_nw:]
        if len(o['win']) >= self.o_nw and (o['st'] == 0 or (o['st'] > 0 and self.o_rd)):
            z = zscore(o['win'], self.o_nw, self.te)
            if z >= self.o_zt:
                if o['st'] == 0: o['st'] = 1; self.n_lw['objconf'] += 1
                self.trusted = True
            else:
                o['st'] = -1; self.n_lw['objrej'] += 1
                return self._odrop(trk, info, 'objrej')
        return st, u, v, half, info
