"""t27/trust27.py: design 055 T27 = t18/trust18.py (c3 + all older flags off) + SHOLD memory-relock logging and variants.
All flags default off; all off = trust18 = c3 (the trust13d pre is replaced by pre27 = the same code with the memory pick factored
into mem_pick(); 0 row diffs checked vs t19 c3r rows).

MEMLOG=1 (read-only): every memory offer (SHOLD blob on the dilated memory, appearance not against) is logged with its cues to
  OUTD/TAG.mem_SUF.jsonl (+ blob / memory masks at quarter res in OUTD/TAG.memb_SUF.npz); 'acc' = the tracker took it (path mem@).
Variant switches (all default off; see HANDOFF.md):
  MEARN=1  a memory relock is never trusted at once by appearance: it earns trust from motion like any new lock (c3 TRUST ev).
  MFAIL=1  a memory relock dropped 'untrusted' (no motion evidence in KMAX net frames) also ends the memory (the remembered place
           now holds a thing that failed the motion test; a truly stopped target is the hold's job, not the relock's).
  MUNK=1   unknown is not evidence: a memory blob whose appearance cannot be scored (no table / too small) is offered only when it
           shows motion now (blob epi mean >= TE on this net frame; no epi = cannot tell = not offered).
"""
import math, os, sys, json
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t18')
import numpy as np
import app_g
import vpy
import trust18
import trust17
import trust13d
from trust18 import *  # noqa
from trust13d import warp, dil, mean32, app_score, car, foot_px, floor_pt, MINPX, STEADY_HITS, STEADY_TRAVEL, STILL_PX
_PRE17 = trust13d.Trust.pre   # = trust17.pre13d_17 (dispatches to the original trust13d pre when no T17 flag is on)


def pre27(self, trk, no, scs, rgb, Hm, fr):
    """trust13d.Trust.pre with the memory pick factored out (self.mem_pick); identical when no T27 flag is on"""
    if getattr(self, 't17', False):
        return _PRE17(self, trk, no, scs, rgb, Hm, fr)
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
    if hasattr(self, 'pre_hook27'): self.pre_hook27(H, no, scs, rgb, fr)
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
        force = self.mem_pick(trk, comps, rgb, scs, fr)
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


trust13d.Trust.pre = pre27


def ring_score(L, rgb, sel, r_in=3, r_out=15):
    """mean LLR of the ring dil(sel, r_out) minus dil(sel, r_in) (even grid), None if too small"""
    s8 = sel.astype(np.uint8)
    ring = (dil(s8, 2 * r_out + 1) > 0) & ~(dil(s8, 2 * r_in + 1) > 0)
    rl = ring[::2, ::2]
    if int(rl.sum()) < app_g.MINPX: return None
    return app_score(L, rgb, rl)


class Trust(trust18.Trust):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        env = os.environ.get
        self.memlog = env('MEMLOG', '0') == '1'
        self.ml = None; self.mlb = {}; self._moff = None; self._lt_fr = None
        self.n27 = {'offer': 0, 'acc': 0, 'unk_skip': 0, 'fail_forget': 0}
        self.mearn = env('MEARN', '0') == '1'; self.mfail = env('MFAIL', '0') == '1'; self.munk = env('MUNK', '0') == '1'

    def open_memlog(self, path):
        self.ml = open(path, 'w'); self.mlb_path = path.replace('.mem_', '.memb_').replace('.jsonl', '.npz')

    def close_memlog(self):
        if self.ml is not None:
            self.ml.close()
            if self.mlb: np.savez_compressed(self.mlb_path, **self.mlb)

    # ------------------------------------------------------------------ the memory pick (c3 code + T27 hooks)
    def mem_pick(self, trk, comps, rgb, scs, fr):
        nl, lab, stats, cents = comps
        md = dil(self.mem['mask'], 15)
        best = None; npass = 0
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
            if self.munk and s is None:
                sel4 = sel[::4, ::4]
                if scs is None or not sel4.any() or mean32(scs[sel4]) < self.te:
                    self.n27['unk_skip'] += 1; continue
            npass += 1
            if best is None or ov > best[0]: best = (ov, l, s)
        if best is None:
            return None
        cu, cv = cents[best[1]]
        force = ('mem', float(cu), float(cv), best[2])
        if self.memlog: self._log_offer(best, npass, comps, rgb, scs, fr)
        return force

    def _log_offer(self, best, npass, comps, rgb, scs, fr):
        nl, lab, stats, cents = comps
        ov, l, s = best; m = self.mem; sel = lab == l
        x, y, w, h, area = (int(q) for q in stats[l][:5])
        mm = m['mask'] > 0; marea = int(mm.sum())
        sel4 = sel[::4, ::4]
        e = mean32(scs[sel4]) if (scs is not None and sel4.any()) else None
        wsh = float((scs[sel4] >= self.te).mean()) if e is not None else None
        g75 = float(np.percentile(scs, 75)) if scs is not None else None
        g50 = float(np.percentile(scs, 50)) if scs is not None else None
        smem = sring = smring = None
        if m['L'] is not None:
            sm = mm[::2, ::2]
            if int(sm.sum()) >= app_g.MINPX: smem = app_score(m['L'], rgb, sm)
            sring = ring_score(m['L'], rgb, sel)
            smring = ring_score(m['L'], rgb, mm)
        # appearance table of the blob vs memory: overlap of blob with the undilated memory
        ovm = int((sel & mm).sum()) / max(area, 1); covm = int((sel & mm).sum()) / max(marea, 1)
        fd = None; fdm = None
        if self.pose is not None and self.Kd is not None:
            Rc, C = self.pose
            fp = foot_px(sel.astype(np.uint8))
            if fp is not None:
                p = floor_pt(self.Kd, Rc, C, fp[0], fp[1])
                if p is not None: fd = math.hypot(p[0] - C[0], p[1] - C[1])
            fp = foot_px(mm.astype(np.uint8))
            if fp is not None:
                p = floor_pt(self.Kd, Rc, C, fp[0], fp[1])
                if p is not None: fdm = math.hypot(p[0] - C[0], p[1] - C[1])
        ys, xs = np.nonzero(mm)
        mc = (float(xs.mean()), float(ys.mean())) if len(xs) else (None, None)
        H_, W_ = sel.shape
        r = dict(i=int(fr['i']), ov=round(ov, 3), ovm=round(ovm, 3), covm=round(covm, 3), s=None if s is None else round(s, 3),
                 tab=int(m['L'] is not None), np=npass, nbl=int(nl - 1), area=area, marea=marea, bb=[x, y, w, h],
                 cu=round(float(cents[l][0]), 1), cv=round(float(cents[l][1]), 1), mcu=None if mc[0] is None else round(mc[0], 1),
                 mcv=None if mc[1] is None else round(mc[1], 1), age=int(self.life - m['left']), src=m.get('src'),
                 e=None if e is None else round(e, 3), w=None if wsh is None else round(wsh, 3), g75=None if g75 is None else round(g75, 3),
                 g50=None if g50 is None else round(g50, 3),
                 smem=None if smem is None else round(smem, 3), sring=None if sring is None else round(sring, 3),
                 smring=None if smring is None else round(smring, 3), fd=None if fd is None else round(fd, 3),
                 fdm=None if fdm is None else round(fdm, 3), brd=int(x <= 1 or y <= 1 or x + w >= W_ - 1 or y + h >= H_ - 1),
                 hold=int(self.hold is not None))
        self._moff = r
        self.mlb[f'b{r["i"]}'] = np.packbits(sel[::4, ::4]); self.mlb[f'm{r["i"]}'] = np.packbits(mm[::4, ::4])

    # ------------------------------------------------------------------ after the tracker
    def post(self, trk, st, u, v, half, no, scs, rgb, fr):
        lt0 = self.last_tr; mem0 = self.mem
        was_tr = self.prev_track; prev_path = self.prev_path
        if self.mearn and self.forced is not None and self.forced[0] == 'mem' and self.forced[3] is not None:
            self.forced = (self.forced[0], self.forced[1], self.forced[2], None)   # hide the LLR from the trusted-at-once test
        nu0 = trk.drops.get('untrusted', 0) if self.mfail else 0
        out = super().post(trk, st, u, v, half, no, scs, rgb, fr)
        if self.mfail and was_tr and trk.drops.get('untrusted', 0) > nu0 and self.lock_kind == 'mem' and self.mem is not None:
            self.mem = None; self.hold = None; self.n27['fail_forget'] += 1
        if self.last_tr is not None and self.last_tr is not lt0: self._lt_fr = int(fr['i']) if fr is not None else None
        if self.mem is not None and self.mem is not mem0 and 'src' not in self.mem: self.mem['src'] = self._lt_fr
        if self._moff is not None:
            tracking = trk.tracking and out[0] == 'track'
            acc = int(tracking and trk.lock_path.startswith('mem@') and (not was_tr or trk.lock_path != prev_path))
            r = self._moff; r['acc'] = acc; r['tr'] = int(self.trusted) if acc else None
            self.n27['offer'] += 1; self.n27['acc'] += acc
            if self.ml is not None: self.ml.write(json.dumps(r) + '\n')
            self._moff = None
        return out
