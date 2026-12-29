"""t28/trust28.py: design 055 T28 = t27/trust27.py (c3 + T27 memory flags; c3m3 = MEARN=1 MFAIL=1 MUNK=1) + ACQ chain-force logging
and variants. All T28 flags default off; off = trust27 (pre28 = pre27 with hooks that only run when a T28 flag is on).

CHLOG=1 (read-only): every chain hit keeps its blob evidence in the chain dict ('h', last 24 hits); every chain force is logged with
  the chosen chain's history and the other steady chains to OUTD/TAG.ch_SUF.jsonl.
Variant switches: see HANDOFF.md (T28 step 2).
"""
import math, os, sys, json
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t27')
import numpy as np, cv2
import app_g
import trust27
import trust13d
from trust27 import *  # noqa
from trust13d import warp, dil, mean32, app_score, car, foot_px, floor_pt, azim, MINPX, STEADY_HITS, STEADY_TRAVEL, STILL_PX

HMAX = 24


def pre28(self, trk, no, scs, rgb, Hm, fr):
    """= trust27.pre27 + T28 hooks (self.t28 False -> identical code path)"""
    if getattr(self, 't17', False) or not getattr(self, 't28', False):
        return trust27.pre27(self, trk, no, scs, rgb, Hm, fr)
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
    self.fi = int(fr['i']) if fr is not None else self.fi + 1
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
        fctx = self._frame_ctx(no, scs, rgb, fr)
        for l in range(1, nl):
            cx, cy = float(cents[l][0]), float(cents[l][1])
            sel4 = l4 == l
            strong = int(self.cns > 0 and scs is not None and sel4.any() and mean32(scs[sel4]) >= self.cte)
            rec = self._bfeat(l, lab, stats, cents, no, scs, fctx, strong)
            if l in par:
                c = self.chains[par[l]]; k = c['k']
                fu, fv = (cx - c['cu']) / k, (cy - c['cv']) / k
                if math.hypot(c['fu'], c['fv']) <= STILL_PX or fu * c['fu'] + fv * c['fv'] > 0:
                    hits = c['hits'] + 1; trv = c['trv'] + math.hypot(fu, fv) * k
                else:
                    hits = 1; trv = math.hypot(fu, fv) * k
                ns = (c.get('ns', 0) if hits > 1 else 0) + strong
                rec['fu'] = round(fu, 2); rec['fv'] = round(fv, 2); rec['k'] = k
                hh = (c.get('h', []) + [rec])[-HMAX:] if hits > 1 else [rec]
                new.append(dict(cu=cx, cv=cy, fu=fu, fv=fv, hits=hits, trv=trv, k=0, age=0, seen=True, ns=ns, h=hh, born=c.get('born', self.fi) if hits > 1 else self.fi))
            else:
                rec['fu'] = 0.0; rec['fv'] = 0.0; rec['k'] = 0
                new.append(dict(cu=cx, cv=cy, fu=0.0, fv=0.0, hits=1, trv=0.0, k=0, age=0, seen=True, ns=strong, h=[rec], born=self.fi))
        for j, c in enumerate(self.chains):
            if j not in used and c['age'] + 1 <= self.gap:
                c = dict(c); c['age'] += 1; c['seen'] = False
                new.append(c)
        self.chains = new
        if force is None and not trk.tracking:
            st = [c for c in self.chains if c['seen'] and c['hits'] >= STEADY_HITS and c['trv'] >= STEADY_TRAVEL and c.get('ns', 0) >= self.cns]
            st = self.chain_filter(st, trk, comps, rgb, scs, fr)
            if st:
                b = max(st, key=lambda c: math.hypot(c['fu'], c['fv']))
                force = ('chain', b['cu'], b['cv'], None)
                if self.ch is not None: self._log_chain(b, st, comps, rgb, scs, fr)
    if force is not None:
        trk.set_force(force[1], force[2], 3.0); self.forced = force
    return no


trust13d.Trust.pre = pre28


class Trust(trust27.Trust):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        env = os.environ.get
        self.chlog = env('CHLOG', '0') == '1'
        self.ch = None; self.fi = 0
        self.n28 = {'force': 0, 'veto': 0}
        self.csc = float(env('CSC', '0')); self.csck = env('CSCK', 'loro'); self.cnt = env('CNT', '0') == '1'
        self.cscw = json.load(open(env('CSCW', '/Users/samsung-pc/MicroduckLab/nav_work/nav/t28/res/w28.json'))) if self.csc > 0 else None
        self.tag = None; self.nraw_m = None; self.q99_now = None
        self.t28 = self.chlog or self.csc > 0 or self.cnt   # any T28 flag on -> pre28 path (force logic unchanged unless a variant is on)

    # ------------------------------------------------------------------ logging
    def open_chlog(self, path):
        self.ch = open(path, 'w')

    def close_chlog(self):
        if self.ch is not None: self.ch.close()

    def _frame_ctx(self, no, scs, rgb, fr):
        """per net frame: epi floor, Lab image at half res, camera turn (deg) of this frame"""
        c = {}
        if scs is not None and getattr(self, 'nraw_m', None) is not None:
            rm = np.asarray(self.nraw_m)[::4, ::4] > 0; o = scs[~rm]
            c['q99'] = float(np.percentile(o, 99)) if o.size else 0.0
        self.q99_now = c.get('q99')
        rot = None
        if fr is not None:   # offline: the frame's sensor step (unchanged)
            R = fr['rel'] if (fr.get('rel') is not None and not fr.get('gap', False)) else None
        else:                # live (fr=None): the sidecar sets rel_now = this frame's sensor step, None on a gap
            R = getattr(self, 'rel_now', None)
        if R is not None:
            R = np.asarray(R, float); rot = float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))
        c['rot'] = rot
        if not self.chlog: return c
        if scs is not None:
            c['g75'] = float(np.percentile(scs, 75)); c['g50'] = float(np.percentile(scs, 50))
        c['lab'] = cv2.cvtColor(np.ascontiguousarray(rgb[::2, ::2]), cv2.COLOR_RGB2LAB).astype(np.float32)
        c['light'] = np.asarray(no['light'], np.float32) if no is not None and 'light' in no else None
        return c

    def _bfeat(self, l, lab, stats, cents, no, scs, fc, strong):
        if not self.chlog:   # variants only: what the chain score needs (e, frame noise unit, camera turn)
            r = dict(i=self.fi, s=strong, rot=fc['rot'], q99=fc.get('q99'))
            if scs is not None:
                sel4 = lab[::4, ::4] == l
                if sel4.any(): r['e'] = mean32(scs[sel4])
            return r
        x, y, w, h, area = (int(q) for q in stats[l][:5])
        sel = lab == l; sel4 = sel[::4, ::4]; sel2 = sel[::2, ::2]
        r = dict(i=self.fi, cu=round(float(cents[l][0]), 1), cv=round(float(cents[l][1]), 1), area=area, bb=[x, y, w, h], s=strong)
        H_, W_ = sel.shape
        r['brd'] = int(x <= 1 or y <= 1 or x + w >= W_ - 1 or y + h >= H_ - 1)
        if scs is not None and sel4.any():
            v = scs[sel4]
            r['e'] = round(mean32(v), 3); r['w'] = round(float((v >= self.te).mean()), 3); r['em'] = round(float(np.median(v)), 3)
            r['n4'] = int(sel4.sum())
        if 'g75' in fc: r['g75'] = round(fc['g75'], 3)
        if fc['light'] is not None:
            lv = fc['light'][sel]
            if lv.size: r['lt'] = round(float(lv.mean()), 3)
        L = fc['lab']
        if sel2.any():
            q = L[sel2]; r['L'] = [round(float(z), 1) for z in q.mean(0)]; r['Ls'] = round(float(q[:, 0].std()), 1)
            s8 = sel2.astype(np.uint8)
            ring = (cv2.dilate(s8, np.ones((15, 15), np.uint8)) > 0) & ~(cv2.dilate(s8, np.ones((3, 3), np.uint8)) > 0)
            if ring.any():
                qr = L[ring]; r['Lr'] = [round(float(z), 1) for z in qr.mean(0)]; r['Lrs'] = round(float(qr[:, 0].std()), 1)
        r['rot'] = None if fc['rot'] is None else round(fc['rot'], 2)
        r['q99'] = None if fc.get('q99') is None else round(fc['q99'], 3)
        if self.pose is not None and self.Kd is not None:
            Rc, C = self.pose
            fp = foot_px(sel.astype(np.uint8))
            if fp is not None:
                p = floor_pt(self.Kd, Rc, C, fp[0], fp[1])
                if p is not None: r['ft'] = [round(p[0], 3), round(p[1], 3)]; r['fd'] = round(math.hypot(p[0] - C[0], p[1] - C[1]), 3)
            r['az'] = round(azim(self.Kd, Rc, float(cents[l][0]), float(cents[l][1])), 4)
            r['C'] = [round(C[0], 3), round(C[1], 3)]
        return r

    def _log_chain(self, b, st, comps, rgb, scs, fr):
        nl, lab, stats, cents = comps
        smem = None; srcm = None
        if self.mem is not None:
            srcm = self.mem.get('src')
            if self.mem['L'] is not None:
                d = [(math.hypot(cents[l][0] - b['cu'], cents[l][1] - b['cv']), l) for l in range(1, nl)]
                if d:
                    l = min(d)[1]; sl = (lab == l)[::2, ::2]
                    if sl.sum() >= app_g.MINPX: smem = round(float(app_score(self.mem['L'], rgb, sl)), 3)
        r = dict(i=self.fi, hits=b['hits'], trv=round(b['trv'], 1), ns=b['ns'], fu=round(b['fu'], 2),
                 fv=round(b['fv'], 2), born=b.get('born'), nst=len(st), mem=int(self.mem is not None), smem=smem, msrc=srcm,
                 ban=int(self.ban is not None), h=b.get('h', []),
                 oth=[[round(c['cu'], 1), round(c['cv'], 1), c['hits'], c['ns'], round(math.hypot(c['fu'], c['fv']), 2)] for c in st if c is not b])
        self.n28['force'] += 1
        self.ch.write(json.dumps(r) + '\n')

    # ------------------------------------------------------------------ variants (step 2)
    def chain_score(self, c):
        """CSC: p(chain is a real mover) from 3 cues over the chain's hits (fit28.py): epi relative to the frame noise unit, camera turn,
        gap rate. Hits without an epi measure / noise unit do not count (unknown is not evidence); none measured -> 0."""
        h = [x for x in c.get('h', []) if x.get('e') is not None and x.get('q99') is not None]
        if not h: return 0.0
        rr = [x['rot'] for x in c['h'] if x.get('rot') is not None]
        gaps = sum(max(0, x.get('k', 0) // 2 - 1) for x in c['h'][1:])
        xv = [math.log1p(sum(x['e'] / (x['q99'] + 1.0) for x in h) / len(h)), (sum(rr) / len(rr)) if rr else 0.0, gaps / (gaps + len(c['h']))]
        W = self.cscw[self.tag if self.csck == 'loro' else 'all']; z = W['b'][-1]
        for j in range(3): z += W['b'][j] * (xv[j] - W['mu'][j]) / W['sd'][j]
        return 1.0 / (1.0 + math.exp(-z))

    def chain_filter(self, st, trk, comps, rgb, scs, fr):
        if self.csc <= 0 or not st: return st
        keep = [c for c in st if self.chain_score(c) >= self.csc]
        self.n28['veto'] += len(st) - len(keep)
        return keep

    def post(self, trk, st, u, v, half, no, scs, rgb, fr):
        """CNT: a chain-born lock earns trust only from epi above the frame's still-scene noise (strong = e >= max(TE, q99))"""
        if not self.cnt or scs is None or self.q99_now is None:
            return super().post(trk, st, u, v, half, no, scs, rgb, fr)
        chain_now = (self.forced is not None and self.forced[0] == 'chain' and (not self.prev_track or trk.lock_path != self.prev_path)) or \
                    (self.prev_track and trk.lock_path == self.prev_path and self.lock_kind == 'chain')
        if not chain_now:
            return super().post(trk, st, u, v, half, no, scs, rgb, fr)
        te0 = self.te; self.te = max(te0, self.q99_now)
        try:
            return super().post(trk, st, u, v, half, no, scs, rgb, fr)
        finally:
            self.te = te0
