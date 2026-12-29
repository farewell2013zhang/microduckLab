"""t20/kt20.py: design 055 T20 part A 'keep-lock-through-turns' (KT, default off; trk_r20 KT=S[:TH[:M]]).
Why (ana20.py c3r vs trg5): TRG5 (no epi score on fast-turn net frames, cam rot > 5 deg in one of the last 2 frames) lost
on-target frames mostly because ACQ chains (c3 needs 2 strong frames, cte 4) could no longer collect their strong frames
during turns, so a lost target was not re-acquired (chain births, 'net_lost' then nothing). Trust earning gating alone
(trg5p) is kept-neutral.
KT keeps TRG5's protection where it bites and gives the chain its turn evidence back:
  - current lock (post): on turn frames trust is not earned and not counted (TRG5 post): a lock trusted before the turn
    keeps its trust (c3 never drops a trusted lock), an untrusted one is neither earned nor dropped there.
  - ban (pre): on turn frames a banned blob cannot use its epi score to escape the ban (TRG5).
  - ACQ chains (pre): strong frames count on ALL net frames (raw score), but a chain is offered only when >= S of its strong
    frames were on slow frames (a newly born chain relock needs slow-turn evidence; S=0 = raw chains = c3 chain test).
  - X=R (4th field): a chain whose centroid lies within R px of the remembered trusted target's carried mask (SHOLD memory)
    is exempt from S: the lock trusted before the turn and lost during it may be re-acquired from turn evidence.
  - TG (5th field): on a turn frame a chain blob with e >= TG x cte counts like a slow strong frame (the turn lifts the
    static floor of the score; a mover stands far above it).
  - memory relock (pre), M=1: a relock forced on a turn frame is not trusted at once by appearance (earns trust on slow
    frames like any new lock); M=0: unchanged.
Implementation: copy of trust13d.Trust.pre (c3 path, no T17 flags) with the KT changes; installed as trust17._PRE13D."""
import math
import numpy as np
import trust13d, trust17
from trust13d import warp, dil, mean32, app_score, car, STEADY_HITS, STEADY_TRAVEL, STILL_PX
import app_g


class KT:
    def __init__(self, s):
        a = s.split(':'); self.s = int(a[0]); self.th = float(a[1]) if len(a) > 1 else 5.0; self.m = len(a) > 2 and a[2] == '1'
        self.x = float(a[3]) if len(a) > 3 else 0.0   # X=R px: a chain within R px of the remembered trusted target is exempt
        self.tg = float(a[4]) if len(a) > 4 else 0.0   # TG: on turn frames a blob with e >= TG x cte counts as slow-grade evidence
        self.turn = False; self.n = dict(turn=0, chain_raw=0, chain_held=0, mem_turn=0, chain_mem_exempt=0)


def install(kt):
    trust17._PRE13D = lambda self, trk, no, scs, rgb, Hm, fr: pre_kt(self, kt, trk, no, scs, rgb, Hm, fr)


def pre_kt(self, kt, trk, no, scs, rgb, Hm, fr):
    turn = kt.turn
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
                e = mean32(scs[sel]) if (scs is not None and not turn) else 0.0     # KT: no ban escape on turn frames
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
            s = best[2]
            if turn and kt.m and s is not None: s = None; kt.n['mem_turn'] += 1   # KT M=1: not trusted at birth on a turn frame
            force = ('mem', float(cu), float(cv), s)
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
            sl_ = strong if not turn else int(kt.tg > 0 and strong and mean32(scs[sel4]) >= kt.tg * self.cte)
            if l in par:
                c = self.chains[par[l]]; k = c['k']
                fu, fv = (cx - c['cu']) / k, (cy - c['cv']) / k
                if math.hypot(c['fu'], c['fv']) <= STILL_PX or fu * c['fu'] + fv * c['fv'] > 0:
                    hits = c['hits'] + 1; trv = c['trv'] + math.hypot(fu, fv) * k
                else:
                    hits = 1; trv = math.hypot(fu, fv) * k
                ns = (c.get('ns', 0) if hits > 1 else 0) + strong
                nsl = (c.get('nsl', 0) if hits > 1 else 0) + sl_
                new.append(dict(cu=cx, cv=cy, fu=fu, fv=fv, hits=hits, trv=trv, k=0, age=0, seen=True, ns=ns, nsl=nsl))
            else:
                new.append(dict(cu=cx, cv=cy, fu=0.0, fv=0.0, hits=1, trv=0.0, k=0, age=0, seen=True, ns=strong, nsl=sl_))
        for j, c in enumerate(self.chains):
            if j not in used and c['age'] + 1 <= self.gap:
                c = dict(c); c['age'] += 1; c['seen'] = False
                new.append(c)
        self.chains = new
        if force is None and not trk.tracking:
            st = [c for c in self.chains if c['seen'] and c['hits'] >= STEADY_HITS and c['trv'] >= STEADY_TRAVEL and c.get('ns', 0) >= self.cns]
            st2 = [c for c in st if c.get('nsl', 0) >= kt.s]
            if st and not st2 and kt.x > 0 and self.mem is not None and self.mem['mask'].any():
                # X: re-acquire the target trusted before the turn (lost during it): chain on / near its carried memory mask
                md = dil(self.mem['mask'], int(2 * kt.x) | 1) > 0
                ex = [c for c in st if md[min(md.shape[0] - 1, max(0, int(c['cv']))), min(md.shape[1] - 1, max(0, int(c['cu'])))]]
                if ex: st2 = ex; kt.n['chain_mem_exempt'] += 1
            if st:
                kt.n['chain_raw'] += 1
                if not st2: kt.n['chain_held'] += 1
            if st2:
                b = max(st2, key=lambda c: math.hypot(c['fu'], c['fv']))
                force = ('chain', b['cu'], b['cv'], None)
    if force is not None:
        trk.set_force(force[1], force[2], 3.0); self.forced = force
    return no
