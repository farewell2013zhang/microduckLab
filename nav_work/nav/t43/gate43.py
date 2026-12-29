"""t43/gate43.py: design 055 T43 lock gate from colour-edge motion evidence (emo43). Online-capable (past frames only).

EMO=g:MF:NMIN:B:KM:PEND:T:NST[:BAN_S:BAN_DEG:BAN_M]
  frame verdict (verdict()): 'move' if some lag has >= NMIN moving pieces and moving weight share >= MF; 'still' if some lag has >= 3 still
  pieces, moving share < MF/2 and still-edge orientation spread >= 0.08 (aperture); lock box at the image border / near (< 0.45 m floor
  depth or > 25 % of the image) / no colour edges / occluder lines / parallax-wide / one orientation -> cannot tell (never evidence of still).
  (1) birth verification (B > 0 frames): every new lock id (any route) is PENDING until KM 'move' frames; PEND strict = hidden while pending,
      lean = hidden only while it has >= 2 'still' frames and no move. At age B: >= 2 'still' frames and < KM 'move' -> REJECTED (hidden,
      tracker drop next frame, ban); else cannot tell -> reported as now.
  (3) lock life (T > 0 frames): a reported lock with < KM 'move' frames since birth and >= NST 'still' frames by age T is ENDED (drop + ban).
      A verified lock (>= KM move frames) is never touched (the 3 s stopped hold stays as it is).
  Ban: world direction within BAN_DEG (6) OR floor foot point within BAN_M (0.3 m) of a rejected / ended lock, for BAN_S (3 s): a new lock
  there is rejected at once (hidden + dropped).
  Evidence is computed only while needed (pending, or unverified with T > 0)."""
import math
import numpy as np

P_DEF = dict(MF=0.3, NMIN=2, CMIN=0.08, NS=3, LAGS=(0, 1, 2, 3), NEAR=0.45, AREA=0.25, LAGREE=1, NBG=0)
LF = dict(Wm=0, Ws=1, Wwide=2, Wom=3, Wos=4, nm=5, ns=6, cs=7, ca=8, tm=9, nbg=10, ngood=11, wid=12)


def verdict(r, p=P_DEF):
    """one tracked frame record (dict with 'ev', 'fd') -> ('move'|'still'|None, reason). reason for None:
    nomask / out / near / nocon / occ / wide / aper / mixed / nolag"""
    ev = r.get('ev')
    if ev is None: return None, 'nomask'
    if ev.get('border', 0) >= 1: why = 'out'
    elif (r.get('fd') is not None and r['fd'] < p['NEAR']) or ev.get('area', 0) > p['AREA']: why = 'near'
    else: why = None
    lags = ev.get('lags')
    if not lags: return None, why or 'nocon'
    best_still = None; anyl = False; agg = np.zeros(5); nfire = 0
    for k in p['LAGS']:
        x = lags[k] if k < len(lags) else None
        if x is None: continue
        if x[LF['nbg']] < p['NBG']: continue      # camera compensation not checkable on the background -> this lag cannot tell
        anyl = True; agg += np.array(x[:5])
        Wm, Ws = x[0], x[1]; fr = Wm / max(Wm + Ws, 1e-6)
        if x[LF['nm']] >= p['NMIN'] and fr >= p['MF']: nfire += 1
        if x[LF['ns']] >= p['NS'] and fr < 0.5 * p['MF'] and x[LF['cs']] >= p['CMIN']: best_still = k
    if nfire >= p['LAGREE']: return 'move', None
    if not anyl: return None, why or ('nolag' if lags else 'nocon')
    if why is not None: return None, why
    if nfire > 0: return None, 'mixed'
    if best_still is not None: return 'still', None
    Wm, Ws, Wwide, Wom, Wos = agg
    if Wm + Ws + Wwide + Wom + Wos < 1: return None, 'nocon'
    if Wom + Wos > Wm + Ws + Wwide: return None, 'occ'
    if Wwide > Wm + Ws: return None, 'wide'
    if Ws > 0 and Wm / max(Wm + Ws, 1e-6) < 0.5 * p['MF']: return None, 'aper'
    return None, 'mixed'


class Gate:
    NSB = 2

    def __init__(self, spec, emo):
        a = spec.split(':'); assert a[0] == 'g', spec
        self.p = dict(P_DEF); self.p['MF'] = float(a[1]); self.p['NMIN'] = int(a[2])
        if len(a) > 11: self.p['LAGREE'] = int(a[11]); self.p['NBG'] = int(a[12])
        self.B = int(a[3]); self.KM = int(a[4]); self.pend = a[5]; self.T = int(a[6]); self.NST = int(a[7])
        self.ban_s = float(a[8]) if len(a) > 8 else 3.0; self.ban_deg = float(a[9]) if len(a) > 9 else 6.0; self.ban_m = float(a[10]) if len(a) > 10 else 0.3
        self.emo = emo; self.bans = []   # (t, world dir unit vec, foot xy or None)
        self.cur = None   # dict(id, nm, ns, st: pend|ok|ver|rej)
        self.n = dict(births=0, ver=0, unk=0, rej=0, end=0, banned=0, hidden=0)

    def need(self, lock_id):
        c = self.cur
        if c is None or c['id'] != lock_id: return True
        return c['st'] == 'pend' or (c['st'] == 'ok' and self.T > 0)

    def _geo(self, u, v, bb, normal, height):
        em = self.emo.em; K = em.K
        d = np.array([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], 1.0]); w = em.R @ d; w = w / np.linalg.norm(w)
        foot = None
        if bb is not None and normal is not None:
            df = np.array([(0.5 * (bb[0] + bb[2]) - K[0, 2]) / K[0, 0], (bb[3] - K[1, 2]) / K[1, 1], 1.0]); nd = float(df @ np.asarray(normal, float))
            if nd > 1e-3:
                X = df * (float(height) / nd)
                if math.hypot(X[0], X[2]) < 6.0: foot = (em.C + em.R @ X)[:2]
        return w, foot

    def _ban(self, t, u, v, bb, normal, height):
        if u is None: return
        w, f = self._geo(u, v, bb, normal, height); self.bans.append((t, w, f))

    def _banned(self, t, u, v, bb, normal, height):
        self.bans = [b for b in self.bans if t - b[0] < self.ban_s]
        if not self.bans or u is None: return False
        w, f = self._geo(u, v, bb, normal, height); cd = math.cos(math.radians(self.ban_deg))
        for _, bw, bf in self.bans:
            if float(bw @ w) >= cd: return True
            if f is not None and bf is not None and float(np.hypot(*(f - bf))) <= self.ban_m: return True
        return False

    def frame(self, i, t, track, lock_id, age, ev, fd, w, u, v, bb, normal, height, Rc=None):
        """-> report this frame's lock (bool); sets emo.drop_next on reject / end"""
        if not track:
            self.cur = None; return False
        c = self.cur
        if c is None or c['id'] != lock_id:
            self.n['births'] += 1
            c = self.cur = dict(id=lock_id, nm=0, ns=0, st='pend' if self.B > 0 else 'ok')
            if self._banned(t, u, v, bb, normal, height):
                c['st'] = 'rej'; self.n['banned'] += 1; self.emo.drop_next = True; self.n['hidden'] += 1; return False
        if c['st'] == 'rej':
            self.emo.drop_next = True; self.n['hidden'] += 1; return False
        if c['st'] == 'pend' or (c['st'] == 'ok' and self.T > 0):
            vd, _ = verdict(dict(ev=ev, fd=fd), self.p)
            if vd == 'move': c['nm'] += 1
            elif vd == 'still': c['ns'] += 1
        if c['st'] == 'pend':
            if c['nm'] >= self.KM:
                c['st'] = 'ver'; self.n['ver'] += 1; return True
            if age >= self.B:
                if c['ns'] >= self.NSB:
                    c['st'] = 'rej'; self.n['rej'] += 1; self.emo.drop_next = True; self._ban(t, u, v, bb, normal, height); self.n['hidden'] += 1; return False
                c['st'] = 'ok'; self.n['unk'] += 1; return True
            hide = True if self.pend == 'strict' else c['ns'] >= self.NSB
            if hide: self.n['hidden'] += 1
            return not hide
        if c['st'] == 'ok' and self.T > 0:
            if c['nm'] >= self.KM: c['st'] = 'ver'; return True
            if age >= self.T and c['ns'] >= self.NST:
                c['st'] = 'rej'; self.n['end'] += 1; self.emo.drop_next = True; self._ban(t, u, v, bb, normal, height); self.n['hidden'] += 1; return False
        return True

    def stats(self):
        return dict(self.n)
