"""t18/trust18.py: design 055 T18 = t17/trust17.py (c3 + T16/T17 flags, all off) + trust decay. Flag default off; off = trust17.
DEC=d:N[:MS]  trust is not lifelong (T17 f3994: a static box re-locked by memory stayed trusted for 89 net frames with 0 strong).
  - decay: a trusted lock whose last N MEASURABLE net frames (blob measured, epi known) had no strong frame becomes untrusted
    again: its counters restart, so (c3: NS=1 in KMAX=3 net frames) it must earn a strong frame again or it is dropped
    'untrusted' (+ ban). Its mask is not remembered (last_tr cleared) and its CONF confidence is cleared.
  - memory only from earned locks: a lock with < MS strong frames in its life (default 2; a memory relock trusted by appearance
    starts at 0) never becomes the remembered target and does not erase the memory that existed before it.
Unmeasurable net frames (no mask / too small) = cannot tell = not counted either way.
"""
import os, sys
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t17')
import trust17
from trust17 import *  # noqa


class Trust(trust17.Trust):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        d = os.environ.get('DEC', '0'); self.dec = d != '0'
        self.d_n, self.d_ms = 10 ** 9, 0
        if self.dec:
            p = d.split(':'); assert p[0] == 'd', d
            self.d_n = int(p[1]); self.d_ms = int(p[2]) if len(p) > 2 else 2
            self.t17 = True   # trust17.post path (lock_conf bookkeeping); with no T17 gate on it is c3 (FEAT17=1 0 diffs, T17)
        self.ns_life = 0; self.nostr = 0
        for kk in ('dec', 'mem_skip', 'mem_keep'): self.n_lw[kk] = 0

    def post(self, trk, st, u, v, half, no, scs, rgb, fr):
        if not self.dec:
            return super().post(trk, st, u, v, half, no, scs, rgb, fr)
        was_tr = self.prev_track; prev_path = self.prev_path
        ns0, kn0, mem0 = self.ns, self.n_known, self.mem
        st, u, v, half, info = super().post(trk, st, u, v, half, no, scs, rgb, fr)
        hold = bool(info) and info[-1] == 'hold'
        tracking = st == 'track' and not hold
        if not tracking:
            return st, u, v, half, info
        newl = not was_tr or trk.lock_path != prev_path
        if newl:
            ds, dk = self.ns, self.n_known; self.ns_life = 0; self.nostr = 0
        else:
            ds, dk = self.ns - ns0, self.n_known - kn0
        self.ns_life += max(ds, 0)
        if self.trusted and no is not None:
            if ds > 0: self.nostr = 0
            elif dk > 0: self.nostr += 1
            if self.nostr >= self.d_n:
                self.trusted = False; self.n_net = 0; self.ns = 0; self.n_known = 0; self.nostr = 0
                self.lock_conf = False; self.last_tr = None; self.n_lw['dec'] += 1
                info = list(info) + ['dec']
        if self.ns_life < self.d_ms:
            if self.last_tr is not None: self.n_lw['mem_skip'] += 1
            self.last_tr = None
            if self.mem is None and mem0 is not None and mem0['left'] > 0:
                self.mem = mem0; self.n_lw['mem_keep'] += 1
        return st, u, v, half, info
