"""t30/trust30.py: design 055 T30 = t29/trust29.py + two noise-unit rule variants. All T30 flags default off; off = trust29 (0-diff).

NUD=1|2 (needs NUQ>0): "delay trust". On a tracker net frame of the current lock during a fast turn (rot > NUQR or unknown) where the
  noise rule is active (NUQ*q99 > TE) and the lock blob's calibrated epi < TE (= raw epi below NUQ*q99 [*exp(lam)]), the frame is UNKNOWN:
  it earns no trust and is not counted toward the kmax rejection window (no 'untrusted' drop / ban from it). Trust can come later from
  a strong frame at a slower turn. NUD=1: every such frame; NUD=2: only frames that would have been strong without the noise rule
  (frames with raw epi < TE stay ordinary weak frames). Chain hits / memory MUNK / ban override see the same calibrated map as NUQ
  (a hit below threshold is simply not strong now = also "not earned now", nothing is rejected by it).
NUQT=1 (needs NUQ>0): the noise threshold applies only to net blobs (quarter-res components) that the newest ToF row covers and labels
  flat (>= NUQTF floor cells, default 3, no hit) or still (hit cells consistent with earlier ToF frames); other blobs keep TE.
"""
import math, os, sys
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t29')
import numpy as np
import trust29
from trust29 import *  # noqa
from trust13d import mean32, MINPX


class Trust(trust29.Trust):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        env = os.environ.get
        self.nud = int(env('NUD', '0')); self.nuqt = env('NUQT', '0') == '1'; self.nuqtf = int(env('NUQTF', '3'))
        assert (self.nud == 0 and not self.nuqt) or self.nuq > 0, 'NUD / NUQT need NUQ'
        self.n30 = {'delay': 0, 'delay_frames_lock': 0, 'nuqt_blobs': 0, 'nuqt_off_blobs': 0}

    def _qual(self, ev):
        """ToF says flat or still (the noise rule may apply)"""
        if ev['nc'] == 0: return False
        if ev['nf'] >= self.nuqtf and ev['nh'] == 0: return True
        return ev['ns'] > 0 and ev['ns'] >= ev['nh'] - ev['ns']

    def _frame29(self, no, scs, fr):
        c = super()._frame29(no, scs, fr)
        if self.nuqt and c['base'] > self.te:
            base = c['base']; lab4 = c['lab4']
            f = np.ones(scs.shape, np.float32)
            nl = int(lab4.max())
            for l in range(1, nl + 1):
                ev = c['ev'].get(l); lm = c['lam'].get(l, 0.0)
                q = ev is not None and self._qual(ev)
                self.n30['nuqt_blobs' if q else 'nuqt_off_blobs'] += 1
                b = base if q else self.te
                if q or lm != 0.0: f[lab4 == l] = np.float32(self.te / (b * math.exp(lm)))
            c['scs'] = (scs * f).astype(np.float32)
        return c

    def post(self, trk, st, u, v, half, no, scs, rgb, fr):
        c = self.fctx
        delay = False
        if self.nud and c is not None and st == 'track' and self.on and no is not None and scs is not None \
                and c['base'] > self.te and trk.object_mask is not None:
            m4 = np.asarray(no['mask'])[::4, ::4] > 0; ob = (trk.object_mask[::4, ::4] > 0) & m4
            if int(ob.sum()) >= MINPX:
                ec = mean32(c['scs'][ob])
                if ec < self.te:
                    delay = self.nud == 1 or ec * c['base'] / self.te >= self.te   # NUD=2: strong without the noise factor
        if not delay:
            return super().post(trk, st, u, v, half, no, scs, rgb, fr)
        k0 = self.kmax; self.kmax = 10 ** 9
        try:
            out = super().post(trk, st, u, v, half, no, scs, rgb, fr)
        finally:
            self.kmax = k0
        if out[0] == 'track' and not (out[4] and out[4][-1] == 'hold') and self.prev_track and self.n_net > 0:
            self.n_net -= 1; self.n_known = max(0, self.n_known - 1); self.n30['delay'] += 1
            if out[4] and isinstance(out[4], list) and len(out[4]) >= 3: out[4][0] = self.n_net
        return out
