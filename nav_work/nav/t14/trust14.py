"""t14/trust14.py: design 055 T14 = t13d/trust13d.py + long trust window (LW) + post-lock slide guard (HLD). Flags default off
(module = trust13d exactly when LW=0 and HLD=0; FEAT=1 only writes a feature log and changes nothing).

LW=lw:NW:ZT[:OBS[:MEM[:EK]]]   "observe ~W before locking" (user idea, T14)
  A new lock starts in OBSERVE (untrusted). It is not trusted by a single strong net frame any more (c3: 1 epi frame within 3).
  Each net frame of the window adds evidence from the lock's region (object mask at net resolution):
    e   epi mean on the blob (independent-motion evidence, as c3),
    w   whole-region share: fraction of the object mask whose epi >= TE (a mover breaks the static geometry over its whole
        body; an occlusion edge of a near mover sweeping a static neighbour lights only a thin edge),
    d   camera-compensated displacement of the lock point since the previous net frame (camera step from the homographies).
  At the NW-th net frame of the lock the window score
    Z = 1.0 * frac(e >= TE) + 1.0 * min(1, mean w / 0.5) + 1.0 * straightness + 1.0 * min(1, travel / (8 px * NW/3))
    (straightness = |sum d| / sum |d|, travel = |sum d|; frames without a measured blob are unknown and not scored)
  decides: Z >= ZT -> trusted (locked), else dropped with the c3 ban. Early drop as c3: no strong frame within EK net
  frames (default 3; 0 = off). No component is a gate by itself.
  OBS=1: while observing, the output state is 'observe' (head may look at it; not a lock for scoring / navigation).
  MEM=1: an appearance-matched memory relock also goes through the window (c3: trusted at once).
HLD=h:AT:N[:WT]   post-lock slide guard (appearance of the whole outline + whole-region motion)
  For a trusted lock, per net frame: a = appearance mean LLR of the whole object mask under the lock's own table (learned on
  trusted frames), w = share of the object mask with epi >= TE. Slide evidence s = [a < AT] + 0.5 [w < WT] (a frame without
  a = unknown, s = 0). Sum of s over the last N net frames >= N -> the lock is dropped ('slide'); the remembered target
  (SHOLD memory) is the mask of the last frame with a >= AT (carried by the camera) with the lock's table, so the true target
  is relocked by appearance. (T14 c3 feature log: object-mask area ratio and step ratio do not separate slides, AUC ~0.4-0.5;
  appearance a AUC ~0.8.)
"""
import math, json, os
import numpy as np
import app_g
import vpy
import trust13d
from trust13d import *  # noqa


def _hmul(A, B):
    return A @ B


class Trust(trust13d.Trust):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        lw = os.environ.get('LW', '0'); self.lw = lw != '0'
        if self.lw:
            p = lw.split(':'); assert p[0] == 'lw', lw
            self.lw_n = int(p[1]); self.lw_z = float(p[2])
            self.lw_obs = len(p) > 3 and p[3] == '1'; self.lw_mem = len(p) > 4 and p[4] == '1'
            self.lw_ek = int(p[5]) if len(p) > 5 else 3
            assert self.on, 'LW needs TRUST'
        hl = os.environ.get('HLD', '0'); self.hld = hl != '0'
        if self.hld:
            p = hl.split(':'); assert p[0] == 'h', hl
            self.h_at = float(p[1]); self.h_n = int(p[2]); self.h_wt = float(p[3]) if len(p) > 3 else 0.0; self.h_ban = len(p) > 4 and p[4] == '1'
        self.flog = None; self.rid = -1; self.lock_ser = 0
        self.Hacc = np.eye(3); self.prev_pt = None; self.prev_o4 = None
        self.win = []; self.hl_s = []; self.good = None
        self.n_lw = {'trust': 0, 'drop': 0, 'early': 0, 'slide': 0}

    def open_log(self, path):
        self.flog = open(path, 'w')

    def pre(self, trk, no, scs, rgb, Hm, fr):
        self.rid += 1
        self.Hacc = np.asarray(Hm, float) @ self.Hacc
        if self.good is not None: self.good[2] = np.asarray(Hm, float) @ self.good[2]
        return super().pre(trk, no, scs, rgb, Hm, fr)

    # ------------------------------------------------------------------ per net-frame lock features
    def _feat(self, trk, u, v, no, scs, rgb):
        """features of the current lock on a net frame (camera step Hacc since the previous net frame)"""
        om = trk.object_mask
        f = dict(e=None, w=None, dx=None, dy=None, a=None, area=0, ious=None, iouh=None)
        if om is None or no is None or scs is None:
            return f
        o4 = om[::4, ::4] > 0; m4 = np.asarray(no['mask'])[::4, ::4] > 0; ob = o4 & m4
        f['area'] = int(o4.sum())
        if int(ob.sum()) >= MINPX: f['e'] = mean32(scs[ob])
        if f['area'] >= MINPX: f['w'] = float((scs[o4] >= self.te).mean())
        if self.prev_pt is not None and u is not None:
            pu, pv = car(self.Hacc, self.prev_pt[0], self.prev_pt[1])
            f['dx'] = float(u) - pu; f['dy'] = float(v) - pv
        if self.prev_o4 is not None and f['area'] >= MINPX:
            S = np.diag([0.25, 0.25, 1.0]); Hs = S @ self.Hacc @ np.linalg.inv(S)
            pc = warp(self.prev_o4.astype(np.uint8), Hs) > 0
            inter = int((pc & o4).sum()); uni = int((pc | o4).sum()); f['ious'] = inter / max(uni, 1)
            if f['dx'] is not None:
                sx, sy = int(round(f['dx'] / 4)), int(round(f['dy'] / 4))
                sh = np.zeros_like(pc); H4, W4 = pc.shape
                ys0, ys1 = max(0, sy), min(H4, H4 + sy); xs0, xs1 = max(0, sx), min(W4, W4 + sx)
                if ys1 > ys0 and xs1 > xs0: sh[ys0:ys1, xs0:xs1] = pc[ys0 - sy:ys1 - sy, xs0 - sx:xs1 - sx]
                f['iouh'] = int((sh & o4).sum()) / max(int((sh | o4).sum()), 1)
        L = self.app_table() if self.trusted else (self.mem['L'] if self.mem is not None else None)
        if L is not None:
            sl = (om[::2, ::2] > 0)
            if int(sl.sum()) >= app_g.MINPX: f['a'] = app_score(L, rgb, sl)
        return f

    def _zscore(self):
        W = self.win; ek = [x for x in W if x['e'] is not None]
        fe = sum(1 for x in ek if x['e'] >= self.te) / len(ek) if ek else 0.0
        ws = [x['w'] for x in W if x['w'] is not None]; fw = min(1.0, (sum(ws) / len(ws)) / 0.5) if ws else 0.0
        ds = [(x['dx'], x['dy']) for x in W if x['dx'] is not None]
        sx = sum(d[0] for d in ds); sy = sum(d[1] for d in ds); sl = sum(math.hypot(*d) for d in ds)
        st = math.hypot(sx, sy) / sl if sl > 1e-6 else 0.0
        tv = min(1.0, math.hypot(sx, sy) / (8.0 * max(1, self.lw_n) / 3.0))
        return fe + fw + st + tv, (fe, fw, st, tv)

    def _drop(self, trk, why):
        om = trk.object_mask
        if om is not None and self.ban_n > 0 and why != 'slide':
            self.ban = dil((om > 0).astype(np.uint8), 9); self.ban_left = self.ban_n
        if why == 'slide' and self.h_ban and om is not None:
            # HLD B=1: the part the lock slid onto (current mask outside the last good target mask) is banned like an untrusted lock
            gm = warp(self.good[0], self.good[2]) if self.good is not None else np.zeros_like(om)
            bm = ((om > 0) & ~(dil(gm, 9) > 0)).astype(np.uint8)
            if bm.any(): self.ban = dil(bm, 9); self.ban_left = self.ban_n
        if why == 'slide' and self.mem_on:
            if self.good is not None:
                self.mem = dict(mask=warp(self.good[0], self.good[2]), L=self.good[1], left=self.life)
            elif self.last_tr is not None:
                self.mem = dict(mask=self.last_tr[0], L=self.last_tr[1], left=self.life)
            self.last_tr = None; self.good = None
        trk.force_drop('untrusted' if why != 'slide' else 'slide')
        self.prev_track = False; self.prev_path = ''; self.last_kin = None

    def post(self, trk, st, u, v, half, no, scs, rgb, fr):
        if self.lw:   # the parent never trusts by count nor drops; the window below decides
            self.ns_need = 10 ** 9; self.kmax = 10 ** 9
        was_tr = self.prev_track; prev_path = self.prev_path
        st, u, v, half, info = super().post(trk, st, u, v, half, no, scs, rgb, fr)
        tracking = st == 'track' and not (info and info[-1] == 'hold')
        newl = tracking and (not was_tr or trk.lock_path != prev_path)
        if newl:
            self.lock_ser += 1; self.win = []; self.hl_s = []; self.good = None
            self.prev_pt = None; self.prev_o4 = None; self.Hacc = np.eye(3)
            if self.lw and self.lw_mem and self.trusted and trk.lock_path.startswith('mem@'): self.trusted = False
        if not tracking:
            self.prev_pt = None; self.prev_o4 = None
            return st, u, v, half, info
        if no is None:
            if self.lw and self.lw_obs and not self.trusted: st = 'observe'
            return st, u, v, half, info
        f = self._feat(trk, u, v, no, scs, rgb)
        act = None
        if self.lw and not self.trusted:
            self.win.append(f)
            nn = len(self.win)
            if self.lw_ek > 0 and nn >= self.lw_ek and self.ns == 0:
                act = 'early'
            elif nn >= self.lw_n:
                z, comp = self._zscore()
                if z >= self.lw_z: self.trusted = True; act = 'trust'
                else: act = 'drop'
        elif self.hld and self.trusted:
            act = self._hold_check(f, trk.object_mask)
        if self.flog is not None:
            self.flog.write(json.dumps(dict(r=self.rid, L=self.lock_ser, n=self.n_net, tr=int(self.trusted), p=trk.lock_path[:4], ns=self.ns,
                                            u=None if u is None else round(float(u), 1), v=None if v is None else round(float(v), 1),
                                            **{k: (round(x, 3) if isinstance(x, float) else x) for k, x in f.items()}, act=act)) + '\n')
        om = trk.object_mask
        self.prev_pt = (float(u), float(v)) if u is not None else None
        self.prev_o4 = (om[::4, ::4] > 0) if om is not None else None
        self.Hacc = np.eye(3)
        if act in ('early', 'drop', 'slide'):
            self.n_lw[act] += 1
            self._drop(trk, act)
            return 'acquire', None, None, 0, (info or []) + [act]
        if act == 'trust': self.n_lw['trust'] += 1
        if self.lw and self.lw_obs and not self.trusted: st = 'observe'
        return st, u, v, half, info

    def _hold_check(self, f, om):
        """HLD slide evidence on a trusted lock's net frame -> 'slide' or None"""
        if f['a'] is None:
            sk = 0.0
        else:
            sk = float(f['a'] < self.h_at) + (0.5 if (self.h_wt > 0 and f['w'] is not None and f['w'] < self.h_wt) else 0.0)
            if f['a'] >= self.h_at and om is not None and self.mem_on:
                self.good = [(om > 0).astype(np.uint8), self.app_table(), np.eye(3)]
        self.hl_s.append(sk); self.hl_s = self.hl_s[-self.h_n:]
        return 'slide' if len(self.hl_s) >= self.h_n and sum(self.hl_s) >= self.h_n else None
