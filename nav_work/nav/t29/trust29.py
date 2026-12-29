"""t29/trust29.py: design 055 T29 = t28/trust28.py (c3m3 with MEARN/MFAIL/MUNK set; T28 flags off) + one "strong" judgement for all
three birth routes (tracker's own lock trust, ACQ chain strong hits, SHOLD memory MUNK test / relock trust, ban override).
All T29 flags default off; off = trust28 = c3m3 (scs passed through untouched).

How: every strong test in the trust code is `mean(epi on the blob) >= TE` (chain: >= CTE = TE). T29 hands the trust code a calibrated
epi map scs' = scs * TE / thr(blob): a blob is strong iff its mean epi >= thr(blob), for every route at once.
  thr(blob) = max(TE, NUQ * q99) * exp(lam(blob))
  q99   = the frame's noise unit: p99 of epi outside the raw net mask (how much the still scene itself "moves" from camera-step error);
  lam   = ToF evidence on the blob (cells of the newest ToF rows projected into the blob; none = unknown = 0):
          flat  (>= FN Floor cells and no hit inside: the blob's directions meet the floor plane = no solid there)  -> + TF
          still (hit cells consistent with earlier ToF frames under the known head motion, none 'free before')      -> + TS
          moved (a hit cell whose place was free space 0.2-0.6 s before)                                            -> - TM
  no single cue vetoes: a blob with very high epi stays strong on a ToF-flat place; a ToF-moved blob needs less epi.
Flags: NUQ=a (0 off) [NUQR=deg: only when the camera turned more than deg this frame], TOFV=TF:TS:TM[:FN] (0 off; ln factors; flat = >= FN floor cells, no hit), T29LOG=1 (read-only log of every lock's trust-window frames and
every chain force with cues, OUTD/TAG.t29_SUF.jsonl).
ToF source: offline t29/tof29.rec(tag) from the nav log; live: set TR.tofsrc = object with .Tf (same arrays) (see trk_live29).
"""
import math, os, sys, json
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t28'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t29')
import numpy as np, cv2
import trust28
from trust28 import *  # noqa
from trust13d import mean32, MINPX
import tof29


class _Null:
    def write(self, *a): pass

    def close(self): pass


class Trust(trust28.Trust):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        env = os.environ.get
        self.nuq = float(env('NUQ', '0')); self.nuqr = float(env('NUQR', '0'))   # NUQR: noise rule only when the camera turned > NUQR deg this frame (or unknown)
        tv = env('TOFV', '0'); self.tofv = None if tv == '0' else [float(x) for x in tv.split(':')]
        self.fn = int(self.tofv[3]) if (self.tofv is not None and len(self.tofv) > 3) else 1   # flat needs >= FN floor cells and no hit
        self.t29log = env('T29LOG', '0') == '1'
        self.on29 = self.nuq > 0 or self.tofv is not None
        self.Tf = None; self.K29 = None; self.lg = None
        self._cal = None; self.n29 = {'frames': 0, 'tof_frames': 0, 'flat': 0, 'still': 0, 'moved': 0}
        self.fctx = None
        if self.t29log:
            self.t28 = True   # pre28 path (decisions identical to pre27; T28 CHLOG check) so chain hits / forces reach the T29 log
            if self.ch is None: self.ch = _Null()

    # ------------------------------------------------------------------ ToF per frame
    def open_t29(self, path):
        self.lg = open(path, 'w')

    def close_t29(self):
        if self.lg is not None: self.lg.close()

    def _tof_cells(self, fr):
        """cells of the newest 2 ToF rows projected into this camera -> list of (u4, v4, cls, label) at quarter res;
        label: 1 still, -1 moved, 0 unknown (hits / floor only)"""
        if self.Tf is None or fr is None or fr.get('Rc') is None: return None
        Tf = self.Tf; k = tof29.row_at(Tf, fr['sim_t'])
        if k < 0: return None
        out = []
        for kk in (k - 1, k):
            if kk < 0 or fr['sim_t'] - Tf['t'][kk] > 0.25: continue
            u, v, z, ok = tof29.cells_px(Tf, kk, fr['Rc'], fr['C'], self.K29)
            for j in np.where(ok)[0]:
                c = int(Tf['cls'][kk, j]); lab = 0
                if c == 2 and kk == k:
                    a, b = tof29.still_score(Tf, kk, j); lab = -1 if b > 0 else (1 if a > 0 else 0)
                out.append((u[j] / 4.0, v[j] / 4.0, c, lab, float(Tf['rng'][kk, j])))
        return out

    def blob_tof(self, sel4, cells, dil=1):
        """ToF evidence for a quarter-res blob -> dict(nc, nf, nh, nd, ns, nm, dmin)"""
        ev = dict(nc=0, nf=0, nh=0, nd=0, ns=0, nm=0, dmin=None)
        if not cells: return ev
        H, W = sel4.shape
        for (u, v, c, lab, r) in cells:
            ui, vi = int(u), int(v)
            if not sel4[max(0, vi - dil):min(H, vi + dil + 1), max(0, ui - dil):min(W, ui + dil + 1)].any(): continue
            ev['nc'] += 1
            if c == 1: ev['nf'] += 1
            elif c == 2:
                ev['nh'] += 1; ev['dmin'] = r if ev['dmin'] is None else min(ev['dmin'], r)
                if lab > 0: ev['ns'] += 1
                elif lab < 0: ev['nm'] += 1
            elif c == 3: ev['nd'] += 1
        return ev

    def lam(self, ev):
        """ToF log factor for a blob (0 = unknown / no ToF variant)"""
        if self.tofv is None or ev['nc'] == 0: return 0.0
        TF, TS, TM = self.tofv[:3]
        if ev['nm'] > 0: return -TM
        if ev['nf'] >= self.fn and ev['nh'] == 0: return TF
        if ev['ns'] > 0 and ev['ns'] >= ev['nh'] - ev['ns']: return TS
        return 0.0

    def _frame29(self, no, scs, fr):
        """per net frame: q99, rot, projected ToF cells, quarter-res components with their ToF evidence; calibrated scs' (variants)"""
        c = {}
        rm = np.asarray(self.nraw_m)[::4, ::4] > 0 if getattr(self, 'nraw_m', None) is not None else None
        o = scs[~rm] if rm is not None else scs.ravel()
        c['q99'] = float(np.percentile(o, 99)) if o.size else 0.0
        R = None
        if fr is not None: R = fr['rel'] if (fr.get('rel') is not None and not fr.get('gap', False)) else None
        else: R = getattr(self, 'rel_now', None)
        c['rot'] = None if R is None else float(np.degrees(np.arccos(np.clip((np.trace(np.asarray(R, float)) - 1) / 2, -1, 1))))
        c['cells'] = self._tof_cells(fr if fr is not None else getattr(self, 'fr29', None))   # live: fr=None -> per-frame pose hook TR.fr29
        m4 = (np.asarray(no['mask'])[::4, ::4] > 0).astype(np.uint8)
        nl, lab4 = cv2.connectedComponents(m4, connectivity=8)
        c['lab4'] = lab4; c['ev'] = {}; c['lam'] = {}
        if c['cells']:
            self.n29['tof_frames'] += 1
            for l in range(1, nl):
                ev = self.blob_tof(lab4 == l, c['cells']); c['ev'][l] = ev; c['lam'][l] = self.lam(ev)
        base = max(self.te, self.nuq * c['q99']) if (self.nuq > 0 and (c['rot'] is None or c['rot'] > self.nuqr)) else self.te
        c['base'] = base
        if self.on29:
            f = np.full(scs.shape, np.float32(self.te / base), np.float32)
            for l, lm in c['lam'].items():
                if lm != 0.0: f[lab4 == l] = np.float32(self.te / (base * math.exp(lm)))
            c['scs'] = (scs * f).astype(np.float32)
        self.n29['frames'] += 1
        return c

    # ------------------------------------------------------------------ hooks
    def pre(self, trk, no, scs, rgb, Hm, fr):
        self.fctx = None
        if (self.on29 or self.t29log) and no is not None and scs is not None:
            self.fctx = self._frame29(no, scs, fr); self._scs_in = scs
            if self.on29: scs = self.fctx['scs']
        self._n_force0 = dict(self.n_force)
        return super().pre(trk, no, scs, rgb, Hm, fr)

    def post(self, trk, st, u, v, half, no, scs, rgb, fr):
        c = self.fctx
        scs_raw = scs
        if c is not None and self.on29 and scs is not None: scs = c['scs']
        pre = None
        if self.t29log and c is not None and st == 'track' and trk.object_mask is not None:
            om = trk.object_mask; m4 = np.asarray(no['mask'])[::4, ::4] > 0; ob = (om[::4, ::4] > 0) & m4
            newl = (not self.prev_track or trk.lock_path != self.prev_path)
            pre = dict(newl=newl, ob=ob, n_net0=0 if newl else self.n_net, tr0=False if newl else self.trusted)
        out = super().post(trk, st, u, v, half, no, scs, rgb, fr)
        if pre is not None and (pre['n_net0'] < self.kmax or not pre['tr0']):
            ob = pre['ob']; e = mean32(scs_raw[ob]) if int(ob.sum()) >= MINPX else None
            ev = self.blob_tof(ob, c['cells']) if c['cells'] else dict(nc=0)
            r = dict(i=int(fr['i']) if fr is not None else None, path=trk.lock_path if out[0] == 'track' else None, kind=self.lock_kind,
                     newl=int(pre['newl']), nn=self.n_net, ns=self.ns, tr=int(self.trusted), tr0=int(pre['tr0']), drop=int(out[0] != 'track'),
                     e=None if e is None else round(e, 3), q99=round(c['q99'], 3), rot=None if c['rot'] is None else round(c['rot'], 2),
                     tof=ev, lam=self.lam(ev) if self.tofv is not None else None, n4=int(ob.sum()),
                     forced=None if self.forced is None else self.forced[0])
            self.lg.write(json.dumps(r) + '\n')
        return out

    # chain hits keep their ToF evidence (logging) - trust28._bfeat is the non-CHLOG variant path
    def _bfeat(self, l, lab, stats, cents, no, scs, fc, strong):
        r = super()._bfeat(l, lab, stats, cents, no, scs, fc, strong)
        c = self.fctx
        if self.t29log and c is not None:
            sel4 = lab[::4, ::4] == l
            if sel4.any():
                r['e0'] = round(mean32(self._scs_in[sel4]), 3); r['q'] = round(c['q99'], 3); r['rt'] = None if c['rot'] is None else round(c['rot'], 2)
                if c['cells']: ev = self.blob_tof(sel4, c['cells']); r['tf'] = [ev['nc'], ev['nf'], ev['nh'], ev['ns'], ev['nm'], ev['dmin']]
        return r

    def _log_chain(self, b, st, comps, rgb, scs, fr):
        if self.lg is not None:
            self.lg.write(json.dumps(dict(chain=1, i=int(fr['i']) if fr is not None else None, hits=b['hits'], ns=b.get('ns'),
                                          h=[{k: x.get(k) for k in ('i', 's', 'e0', 'q', 'rt', 'tf')} for x in b.get('h', [])][-6:])) + '\n')
        if not isinstance(self.ch, _Null): super()._log_chain(b, st, comps, rgb, scs, fr)
