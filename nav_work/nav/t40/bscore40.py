"""t40/bscore40.py: design 055 T40 unified lock-birth score (all birth routes), output layer only.

BSCORE=MODEL.json:THR[:A]   gate: a new lock id is reported only once p(right) >= THR (scored at ages 0..A frames, default A 15 = 1 s);
                            never passed by age A -> hidden for its whole life. Reported locks are never re-gated.
BSCORE=log                  no gate, features only (with BSLOG).
BSLOG=path.npz              write the features of every pending frame (i, lock id, age, kind, x) at close().

Features (robot-available only; FEAT order):
  age, route chain/net/mem, trusted, strong count, hits, turn now / max 0.5 s, blob under the lock now, blob presence over 1 s,
  log blob area, epi/noise-unit log ratio (chain mean, now), log q99, world-direction rate (deg/s) and foot speed (m/s) of the lock blob
  chained back <= 1 s through the raw net blobs (integrated pose from the sensors' step), lock-point world rate since birth,
  ToF cover / flat / still / changed on the lock box (twin; none = 0), time since the last TRUSTED earlier lock, nearness to its last
  world direction and foot point.  The last-trusted memory is tracker-internal (independent of the gate), so the gate is exactly
  reproducible offline from a BSLOG run of the ungated tracker.
"""
import math, json
from collections import deque
import numpy as np, cv2

FEAT = ['age', 'r_chain', 'r_net', 'r_mem', 'trusted', 'ns', 'hits', 'turn', 'turnmax', 'blob', 'pres', 'larea', 'epic', 'epin', 'lq99',
        'wr', 'wr_k', 'fs', 'fs_k', 'wrl', 'wrl_k', 'tof_c', 'tof_f', 'tof_s', 'tof_m', 'tlast', 'near_d', 'near_f']
NF = len(FEAT)
D2R = math.pi / 180


def _ang(a, b):
    return math.degrees(math.acos(max(-1.0, min(1.0, float(a @ b)))))


class Model:
    def __init__(self, path):
        J = json.load(open(path)); self.J = J; self.type = J['type']
        if self.type == 'logit':
            self.mu = np.array(J['mu']); self.sd = np.array(J['sd']); self.w = np.array(J['w']); self.b = float(J['b'])
        else:
            self.base = float(J['base']); self.trees = J['trees']; self.lr = float(J['lr'])

    def p(self, x):
        if self.type == 'logit':
            z = float(((x - self.mu) / self.sd) @ self.w + self.b)
        else:
            z = self.base
            for (f1, t1, f2l, t2l, f2r, t2r, v) in self.trees:   # depth 2: split f1<=t1 then left (f2l,t2l) / right (f2r,t2r); v = 4 leaves
                if x[f1] <= t1: z += self.lr * (v[0] if x[f2l] <= t2l else v[1])
                else: z += self.lr * (v[2] if x[f2r] <= t2r else v[3])
        return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))


class BScore:
    def __init__(self, spec, K, tofev=None, log=None):
        a = spec.split(':')
        self.model = None if a[0] == 'log' else Model(a[0])
        self.thr = float(a[1]) if len(a) > 1 else 0.5
        self.A = int(a[2]) if len(a) > 2 else 15
        self.K = np.asarray(K, float); self.f = float(self.K[0, 0]); self.tofev = tofev
        self.R = np.eye(3); self.C = np.zeros(3); self.prev_t = None; self.turns = deque()
        self.H = deque()   # net frames: dict(t, q99, lab, dirs, foots, area, e, rad)
        self.last_id = None; self.status = None; self.age = 0; self.kind = ''; self.bdir = None; self.bt = None
        self.prevT = None; self.curT = None   # last trusted state of earlier locks / of the current lock: (t, dir, foot)
        self.log = log; self.L = {'i': [], 'id': [], 'age': [], 'kind': [], 'p': [], 'x': []}
        self.n_births = 0; self.n_pass = 0; self.n_rej = 0; self.n_hidden = 0

    # ------------------------------------------------------------------ geometry
    def _dirs(self, u, v):
        d = np.stack([(np.asarray(u, float) - self.K[0, 2]) / self.f, (np.asarray(v, float) - self.K[1, 2]) / self.f, np.ones(np.size(u))], -1)
        w = d @ self.R.T; return w / np.linalg.norm(w, axis=-1, keepdims=True), d

    def _foots(self, u, vb, normal, height):
        d = np.stack([(np.asarray(u, float) - self.K[0, 2]) / self.f, (np.asarray(vb, float) - self.K[1, 2]) / self.f, np.ones(np.size(u))], -1)
        nd = d @ np.asarray(normal, float); t = np.where(nd > 1e-3, height / np.maximum(nd, 1e-3), np.nan)
        X = d * t[:, None]; P = self.C + X @ self.R.T
        ok = np.isfinite(t) & (np.hypot(X[:, 0], X[:, 2]) < 6.0)
        return np.where(ok[:, None], P[:, :2], np.nan)

    # ------------------------------------------------------------------ per frame
    def frame(self, i, sim_t, gap, rel, stp, normal, height, track, lock_id, u, v, bb, path, tr, hits, raw=None, scs=None, Rc=None, C=None):
        """returns True = report this frame's lock (always True in log mode)"""
        t = float(sim_t) if sim_t is not None else (self.prev_t + 1 / 15 if self.prev_t is not None else 0.0)
        w = None
        if not gap and rel is not None:
            rel = np.asarray(rel, float); self.R = self.R @ rel.T; self.C = self.C - self.R @ np.asarray(stp, float)
            if self.prev_t is not None and t > self.prev_t:
                w = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(rel) - 1) / 2)))) / (t - self.prev_t)
        self.prev_t = t
        if w is not None: self.turns.append((t, w))
        while self.turns and t - self.turns[0][0] > 0.5: self.turns.popleft()
        if raw is not None and scs is not None: self._net(t, raw, scs, normal, height)
        # trusted memory (internal tracker state; never the gate)
        trusted = isinstance(tr, list) and len(tr) >= 3 and not isinstance(tr[0], str) and int(tr[2]) == 1
        if not track or lock_id != self.last_id:
            if self.curT is not None: self.prevT = self.curT
            self.curT = None
        if not track:
            self.last_id = None; self.status = None
            return False
        if lock_id != self.last_id:
            self.last_id = lock_id; self.age = 0; self.n_births += 1; self.status = 'pend'
            self.kind = tr[3] if isinstance(tr, list) and len(tr) > 3 and isinstance(tr[3], str) else str(path or '')[:3]
            self.bdir = self._dirs([u], [v])[0][0] if u is not None else None; self.bt = t
        else:
            self.age += 1
        if trusted and u is not None:
            vb = bb[3] if bb else v
            self.curT = (t, self._dirs([u], [v])[0][0], self._foots([u], [vb], normal, height)[0])
        if self.status != 'pend':
            if self.status == 'rej': self.n_hidden += 1
            return self.model is None or self.status == 'ok'
        x = self.features(t, u, v, bb, tr, hits, normal, height, Rc, C)
        p = self.model.p(x) if self.model is not None else float('nan')
        if self.log is not None:
            L = self.L; L['i'].append(i); L['id'].append(lock_id); L['age'].append(self.age); L['kind'].append(self.kind); L['p'].append(p); L['x'].append(x)
        if self.model is None:
            if self.age >= self.A: self.status = 'ok'
            return True
        if p >= self.thr: self.status = 'ok'; self.n_pass += 1; return True
        if self.age >= self.A: self.status = 'rej'; self.n_rej += 1
        self.n_hidden += 1
        return False

    def _net(self, t, raw, scs, normal, height):
        m4 = np.asarray(raw)[::4, ::4] > 0; scs = np.asarray(scs, np.float32)
        o = scs[~m4]; q99 = float(np.percentile(o, 99)) if o.size else 0.0
        nb, lab, st, cen = cv2.connectedComponentsWithStats(m4.astype(np.uint8), connectivity=8)
        area = st[:, cv2.CC_STAT_AREA].astype(float)
        e = np.bincount(lab.ravel(), scs.ravel(), minlength=nb) / np.maximum(area, 1)
        keep = np.nonzero(area >= 4)[0]; keep = keep[keep > 0]
        rec = dict(t=t, q99=q99, lab=lab, idx=keep, area=area[keep], e=e[keep])
        if len(keep):
            cu = cen[keep, 0] * 4 + 1.5; cv = cen[keep, 1] * 4 + 1.5; vb = (st[keep, cv2.CC_STAT_TOP] + st[keep, cv2.CC_STAT_HEIGHT]) * 4.0
            rec['dirs'] = self._dirs(cu, cv)[0]; rec['foots'] = self._foots(cu, vb, normal, height)
            rec['rad'] = np.degrees(np.sqrt(area[keep] * 16 / math.pi) / self.f)
        self.H.append(rec)
        while self.H and t - self.H[0]['t'] > 1.2: self.H.popleft()

    def _lockblob(self, u, v, bb):
        """index (into the latest net frame's kept blobs) of the blob under the lock box, or None"""
        if not self.H or u is None: return None
        h = self.H[-1]
        if not len(h['idx']): return None
        if bb: x0, y0, x1, y1 = bb[0] - 9, bb[1] - 9, bb[2] + 9, bb[3] + 9
        else: x0, y0, x1, y1 = u - 15, v - 15, u + 15, v + 15
        lab = h['lab']; H4, W4 = lab.shape
        a0, a1, b0, b1 = max(0, int(y0) // 4), min(H4, int(y1) // 4 + 1), max(0, int(x0) // 4), min(W4, int(x1) // 4 + 1)
        if a1 <= a0 or b1 <= b0: return None
        c = np.bincount(lab[a0:a1, b0:b1].ravel(), minlength=lab.max() + 1)
        c = c[h['idx']]
        if c.max() <= 0: return None
        return int(np.argmax(c))

    def features(self, t, u, v, bb, tr, hits, normal, height, Rc, C):
        x = np.zeros(NF)
        x[0] = self.age / 15.0
        x[1] = self.kind == 'chain'; x[2] = self.kind == 'net'; x[3] = self.kind == 'mem'
        if isinstance(tr, list) and len(tr) >= 3 and not isinstance(tr[0], str):
            x[4] = int(tr[2]) == 1; x[5] = min(int(tr[1]), 4) / 4.0
        x[6] = math.log1p(max(0, int(hits or 0)))
        tw = [w for (_, w) in self.turns]
        x[7] = min(np.mean(tw[-3:]) / 100, 3) if tw else 0.0; x[8] = min(max(tw) / 100, 3) if tw else 0.0
        if self.H: x[14] = math.log(self.H[-1]['q99'] + 0.05)
        k = self._lockblob(u, v, bb)
        nwin = sum(1 for h in self.H if t - h['t'] <= 1.0)
        if k is not None:
            h0 = self.H[-1]; x[9] = 1; x[11] = math.log(h0['area'][k])
            x[13] = math.log((h0['e'][k] + 0.05) / (h0['q99'] + 0.05))
            d_end = h0['dirs'][k]; d0 = d_end; f0 = h0['foots'][k]; t0 = h0['t']
            chain = [(t0, d0, f0, x[13])]; miss = 0
            for h in list(self.H)[-2::-1]:
                if t0 - h['t'] > 1.0 or miss >= 3: break
                if not len(h['idx']): miss += 1; continue
                a = np.degrees(np.arccos(np.clip(h['dirs'] @ d_end, -1, 1))); j = int(np.argmin(a))
                if a[j] <= 12.0 + h['rad'][j]:
                    d_end = h['dirs'][j]; chain.append((h['t'], d_end, h['foots'][j], math.log((h['e'][j] + 0.05) / (h['q99'] + 0.05)))); miss = 0
                else: miss += 1
            x[10] = min(1.0, len(chain) / max(nwin, 1))
            x[12] = float(np.mean([c[3] for c in chain]))
            tb, db, fb, _ = chain[-1]; span = t0 - tb
            if span >= 0.25:
                x[15] = math.log1p(_ang(d0, db) / span); x[16] = 1
                if np.isfinite(f0).all() and np.isfinite(fb).all(): x[17] = math.log1p(float(np.hypot(*(f0 - fb))) / span); x[18] = 1
        if u is not None and self.bdir is not None and self.age >= 5 and t - self.bt > 0.2:
            x[19] = math.log1p(_ang(self._dirs([u], [v])[0][0], self.bdir) / (t - self.bt)); x[20] = 1
        if self.tofev is not None and Rc is not None and u is not None:
            box = bb if bb else [u - 10, v - 10, u + 10, v + 10]
            ev = self.tofev(t, Rc, C, box)
            if ev and ev.get('nc', 0) > 0:
                x[21] = 1; x[22] = ev['nf'] >= 3 and ev['nh'] == 0; x[23] = ev['ns'] > 0 and ev['ns'] >= ev['nh'] - ev['ns']; x[24] = ev['nm'] > 0
        if self.prevT is not None:
            tl, dl, fl = self.prevT; x[25] = math.log1p(min(t - tl, 60.0))
            if t - tl <= 30 and u is not None:
                x[26] = math.exp(-_ang(self._dirs([u], [v])[0][0], dl) / 15.0)
                vb = bb[3] if bb else v; fc = self._foots([u], [vb], normal, height)[0]
                if np.isfinite(fc).all() and np.isfinite(fl).all(): x[27] = math.exp(-float(np.hypot(*(fc - fl))) / 1.0)
        else:
            x[25] = math.log1p(60.0)
        return x

    def close(self):
        if self.log is not None:
            L = self.L
            np.savez_compressed(self.log, i=np.array(L['i'], int), id=np.array(L['id'], int), age=np.array(L['age'], int), kind=np.array(L['kind'], str),
                                p=np.array(L['p'], float), x=np.array(L['x'], float).reshape(-1, NF), feat=np.array(FEAT))
        return dict(births=self.n_births, passed=self.n_pass, rejected=self.n_rej, hidden_frames=self.n_hidden)


def tof_fn(Tf, K):
    """offline / live ToF evidence on the lock box (tof29.blob_ev on a box mask); Tf = tof29.rec(tag) or TofLive.Tf"""
    import sys
    sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t29'); import tof29

    def f(t, Rc, C, box):
        T = Tf() if callable(Tf) else Tf
        if T is None or not len(T['t']): return None
        m = np.zeros((640, 360), bool); x0, y0, x1, y1 = [int(round(q)) for q in box]
        m[max(0, y0):max(0, min(640, y1 + 1)), max(0, x0):max(0, min(360, x1 + 1))] = True
        if not m.any(): return None
        return tof29.blob_ev(T, t, Rc, C, K, m)
    return f


def from_env(env, K, tof=None, tag=''):
    """tracker hook: BScore or None. tof = ToF rows (or a callable returning them) for the ToF features; None = no ToF (sim)."""
    s = env.get('BSCORE')
    if not s: return None
    return BScore(s, K, tof_fn(tof, K) if tof is not None else None, (env.get('BSLOG') or '').replace('{tag}', tag) or None)
