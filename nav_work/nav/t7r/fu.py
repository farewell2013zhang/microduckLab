"""t7r/fu.py: design 055 T7r - fusion of the net tracker (T7h h2: Be7f + epi gate + COAST_H, Rust vcore through vpy) and the
edge-motion tracker (T7q EQ q2b, t7q/eq.py) into one lock FU. Both run every frame on the same epi cue (Rust vcore::epi,
computed once per net frame: net input channels, the T7g gate and EQ's evidence). No truth.

FU lock L: pixel point, depth (EQ's floor-point depth or the net blob's floor point), residual pixel velocity vres.
Per frame:
  prediction p = still-world carry of L by the sensors' camera step at L's depth + vres (vres x VDECAY per unsupported frame);
  gate G = G0 + GSIZE x half size + GV x |vres| + GMISS x net-frame misses;
  supports: H = the net tracker tracking & measured (misses 0) within G of p; E = EQ's confirmed lock with points (not
  coasting) within G; P (epi frames, EPI_SUP=1) = >= NPIX evidence pixels (s >= S_HI, c1 >= C_MIN) within RP px of p.
  Any consistent support -> L moves to the support nearest p (P: halfway to the evidence centroid), hits += 1 on net frames;
  none -> a miss on net frames: coast (h2 COAST_H rules: budget YOUNG net frames while hits < CONF, else MAXM; off the
  picture at most OFF), then drop.
  No L: adopt the measured net lock and/or EQ's confirmed lock (both and within G0 of each other: one lock; both apart:
  ADOPT=h prefers the net's when its hits >= ADOPT_HITS, else EQ's).
Sync (SYNC=1): L held by H while EQ has no / a far lock -> EQ is reseeded on the net tracker's object mask (no probation);
  L held by E while the net tracker tracks something farther than G for SYNC_N net frames -> force_drop. GATE=1: while
  L exists the net tracker may start / switch only to blobs touching the disc G around p (vcore set_gate).
SYNC=0 GATE=0: the two trackers run untouched (their own outputs = h2 with the Rust epi, EQ) and FU only arbitrates."""
import math, time, numpy as np, cv2
from eq import EdgeTracker, floor_pt, pix_ray, NW, NH, SC

FDEF = dict(G0=40.0, GSIZE=0.5, GV=2.0, GMISS=10.0, RP=30.0, NPIX=6, S_HI=6.0, C_MIN=2.0, EPI_SUP=1,
            CONF=6, YOUNG=2, MAXM=12, OFF=4, VDECAY=0.85, SYNC=1, SYNC_N=3, GATE=1, ADOPT='h', ADOPT_HITS=3, DEPTH0=1.5,
            VRES_SAME=0, VMAX=1e9, SWAP_N=0, H_MIN_HITS=0)
# T7r iteration 2 (flags, defaults = f1): VRES_SAME=1 - L's residual velocity is updated only when the support comes from the
# same source as the frame before (a hop between the net's point and EQ's points is not motion); VMAX px/frame clamp;
# SWAP_N>0 - while L coasts, a measured lock of either tracker elsewhere for SWAP_N net frames drops L (then adopted);
# H_MIN_HITS - the net tracker's lock alone is adopted only with >= this many net hits.


class EQx(EdgeTracker):
    """EQ with the epi cue given from outside (the shared Rust computation)."""
    ext = None

    def epi(self, fr):
        if len(self.HF) < 2 or self.HS[-1] is None:
            return None
        return self.ext

    def seed_from_mask(self, gray, mask, fr, t):
        """lock on the net tracker's object mask (full size u8): corners inside, floor point from its bottom; confirmed."""
        P = self.P
        m = (mask > 0).astype(np.uint8)
        if m.sum() < 30:
            return False
        c = cv2.goodFeaturesToTrack(gray, P['MAXPTS'], 0.01, 5, mask=m)
        pts = c.reshape(-1, 2) if c is not None else np.zeros((0, 2), np.float32)
        if len(pts) < 4:
            ys, xs = np.nonzero(m[::8, ::8]); extra = np.stack([xs * 8 + 3.5, ys * 8 + 3.5], 1).astype(np.float32)
            if len(extra) > P['MAXPTS'] - len(pts): extra = extra[np.linspace(0, len(extra) - 1, P['MAXPTS'] - len(pts)).astype(int)]
            pts = np.vstack([pts, extra])
        if len(pts) < P['MIN_PTS']:
            return False
        pts = pts.astype(np.float32)
        ys, xs = np.nonzero(m); vb = float(ys.max()); ub = float(np.median(xs[ys >= vb - 4]))
        fp = floor_pt(self.K, fr['Rc'], fr['C'], ub, vb + 0.5)
        depth = None
        if fp is not None:
            z = (fr['Rc'].T @ (fp - fr['C']))[2]
            if 0.15 < z < 10: depth = float(z)
        from collections import deque
        cu, cv_ = float(np.median(pts[:, 0])), float(np.median(pts[:, 1]))
        self.lock = dict(pts=pts, strike=np.zeros(len(pts), int), vres=np.zeros(2), depth=depth or P['DEPTH0'], t0=t, still_t=0.0,
                         ring=deque(maxlen=17), sring=deque(maxlen=17), prob_path=np.zeros(2), prob_max=0.0, prob_ok=True, prob_rot=0.0,
                         coast=0, pos=np.array([cu, cv_]), fp=fp, ray=pix_ray(self.K, fr['Rc'], cu, cv_), support_t=t,
                         bb=(float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())), seeded=True)
        return True


class Fusion:
    def __init__(self, K, eq_params, P=None):
        self.P = dict(FDEF); self.P.update(P or {})
        self.K = K.astype(float); self.Ki = np.linalg.inv(self.K)
        self.e = EQx(K, eq_params)
        self.L = None; self.last = {}; self.h_far = 0

    # ------------------------------------------------------------ helpers
    def carry(self, pos, fr, depth):
        X = self.Ki @ np.array([pos[0], pos[1], 1.0]) * depth
        Xn = fr['rel'] @ X + fr['stp']
        z = max(Xn[2], 0.05)
        return np.array([self.K[0, 0] * Xn[0] / z + self.K[0, 2], self.K[1, 1] * Xn[1] / z + self.K[1, 2]])

    def gate(self):
        P = self.P; L = self.L
        return P['G0'] + P['GSIZE'] * L['half'] + P['GV'] * float(np.linalg.norm(L['vres'])) + P['GMISS'] * L['miss']

    def predict(self, fr):
        """start of a frame: L's predicted point (stored), and the net tracker's gate mask if GATE"""
        if self.L is None:
            return None
        L = self.L
        L['p_still'] = self.carry(L['pos'], fr, L['depth'])
        L['pred'] = L['p_still'] + L['vres']
        if self.P['GATE']:
            g = np.zeros((640, 360), np.uint8)
            cv2.circle(g, (int(round(L['pred'][0])), int(round(L['pred'][1]))), int(self.gate()), 1, -1)
            return g
        return None

    def h_depth(self, om, fr):
        if om is None or not om.any():
            return None
        ys, xs = np.nonzero(om); vb = float(ys.max()); ub = float(np.median(xs[ys >= vb - 4]))
        fp = floor_pt(self.K, fr['Rc'], fr['C'], ub, vb + 0.5)
        if fp is None:
            return None
        z = (fr['Rc'].T @ (fp - fr['C']))[2]
        return float(z) if 0.15 < z < 10 else None

    # ------------------------------------------------------------ frame
    def step(self, fr, ho, htrk, om, eo, epi_frame, ev, gray):
        """ho: (st, u, v, misses, hits, half) of the net tracker after its update; om its object mask (or None);
        eo: EQ's output dict; ev: evidence mask (NH, NW) on epi frames else None. -> output dict (as trk rows)."""
        P = self.P; t = fr['sim_t']
        h_ok = ho[0] == 'track' and ho[3] == 0
        hpos = np.array([ho[1], ho[2]]) if ho[0] == 'track' else None
        E = self.e.lock
        e_ok = eo['st'] == 'track' and E is not None and E['coast'] == 0
        epos = np.array([eo['u'], eo['v']]) if eo['st'] == 'track' else None
        info = {}
        L = self.L
        if L is not None:
            G = self.gate(); p = L['pred']
            sup = []
            if h_ok and np.linalg.norm(hpos - p) < G: sup.append(('h', hpos, np.linalg.norm(hpos - p)))
            if e_ok and np.linalg.norm(epos - p) < G: sup.append(('e', epos, np.linalg.norm(epos - p)))
            if not sup and P['EPI_SUP'] and ev is not None:
                ys, xs = np.nonzero(ev)
                if len(xs):
                    u = (xs + 0.5) * SC - 0.5; v = (ys + 0.5) * SC - 0.5
                    near = np.hypot(u - p[0], v - p[1]) < P['RP']
                    if near.sum() >= P['NPIX']:
                        c = np.array([u[near].mean(), v[near].mean()]); sup.append(('p', 0.5 * (p + c), 0.0))
            if sup:
                src, q, _ = min(sup, key=lambda s: s[2])
                if not P['VRES_SAME'] or src == L['src']:
                    L['vres'] = 0.5 * L['vres'] + 0.5 * (q - L['p_still'])
                vn = float(np.linalg.norm(L['vres']))
                if vn > P['VMAX']: L['vres'] = L['vres'] * (P['VMAX'] / vn)
                L['swap'] = 0
                L['pos'] = q; L['src'] = src; L['miss'] = 0
                if epi_frame: L['hits'] += 1
                if src == 'h':
                    L['half'] = ho[5]; d = self.h_depth(om, fr)
                    if d: L['depth'] = d
                    L['bb'] = None
                elif src == 'e':
                    L['depth'] = E['depth']; x0, y0, x1, y1 = E['bb']; L['half'] = (x1 - x0) / 2; L['bb'] = [int(x0), int(y0), int(x1), int(y1)]
                info['sup'] = ''.join(s[0] for s in sup)
            else:
                L['pos'] = L['pred']; L['vres'] = L['vres'] * P['VDECAY']; L['src'] = 'coast'
                if epi_frame:
                    L['miss'] += 1
                    if (h_ok or e_ok): L['swap'] = L.get('swap', 0) + 1
                    off = not (0 <= L['pos'][0] < 360 and 0 <= L['pos'][1] < 640)
                    L['off'] = L['off'] + 1 if off else 0
                    budget = P['YOUNG'] if L['hits'] < P['CONF'] else P['MAXM']
                    swap = P['SWAP_N'] > 0 and L.get('swap', 0) >= P['SWAP_N']
                    if L['miss'] > budget or L['off'] > P['OFF'] or swap:
                        info['drop'] = 'swap' if swap else ('miss' if L['miss'] > budget else 'off')
                        self.L = L = None
        if self.L is None:
            cand = []
            if h_ok and (ho[4] >= P['H_MIN_HITS'] or e_ok): cand.append('h')
            if e_ok: cand.append('e')
            if cand:
                if len(cand) == 2 and np.linalg.norm(hpos - epos) >= P['G0']:
                    cand = ['h'] if (P['ADOPT'] == 'h' and ho[4] >= P['ADOPT_HITS']) else ['e']
                src = cand[0]
                if src == 'h':
                    pos, half, depth, bb = hpos, ho[5], self.h_depth(om, fr), None
                else:
                    x0, y0, x1, y1 = E['bb']; pos, half, depth, bb = epos, (x1 - x0) / 2, E['depth'], [int(x0), int(y0), int(x1), int(y1)]
                self.L = L = dict(pos=pos, half=half, depth=depth or P['DEPTH0'], vres=np.zeros(2), hits=1 if len(cand) == 1 else 2,
                                  miss=0, off=0, src=src, t0=t, bb=bb)
                info['new'] = src
        # sync the two trackers on the one lock
        if self.L is not None and P['SYNC']:
            L = self.L
            G = self.gate()
            if L['src'] == 'h' and epi_frame and om is not None:
                if E is None or E['coast'] > 0 or (epos is not None and np.linalg.norm(epos - L['pos']) > G):
                    if self.e.seed_from_mask(gray, om, fr, t): info['seed_e'] = 1
            if L['src'] in ('e', 'p') and htrk and hpos is not None and np.linalg.norm(hpos - L['pos']) > G:
                if epi_frame: self.h_far += 1
            else:
                self.h_far = 0
        else:
            self.h_far = 0
        self.last = info
        if self.L is None:
            return dict(st='search', u=None, v=None, half=None, misses=0, bb=None, src=None)
        L = self.L
        return dict(st='track', u=float(L['pos'][0]), v=float(L['pos'][1]), half=float(L['half']), misses=int(L['miss']), bb=L['bb'], src=L['src'])

    def want_h_drop(self):
        return self.P['SYNC'] and self.h_far >= self.P['SYNC_N']
