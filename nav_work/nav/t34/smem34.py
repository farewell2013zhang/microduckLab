"""t34/smem34.py: design 055 T34 STATIC-OBJECT MEMORY for the h2 tracker (default off; off = c3m3 rows unchanged).

Idea (scene reasoning, no single-cue veto): a net blob that sits on a world place that has been watched for >= Ts seconds and never showed
any reliable motion evidence is a still object (Be7f fires on still saturated compact objects by appearance, T33 / doc 69). Such blobs may
not birth a lock via any route (tracker own lock, ACQ chain force, SHOLD memory relock): veto form removes them from the net mask the
tracker / trust see and zeroes their epi; penalty form keeps the mask and divides their epi by exp(SML) (all trust routes need more epi).

World anchoring: each raw net blob (quarter res, 8-conn, >= MINPX) -> ground contact = lowest blob row (median column) -> camera ray ->
floor plane (frame normal / height, the same floor the epi homography uses); the 3-D point lives in the CURRENT camera frame and is carried
every frame by the camera step (X_new = rel X_old + stp; IMU/encoder step as used by epi). Blobs above the horizon / > 8 m: no anchor ->
never tracked, never static (unknown is not evidence). A camera gap forgets all tracks.
Association in the image: the track's carried 3-D point projected into this camera vs the blob's ground-contact pixel, gate
SMGP + 0.5 * sqrt(blob px) full-res px, greedy nearest. Fast-turn (unknown) net frames: no new tracks, no updates, matching only for the veto.
Motion evidence of a track (any one; once seen the track is 'moved' for good and can never become static):
  epi   : blob mean epi >= max(TE, SMA * q99) (q99 = frame noise unit: p99 of epi outside the raw net mask) on >= SMK of its last SMW
          known observations;
  drift : offset mean(last 3 known ground points) - mean(oldest 0.5 s of the known points within the last SMDW s; the window bounds the
          camera-step carry drift), normalised: along the camera ray by SMD + SMDA * r^2 / h
          (ground-anchor depth error from a pitch / contact error grows with r^2 / camera height), across by SMD + SMDF * r; > 1 = moved;
  ToF   : (SMTOF=1, twin) a ToF cell on the blob says 'moved' (a hit where free space was 0.2-0.6 s before);
  lock  : (SMLK=1) the blob overlaps (>= 30 % of its px) the tracker's TRUSTED lock (earned motion evidence) or SHOLD's remembered trusted
          target -> a seen-moving target that stops keeps its history even if the world association broke while it moved;
  birth : a new track born within 2 gates of a 'moved' track that vanished (not matched this net frame, last seen <= SMINH s ago)
          inherits 'moved' (hand-over, once per old track, within 1.5 gates in the image: association broke while the object moved).
Observed time: sum of net-frame intervals (<= 0.6 s each) on KNOWN frames; known = camera turned <= SMR deg over the frames since the last
net frame (fast turns: anchoring / epi unreliable -> no time, no evidence). ToF 'still' on the blob counts the interval twice (SMTOF=1).
STATIC = not moved and observed time >= Ts. Footprint (SMFP=1): other raw components lying >= 50 % inside a static track's image box (last
known box moved with its carried point, + SMFPD px), with no strong epi now and not on a moved track, are pieces of it (vetoed too).
Only px inside the static track's box are vetoed (box from observations <= 1.5 x its median size): a target merged with it keeps the rest. Flags: SMEM=Ts (0 off) SMV=v|p SML SMA SMK SMW SMD SMDF SMR SMG SMGF SMLK SMTOF SMINH SMKEEP SMLOG.
"""
import os, math, json
import numpy as np, cv2

MINPX = 3


class StaticMem:
    def __init__(self, K, TR=None):
        e = os.environ.get
        self.ts = float(e('SMEM', '0')); assert self.ts > 0
        self.form = e('SMV', 'v'); assert self.form in ('v', 'p')
        self.sml = float(e('SML', str(math.log(8.0)))); self.sma = float(e('SMA', '1.0'))
        self.smk = int(e('SMK', '2')); self.smw = int(e('SMW', '4'))
        self.smd = float(e('SMD', '0.25')); self.smdf = float(e('SMDF', '0.08')); self.smda = float(e('SMDA', '0.03')); self.smdw = float(e('SMDW', '8')); self.smga = float(e('SMGA', '0.03')); self.smr = float(e('SMR', '5'))
        self.smg = float(e('SMG', '0.3')); self.smgp = float(e('SMGP', '24')); self.smgf = float(e('SMGF', '0.12')); self.lk = e('SMLK', '0') == '1'; self.fp = e('SMFP', '1') == '1'; self.fpd = float(e('SMFPD', '8'))
        self.tof = e('SMTOF', '0') == '1'; self.inh = float(e('SMINH', '0.5')); self.keep = float(e('SMKEEP', '120'))
        self.te = float(getattr(TR, 'te', 4.0)) if TR is not None else 4.0
        self.K = np.asarray(K, float); self.Kinv = np.linalg.inv(self.K); self.TR = TR
        self.tr = []; self.nid = 0; self.rot = 0.0; self.lockm4 = None; self.memm4 = None
        self.log = None; self.ev = []
        self.dbg = open(e('SMDBG'), 'w') if e('SMDBG') else None
        self.n = dict(net=0, blobs=0, anchored=0, tracks=0, marked=0, cleared=0, static_bf=0, veto_bf=0, veto_px=0, unknown=0, fp_bf=0,
                      mv_epi=0, mv_drift=0, mv_tof=0, mv_lock=0, mv_birth=0, gaps=0)

    def open_log(self, path):
        self.log = open(path, 'w')

    def close(self, path=None):
        if self.log is not None: self.log.close()
        if path:
            json.dump(dict(n=self.n, ev=self.ev, ts=self.ts, form=self.form), open(path, 'w'))

    # ------------------------------------------------------------------ every frame
    def step(self, fr):
        if fr['gap']:
            if self.tr: self.n['gaps'] += 1
            self.tr = []; self.rot = 1e9; return
        R = np.asarray(fr['rel'], float); t = np.asarray(fr['stp'], float)
        self.rot = max(self.rot, float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))))
        for k in self.tr:
            k['pos'] = R @ k['pos'] + t
            k['hist'] = [(tt, R @ p + t) for tt, p in k['hist']]

    def end(self, st, trk, TR):
        """end of a frame: the tracker's trusted lock / remembered target for the next net frame's 'lock' evidence"""
        self.lockm4 = None; self.memm4 = None
        if not self.lk or TR is None: return
        om = trk.object_mask if st == 'track' else None
        if om is not None and getattr(TR, 'trusted', False): self.lockm4 = np.asarray(om)[::4, ::4] > 0
        if st != 'track' and getattr(TR, 'mem', None) is not None: self.memm4 = np.asarray(TR.mem['mask'])[::4, ::4] > 0

    # ------------------------------------------------------------------ net frames
    def _anchor(self, ys, xs, n_, h):
        ymax = ys.max(); u = float(np.median(xs[ys == ymax])) * 4 + 2.0; v = float(ymax) * 4 + 3.0
        d = self.Kinv @ np.array([u, v, 1.0]); den = float(n_ @ d)
        if den <= 0.02: return None, (u, v)
        X = d * (h / den)
        return (X if np.linalg.norm(X) <= 8.0 else None), (u, v)

    def _proj(self, X):
        if X[2] <= 0.05: return None
        p = self.K @ X; return (p[0] / p[2], p[1] / p[2])

    def net(self, raw, no, scs, fr, i):
        """raw: full-res raw net mask (before the epi gate); no: net output after the epi gate; scs: quarter-res epi score.
        returns (no, scs) for the tracker / trust (veto or penalty applied to static blobs)."""
        self.n['net'] += 1; t = float(fr['sim_t'])
        known = self.rot <= self.smr; self.rot = 0.0
        if not known: self.n['unknown'] += 1
        m4 = np.asarray(raw)[::4, ::4] > 0
        nl, lab, stats, cents = cv2.connectedComponentsWithStats(m4.astype(np.uint8), connectivity=8)
        o = scs[~m4]; q99 = float(np.percentile(o, 99)) if o.size else 0.0
        thr = max(self.te, self.sma * q99)
        n_ = np.asarray(fr['normal'], float); h = float(fr['height'])
        cells = None
        if self.tof and self.TR is not None and getattr(self.TR, 'Tf', None) is not None:
            cells = self.TR._tof_cells(fr)
        blobs = []
        for l in range(1, nl):
            if stats[l, cv2.CC_STAT_AREA] < MINPX: continue
            self.n['blobs'] += 1
            sel = lab == l; ys, xs = np.nonzero(sel)
            X, gp = self._anchor(ys, xs, n_, h)
            if X is None: continue
            self.n['anchored'] += 1
            b = dict(l=l, X=X, gp=gp, rng=float(np.linalg.norm(X)), sel=sel, area=int(stats[l, cv2.CC_STAT_AREA]),
                     e=float(scs[sel].mean()), uv=(float(cents[l][0]) * 4, float(cents[l][1]) * 4),
                     bb=[int(stats[l, 0]) * 4, int(stats[l, 1]) * 4, int(stats[l, 0] + stats[l, 2]) * 4, int(stats[l, 1] + stats[l, 3]) * 4])
            b['tof'] = self.TR.blob_tof(sel, cells) if cells else None
            lk = False
            for mm in (self.lockm4, self.memm4):
                if mm is not None and int((mm & sel).sum()) >= 0.3 * b['area']: lk = True
            b['lk'] = lk
            blobs.append(b)
        # association (greedy, ground distance)
        pairs = []
        P = [self._proj(k['pos']) for k in self.tr]
        for bi, b in enumerate(blobs):
            g = self.smgp + 0.5 * 4 * math.sqrt(b['area']); b['g'] = g
            for ki, k in enumerate(self.tr):
                if P[ki] is None: continue
                d = math.hypot(P[ki][0] - b['gp'][0], P[ki][1] - b['gp'][1]) / g
                if d <= 1.0: pairs.append((d, bi, ki))
        pairs.sort(); ub, uk, match = set(), set(), {}
        for d, bi, ki in pairs:
            if bi in ub or ki in uk: continue
            ub.add(bi); uk.add(ki); match[bi] = ki
        static_lab = []
        for bi, b in enumerate(blobs):
            if bi in match:
                k = self.tr[match[bi]]
            elif not known:   # fast turn: no new tracks (only the veto of known static tracks)
                continue
            else:
                k = dict(id=self.nid, pos=b['X'].copy(), hist=[], t0=t, tl=t, obs=0.0, moved=False, static=False,
                         sh=[], nk=0, ts=None, why=None)
                self.nid += 1; self.n['tracks'] += 1
                for ki_, o_ in enumerate(self.tr):   # hand-over: a moved track that vanished just now (not matched this frame), once
                    if o_['moved'] and ki_ not in uk and not o_.get('handed') and 0 < t - o_['tl'] <= self.inh and P[ki_] is not None \
                            and math.hypot(P[ki_][0] - b['gp'][0], P[ki_][1] - b['gp'][1]) <= 1.5 * b['g']:
                        o_['handed'] = True; self._move(k, 'birth', t, i); break
                self.tr.append(k)
            if not known:   # fast turn: anchoring / epi unreliable -> matched for the veto only, nothing updated
                if k['static']: static_lab.append((b, k))
                continue
            dt = t - k['tl'] if bi in match else 0.0
            k['tl'] = t; k['pos'] = b['X'].copy(); k['area'] = b['area']
            if known:   # the image box only from observations of its usual size (a merge with a neighbour must not grow it)
                k['ar'] = (k.get('ar', []) + [b['area']])[-10:]
                if 'bb' not in k or b['area'] <= 1.5 * float(np.median(k['ar'])): k['bb'] = b['bb']; k['gp'] = b['gp']
            ev = b['tof']
            if ev is not None and ev['nm'] > 0: self._move(k, 'tof', t, i)
            if b['lk']: self._move(k, 'lock', t, i)
            if known:
                k['nk'] += 1
                k['hist'] = [q for q in k['hist'] if t - q[0] <= self.smdw] + [(t, b['X'].copy())]
                k['sh'] = (k['sh'] + [b['e'] >= thr])[-self.smw:]
                if sum(k['sh']) >= self.smk: self._move(k, 'epi', t, i)
                hs = k['hist']
                if len(hs) >= 5 and hs[-1][0] - hs[0][0] >= 1.0:
                    old = np.mean([q[1] for q in hs if q[0] <= hs[0][0] + 0.5], 0); new = np.mean([q[1] for q in hs[-3:]], 0)
                    dl, dr = self.smd + self.smdf * b['rng'], self.smd + self.smda * b['rng'] ** 2 / max(h, 0.05)
                    if self._nd(new - old, old, dl, dr) > 1.0: self._move(k, 'drift', t, i)
                if dt <= 0.6:
                    w = 2.0 if (ev is not None and ev['ns'] > 0 and ev['ns'] >= ev['nh'] - ev['ns'] and ev['nm'] == 0) else 1.0
                    k['obs'] += w * dt
            if not k['moved'] and not k['static'] and k['obs'] >= self.ts:
                k['static'] = True; k['ts'] = t; self.n['marked'] += 1
                self.ev.append(['mark', i, k['id'], round(t - k['t0'], 2), [round(x, 2) for x in b['uv']]])
            b['mv'] = k['moved']
            if k['static']: static_lab.append((b, k))
            if self.dbg is not None: self.dbg.write(json.dumps([i, round(t, 2), int(known), round(b['uv'][0]), round(b['uv'][1]), b['area'], k['id'], round(k['obs'], 2), k['why'], round(b['rng'], 2), round(b['e'], 2), round(thr, 2), int(bi in match)]) + '\n')
        # forget old unobserved tracks
        self.tr = [k for k in self.tr if t - k['tl'] <= self.keep][-300:]
        # footprint (SMFP=1): the image box of every static track (last known box moved with its carried point, + SMFPD px); any other
        # raw component with >= 50 % of its px inside it, no strong epi now and not on a moved track = a piece of the static object
        fp_lab = []; boxes = []; kbox = {}
        for k in self.tr:
            if not k['static'] or 'bb' not in k: continue
            pp = self._proj(k['pos'])
            if pp is None: continue
            du, dv = pp[0] - k['gp'][0], pp[1] - k['gp'][1]; d = self.fpd
            boxes.append((k['bb'][0] + du - d, k['bb'][1] + dv - d, k['bb'][2] + du + d, k['bb'][3] + dv + d, k)); kbox[k['id']] = boxes[-1]
        if self.fp and boxes:
            done = {b['l'] for b, k in static_lab}
            onmoved = {b['l'] for b in blobs if b.get('mv')}
            if boxes:
                H4, W4 = m4.shape; yy, xx = np.mgrid[0:H4, 0:W4]; uu, vv = xx * 4 + 2, yy * 4 + 2
                for l in range(1, nl):
                    if l in done or l in onmoved or stats[l, cv2.CC_STAT_AREA] < MINPX: continue
                    x0, y0, w0, h0 = stats[l, 0] * 4, stats[l, 1] * 4, stats[l, 2] * 4, stats[l, 3] * 4
                    for bx in boxes:
                        if x0 > bx[2] or x0 + w0 < bx[0] or y0 > bx[3] or y0 + h0 < bx[1]: continue
                        sel = lab == l
                        if float(scs[sel].mean()) >= thr: break
                        inb = (uu[sel] >= bx[0]) & (uu[sel] <= bx[2]) & (vv[sel] >= bx[1]) & (vv[sel] <= bx[3])
                        if inb.mean() >= 0.5:
                            fp_lab.append((dict(sel=sel, uv=(float(cents[l][0]) * 4, float(cents[l][1]) * 4), area=int(stats[l, cv2.CC_STAT_AREA]),
                                                bb=[int(x0), int(y0), int(x0 + w0), int(y0 + h0)]), bx[4])); break
            self.n['fp_bf'] += len(fp_lab)
        static_lab = static_lab + fp_lab
        if not static_lab: return no, scs
        self.n['static_bf'] += len(static_lab)
        s4 = np.zeros(m4.shape, bool)
        H4, W4 = m4.shape; yy, xx = np.mgrid[0:H4, 0:W4]; uu, vv = xx * 4 + 2, yy * 4 + 2
        for b, k in static_lab:   # only the px inside the static track's own box: a target merged with it keeps the rest
            bx = kbox.get(k['id'])
            if bx is None: continue
            s4 |= b['sel'] & (uu >= bx[0]) & (uu <= bx[2]) & (vv >= bx[1]) & (vv <= bx[3])
        if self.log is not None:
            self.log.write(json.dumps({'i': i, 's': [[round(b['uv'][0]), round(b['uv'][1]), b['area'], k['id'], round(k['obs'], 1)] + b['bb'] for b, k in static_lab]}) + '\n')
        scs = scs.copy()
        if self.form == 'v':
            scs[s4] = 0.0
            s4d = cv2.dilate(s4.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0   # full-res mask px between the quarter samples too
            full = np.repeat(np.repeat(s4d, 4, 0), 4, 1)
            mm = np.asarray(no['mask']); full = full[:mm.shape[0], :mm.shape[1]]
            npx = int((mm[full] > 0).sum())
            if npx:
                mm = mm.copy(); mm[full] = 0; no = dict(no); no['mask'] = mm; self.n['veto_px'] += npx; self.n['veto_bf'] += 1
        else:
            scs[s4] *= np.float32(math.exp(-self.sml))
        return no, scs

    @staticmethod
    def _nd(D, X, gl, gr):
        """normalised distance of offset D at point X: along the camera ray (ground-anchor depth uncertainty ~ r^2/h * angle error)
        scaled by gr, across it by gl"""
        u = X / max(float(np.linalg.norm(X)), 1e-6); a = float(D @ u); c = float(np.linalg.norm(D - a * u))
        return math.hypot(a / gr, c / gl)

    def _move(self, k, why, t, i):
        if k['moved']: return
        k['moved'] = True; k['why'] = why; self.n['mv_' + why] += 1
        if k['static']:
            k['static'] = False; self.n['cleared'] += 1
            self.ev.append(['clear', i, k['id'], why, round(t - k['ts'], 2)])
