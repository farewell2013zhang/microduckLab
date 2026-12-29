"""t64/hold64.py SET TAG [TAG ...]: T64 APPEARANCE HOLD (design 055 §114) on top of a finished detector + post-filter + combo output
(T61e C12_S3+S4 chunk pkls). Env IN = input chunk dir, OUT = output chunk dir, HP = 'K=V,K=V' parameter overrides, HLOG = jsonl of hold events.
Flag-style: the output = the input plus held regions (combo id 100000 + object id); HOLD=0 (HP) copies the input unchanged.

Rule (user: 'motion only discovers, appearance holds'):
- every output region of the input is CONFIRMED (strict seed + carry, or S3 / S4 kept by the post-filter). Every confirmed frame of an object
  is an ANCHOR (multi-anchor: a hold that is lost does not end the object; any later / earlier confirmed frame starts its own hold, so an
  extra body that moves the detector's anchor cannot shorten what is output).
- from the last frame of each run of confirmed frames the object is held FORWARD, from the first frame BACKWARD, frame by frame:
  the previous mask and image are warped by the estimated camera rotation (pose 'e', no truth), the masked colour template (Lab) is searched
  in a window around the position predicted from the object's own rotation-compensated velocity, at 3 scales (growing / shrinking).
- the hold ends only on positive evidence, or when the match cannot tell (unknown is not evidence):
  * mismatch: best masked RMS residual > max(RF, MF x the object's own confirmed-pair residual)            -> 'mismatch'
  * ambiguous / low texture: the best position is not clearly better than any position >= dA px away
    (res1 > AMB x res2)                                                                                     -> 'ambiguous'
  * colour drift: mean Lab of the held region vs the anchor > LABD                                          -> 'colour'
  * left the view: < VIS of the warped mask inside the image, or area < MINPX                               -> 'left view'
  * still: rotation-compensated position within SD px and area within SA over the last SW s for > STILLF s forward
    (stopped-target hold 3 s; growing / shrinking counts as motion) or > STILLB s backward (before its onset it was never seen moving);
    held frames after the still start + limit are removed                                                   -> 'still'
  * re-anchored: a confirmed region (any object) covers the held mask (>= RA of it)                         -> 'reanchor' (no output)
  * reached a confirmed frame of the same object (gap filled)                                               -> 'joined'
- one-object rule: the held mask is the carried confirmed shape (warped, shifted, scaled), never grown by adjacent regions; a held region
  that overlaps any region already output by >= RA is not added. Objects with fewer than NMIN confirmed frames are not held.
Light: confirmed objects already passed the see-through test (pf61e); a moving light patch over texture changes its template -> mismatch.
"""
import sys, os, glob, pickle, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common61b as C
import numpy as np, cv2
H, W = C.H, C.W
HP = dict(HOLD=1, NMIN=2, RF=8.0, MF=2.0, AMB=0.8, LABD=20.0, VIS=0.6, MINPX=20, SD=1.5, SA=0.1, SW=1.0, STILLF=3.0, STILLB=0.5,
          RA=0.3, R0=4, SCL=0.05, PAD=3, SMALL=400,
          PBA=20.0, PBK=3.0, PBF=0.25, RRMAX=12.0, BORD=2, VMIN=0.0, TRIM=0, CM=1, KO=3, KB=6, CR=0.7, TC=25.0, SEPO=0.6, SEPB=0.1, CAR0=0.5, CAR1=1.6, AMBC=0.5, RING=8)
for kv in [x for x in os.environ.get('HP', '').split(',') if x]:
    k, v = kv.split('='); HP[k] = type(HP[k])(float(v))
def lab(im): return cv2.cvtColor(im, cv2.COLOR_BGR2LAB).astype(np.float32)
def homog(clip, f, g, s=1):
    R_, _ = clip.rel(f, g); K = C.M.KH if s == 1 else C.M.KF
    return K @ R_ @ np.linalg.inv(K)
def pack(m): return np.packbits(m.ravel())
def bbox(m):
    ys, xs = np.nonzero(m); return ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
BIG = 1e4


class Holder:
    def __init__(self, clip):
        self.clip = clip; self.pbt = 1e9; self.L = {}; self.nstep = 0; self.tstep = 0.0; self.tcol = 0.0
    def lab(self, f, s=1):
        if (f, s) not in self.L:
            if len(self.L) > 40: self.L.pop(next(iter(self.L)))
            self.L[(f, s)] = lab(self.clip.img(f) if s == 1 else cv2.imread(f'{C.M.RUNS}/{self.clip.tag}_frames/{f:06d}.jpg'))
        return self.L[(f, s)]
    def step(self, f, g, m, v):
        """match object (mask m at frame f, half px) in frame g; small objects (< SMALL half px) at full resolution (2x).
        Returns dict(mask (half px), shift (half px), sc, res1, res2, vis) or dict(why) when it left the view."""
        s = 2 if m.sum() < HP['SMALL'] else 1
        r = self._step(f, g, m if s == 1 else cv2.resize(m.astype(np.uint8), (W * 2, H * 2), interpolation=cv2.INTER_NEAREST) > 0, v * s, s)
        if s == 2 and 'mask' in r:
            r['mask'] = cv2.resize(r['mask'].astype(np.float32), (W, H), interpolation=cv2.INTER_AREA) >= 0.5
            r['shift'] = (r['shift'][0] / 2, r['shift'][1] / 2)
        return r
    def _step(self, f, g, m, v, s):
        t0 = time.time(); self.nstep += 1; H, W = C.H * s, C.W * s
        Hm = homog(self.clip, f, g, s)
        mw = cv2.warpPerspective(m.astype(np.uint8), Hm, (W, H), flags=cv2.INTER_NEAREST) > 0
        a0 = m.sum()
        if mw.sum() < HP['VIS'] * a0 or mw.sum() < HP['MINPX'] * s * s:
            self.tstep += time.time() - t0; return dict(why='left view', vis=float(mw.sum() / max(a0, 1)))
        Lw = cv2.warpPerspective(self.lab(f, s), Hm, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        y0, y1, x0, x1 = bbox(mw); p = HP['PAD']
        y0, y1, x0, x1 = max(0, y0 - p), min(H, y1 + p), max(0, x0 - p), min(W, x1 + p)
        T0 = Lw[y0:y1, x0:x1]; M0 = mw[y0:y1, x0:x1].astype(np.float32)
        d = np.sqrt(mw.sum() / np.pi) * 2; dA = max(3.0 * s, 0.35 * d)
        vx, vy = int(round(v[0])), int(round(v[1]))
        RW = int(max(HP['R0'] * s + np.ceil(0.5 * np.hypot(*v)), np.ceil(dA) + 2))
        Lg = self.lab(g, s); best = None
        for sc in (1.0 - HP['SCL'], 1.0, 1.0 + HP['SCL']):
            if sc != 1.0:
                hh, ww = T0.shape[:2]; nh, nw = max(3, int(round(hh * sc))), max(3, int(round(ww * sc)))
                T = cv2.resize(T0, (nw, nh), interpolation=cv2.INTER_LINEAR); Mk = cv2.resize(M0, (nw, nh), interpolation=cv2.INTER_NEAREST)
            else: T, Mk = T0, M0
            th, tw = T.shape[:2]
            # template top-left for zero shift (keep the centre fixed under scaling)
            cy0 = (y0 + y1) / 2 - th / 2; cx0 = (x0 + x1) / 2 - tw / 2
            ty, tx = int(round(cy0)) + vy, int(round(cx0)) + vx
            sy0, sx0 = ty - RW, tx - RW; sy1, sx1 = ty + th + RW, tx + tw + RW
            # padded search image (outside the image = very large residual)
            S = np.full((sy1 - sy0, sx1 - sx0, 3), BIG, np.float32)
            a_, b_, c_, e_ = max(sy0, 0), min(sy1, H), max(sx0, 0), min(sx1, W)
            if a_ >= b_ or c_ >= e_: continue
            S[a_ - sy0:b_ - sy0, c_ - sx0:e_ - sx0] = Lg[a_:b_, c_:e_]
            n = Mk.sum()
            if n < HP['MINPX'] * s * s: continue
            R = cv2.matchTemplate(S, T, cv2.TM_SQDIFF, mask=cv2.merge([Mk, Mk, Mk]))
            R = np.sqrt(np.maximum(R, 0) / (3 * n))
            iy, ix = np.unravel_index(np.argmin(R), R.shape); r1 = float(R[iy, ix])
            yy, xx = np.mgrid[0:R.shape[0], 0:R.shape[1]]; far = np.hypot(yy - iy, xx - ix) >= dA
            r2 = float(R[far].min()) if far.any() else np.inf
            if best is None or r1 < best['res1']:
                best = dict(res1=r1, res2=r2, sc=sc, ty=sy0 + iy, tx=sx0 + ix, th=th, tw=tw, Mk=Mk, E=np.sqrt(((S[iy:iy + th, ix:ix + tw] - T) ** 2).mean(-1))[Mk > 0], Ew=np.sqrt(((S[iy:iy + th, ix:ix + tw] - T) ** 2).mean(-1)), shift=(ix - RW + vx + (int(round(cx0)) - cx0), iy - RW + vy + (int(round(cy0)) - cy0)), dA=dA)
        if best is None:
            self.tstep += time.time() - t0; return dict(why='left view', vis=0.0)
        out = np.zeros((H, W), bool); ty, tx = best['ty'], best['tx']; Mk = best['Mk'] > 0
        a_, b_, c_, e_ = max(ty, 0), min(ty + best['th'], H), max(tx, 0), min(tx + best['tw'], W)
        if a_ < b_ and c_ < e_: out[a_:b_, c_:e_] = Mk[a_ - ty:b_ - ty, c_ - tx:e_ - tx]
        if HP['TRIM'] and a_ < b_ and c_ < e_:
            # T64b late variant: carried px that do not look like the template there (per-px error > the partial-mismatch level) are not
            # the object (trailing / changed outline): removed, the largest remaining piece kept
            Ew = best['Ew'][a_ - ty:b_ - ty, c_ - tx:e_ - tx]; o2 = out.copy(); o2[a_:b_, c_:e_] &= ~(Ew > self.pbt)
            n_, lb_, st_, _ = cv2.connectedComponentsWithStats(o2.astype(np.uint8), 8)
            if n_ > 1: out = lb_ == 1 + int(np.argmax(st_[1:, 4]))
        best['vis'] = float(out.sum() / max(Mk.sum(), 1)); best['mask'] = out; del best['Mk']
        best['E'] = np.minimum(best['E'], BIG); del best['Ew']
        self.tstep += time.time() - t0
        return best


def mean_lab(L, m): return L[m].mean(0)


def kcent(X, k):
    X = np.asarray(X, np.float32)
    if len(X) <= k: return X.copy()
    _, _, c = cv2.kmeans(X, k, None, (cv2.TERM_CRITERIA_MAX_ITER + cv2.TERM_CRITERIA_EPS, 10, 0.5), 2, cv2.KMEANS_PP_CENTERS)
    return c
def dmin(X, Cc): return np.sqrt(((X[:, None, :] - Cc[None]) ** 2).sum(-1)).min(1)
def ring_of(m, s):
    k1 = 2 * HP['RING'] * s + 1; k0 = 2 * 2 * s + 1
    return (cv2.dilate(m.astype(np.uint8), np.ones((k1, k1), np.uint8)) > 0) & ~(cv2.dilate(m.astype(np.uint8), np.ones((k0, k0), np.uint8)) > 0)


class ColourModel:
    """colour-zone appearance (posture-free): object colours (k-means of the anchor mask) vs the local background (ring, re-fitted every
    held frame). Usable only if the anchor separates: >= SEPO of its own px object-like and <= SEPB of its ring px (else unknown)."""
    def __init__(self, Hd, f0, m):
        self.s = s = 2 if m.sum() < HP['SMALL'] else 1; self.Hd = Hd
        ms = m if s == 1 else cv2.resize(m.astype(np.uint8), (C.W * 2, C.H * 2), interpolation=cv2.INTER_NEAREST) > 0
        L = Hd.lab(f0, s); self.O = kcent(L[ms], HP['KO']); rg = ring_of(ms, s); self.B = kcent(L[rg], HP['KB'])
        self.sepo = float(self.like(L[ms]).mean()); self.sepb = float(self.like(L[rg]).mean()) if rg.any() else 1.0
        self.ok = self.sepo >= HP['SEPO'] and self.sepb <= HP['SEPB']
    def like(self, X):
        do = dmin(X, self.O); db = dmin(X, self.B); return (do < HP['CR'] * db) & (do < HP['TC'])
    def step(self, f, g, m, v):
        t0 = time.time(); Hd = self.Hd; s = self.s; H, W = C.H * s, C.W * s
        ms = m if s == 1 else cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
        Hm = homog(Hd.clip, f, g, s)
        mw = cv2.warpPerspective(ms.astype(np.uint8), Hm, (W, H), flags=cv2.INTER_NEAREST) > 0
        if mw.sum() < HP['VIS'] * ms.sum() or mw.sum() < HP['MINPX'] * s * s: return dict(why='left view')
        Mt = np.float32([[1, 0, v[0] * s], [0, 1, v[1] * s]]); pred = cv2.warpAffine(mw.astype(np.uint8), Mt, (W, H), flags=cv2.INTER_NEAREST) > 0
        if not pred.any(): return dict(why='left view')
        d = np.sqrt(pred.sum() / np.pi) * 2; RW = int(max(HP['R0'] * s + np.ceil(0.5 * np.hypot(*v) * s), 0.35 * d + 2))
        y0, y1, x0, x1 = bbox(pred); y0, y1, x0, x1 = max(0, y0 - RW), min(H, y1 + RW), max(0, x0 - RW), min(W, x1 + RW)
        L = Hd.lab(g, s)[y0:y1, x0:x1]; ol = self.like(L.reshape(-1, 3)).reshape(L.shape[:2])
        n, lb, stt, _ = cv2.connectedComponentsWithStats(ol.astype(np.uint8), 8)
        pc = pred[y0:y1, x0:x1]; pk = cv2.dilate(pc.astype(np.uint8), np.ones((2 * s + 1,) * 2, np.uint8)) > 0
        ovl = [((lb == i) & pk).sum() for i in range(n)]
        if n <= 1 or max(ovl[1:]) == 0: Hd.tcol += time.time() - t0; return dict(why='colour none')
        comp = np.isin(lb, [i for i in range(1, n) if ovl[i] > 0]); ar = comp.sum() / max(pc.sum(), 1)   # every object-coloured piece touching the prediction
        other = (ol & ~(cv2.dilate(comp.astype(np.uint8), np.ones((4 * s + 1,) * 2, np.uint8)) > 0)).sum()
        Hd.tcol += time.time() - t0
        if not HP['CAR0'] <= ar <= HP['CAR1']: return dict(why=f'colour area {ar:.2f}')
        if other > HP['AMBC'] * comp.sum(): return dict(why=f'colour ambiguous {other}/{comp.sum()}')
        full = np.zeros((H, W), bool); full[y0:y1, x0:x1] = comp
        cy, cx = [q.mean() for q in np.nonzero(full)]; py, px = [q.mean() for q in np.nonzero(mw)]
        # background model follows the scene (ring of the new mask); object model stays the anchor's
        rg = ring_of(full, s)
        if rg.sum() >= 10: self.B = kcent(Hd.lab(g, s)[rg], HP['KB'])
        out = full if s == 1 else cv2.resize(full.astype(np.float32), (C.W, C.H), interpolation=cv2.INTER_AREA) >= 0.5
        return dict(mask=out, shift=((cx - px) / s, (cy - py) / s), res1=-1.0, res2=-1.0, sc=round(float(ar), 2), vis=1.0, mode='C')


def hold(Hd, tr, oi, f0, direction, a, b, conf_at, other_conf):
    """hold object oi (confirmed masks tr) from confirmed frame f0 in direction (+1 / -1) inside [a, b]."""
    clip = Hd.clip; T = clip.T
    m = tr[f0]; col0 = mean_lab(Hd.lab(f0), m)
    # velocity (rotation compensated) and reference residual from the confirmed neighbour on the other side
    v = np.zeros(2); rr = None; fp = f0 - direction
    if fp in tr:
        r = Hd.step(fp, f0, tr[fp], np.zeros(2))
        if 'mask' in r:
            rr = r['res1']; v = np.array(r['shift'], float)
            # sanity: the step must land on the confirmed mask
            iou = (r['mask'] & m).sum() / max((r['mask'] | m).sum(), 1)
            if iou < 0.3: v = np.zeros(2)
    thr = max(HP['RF'], HP['MF'] * rr) if rr is not None else HP['RF'] * HP['MF'] * 0.75
    pbt = max(HP['PBA'], HP['PBK'] * (rr if rr is not None else HP['RF'])); Hd.pbt = pbt
    if rr is not None and rr > HP['RRMAX']:
        # the object's own confirmed frames do not match each other (shape / appearance unstable): appearance cannot hold it (unknown)
        return {}, dict(obj=int(oi), f0=int(f0), dir=direction, n=0, ncol=0, cm=None, why=f'unstable rr {rr:.1f}', rr=round(rr, 2), thr=round(thr, 2), steps=[])
    held = {}; P = {f0: np.zeros(2)}; A = {f0: float(m.sum())}; f = f0; why = 'chunk end'; still0 = None; info = []
    limit = HP['STILLF'] if direction > 0 else HP['STILLB']
    if HP['VMIN'] > 0 and direction > 0 and (rr is None or np.hypot(*v) < HP['VMIN']):
        # T64b late variant: the stopped-target hold (3 s) needs the object SEEN MOVING by appearance at the anchor (confirmed pair shift
        # >= VMIN px/frame beyond the rotation); otherwise (no pair / not moving) only the short limit applies
        limit = HP['STILLB']
    CMd = ColourModel(Hd, f0, m) if HP['CM'] else None; ncol = 0
    while True:
        g = f + direction
        if g < a or g > b: break
        if g in tr: why = 'joined'; break
        r = Hd.step(f, g, m, v)
        if 'mask' not in r or r['vis'] < HP['VIS'] or r['mask'].sum() < HP['MINPX']: why = 'left view'; break
        mg = r['mask']
        b_ = HP['BORD']
        if mg[:b_].any() or mg[-b_:].any() or mg[:, :b_].any() or mg[:, -b_:].any(): why = 'border'; break   # cut by the image border: the carried shape cannot follow
        cov = max([(mg & c).sum() / max(mg.sum(), 1) for c in conf_at(g)] + [0])
        if cov >= HP['RA']: why = 'reanchor'; break
        bad = None; cd = float(np.linalg.norm(mean_lab(Hd.lab(g), mg) - col0))
        pbf = float((r['E'] > pbt).mean()) if len(r['E']) else 1.0
        if r['res1'] > thr: bad = f"mismatch {r['res1']:.1f}>{thr:.1f}"
        elif pbf > HP['PBF']: bad = f"partial mismatch {pbf:.2f}"
        elif r['res1'] > HP['AMB'] * r['res2']: bad = f"ambiguous {r['res1']:.1f}/{r['res2']:.1f}"
        elif cd > HP['LABD']: bad = f'colour {cd:.1f}'
        if bad:
            # rigid template failed (posture change, blur): colour zones may still hold the object (posture-free)
            if CMd is None or not CMd.ok: why = bad + ('' if CMd is None else f' (colour model unusable o{CMd.sepo:.2f} b{CMd.sepb:.2f})'); break
            rc = CMd.step(f, g, m, v)
            if 'mask' not in rc: why = bad + ' / ' + rc['why']; break
            r = rc; mg = r['mask']; ncol += 1
            if mg.sum() < HP['MINPX']: why = bad + ' / colour small'; break
            if mg[:b_].any() or mg[-b_:].any() or mg[:, :b_].any() or mg[:, -b_:].any(): why = 'border'; break
            cov = max([(mg & c).sum() / max(mg.sum(), 1) for c in conf_at(g)] + [0])
            if cov >= HP['RA']: why = 'reanchor'; break
            cd = float(np.linalg.norm(mean_lab(Hd.lab(g), mg) - col0))
        sh = np.array(r['shift'], float); P[g] = P[f] + sh; A[g] = float(mg.sum()); v = 0.5 * v + 0.5 * sh
        # still test over the last SW s (rotation-compensated position + area)
        win = [h for h in P if abs(T[h] - T[g]) <= HP['SW'] + 1e-6 and (h - g) * direction <= 0]
        if abs(T[min(win, key=lambda h: (h - g) * direction)] - T[g]) >= HP['SW'] - 0.07:
            st = max(np.linalg.norm(P[h] - P[g]) for h in win) < HP['SD'] and max(abs(np.log(A[h] / A[g])) for h in win) < HP['SA']
        else: st = False
        if st:
            if still0 is None: still0 = min(win, key=lambda h: (h - g) * direction)
        else: still0 = None
        held[g] = mg; info.append((g, round(r['res1'], 1), round(r['res2'], 1), round(cd, 1), r['sc']))
        if still0 is not None and abs(T[g] - T[still0]) > limit:
            for h in list(held):
                if abs(T[h] - T[still0]) > limit + 1e-6: held.pop(h)
            why = 'still'; break
        m = mg; f = g
    return held, dict(obj=int(oi), f0=int(f0), dir=direction, n=len(held), ncol=ncol, cm=None if CMd is None else (round(CMd.sepo, 2), round(CMd.sepb, 2)), why=why, rr=None if rr is None else round(rr, 2), thr=round(thr, 2),
                      steps=info[:3] + info[-3:])


def main():
    st, tags = sys.argv[1], sys.argv[2:]
    IN, OUT = os.environ['IN'], os.environ['OUT']; os.makedirs(OUT, exist_ok=True)
    hl = open(os.environ.get('HLOG', f'{OUT}/holdlog.jsonl'), 'a'); tt = time.time(); nfr = 0; nheld = 0
    for tag in tags:
        clip = C.clip_of(st, tag); Hd = Holder(clip); t1 = time.time(); nf = 0
        for fn in sorted(glob.glob(f'{IN}/{tag}_*.pkl')):
            A = pickle.load(open(fn, 'rb')); a, b = A['a'], A['b']; nf += b - a + 1
            if not HP['HOLD']:
                pickle.dump(A, open(f'{OUT}/{os.path.basename(fn)}', 'wb')); continue
            tracks = {}; CONF = {}
            for f, v in A['frames'].items():
                for oi, p in v:
                    u = C.up(p); tracks.setdefault(oi, {})[f] = u; CONF.setdefault(f, []).append(u)
            conf_at = lambda g: CONF.get(g, [])
            add = {}
            for oi, tr in tracks.items():
                if len(tr) < HP['NMIN']: continue
                fs = sorted(tr); runs = [[fs[0]]]
                for f in fs[1:]:
                    if f == runs[-1][-1] + 1: runs[-1].append(f)
                    else: runs.append([f])
                for run in runs:
                    for f0, dr in ((run[-1], 1), (run[0], -1)):
                        held, ev = hold(Hd, tr, oi, f0, dr, a, b, conf_at, None)
                        ev['tag'] = tag; hl.write(json.dumps(ev) + '\n')
                        for g, mg in held.items(): add.setdefault(g, []).append((100000 + oi, mg))
            fr = {f: list(v) for f, v in A['frames'].items()}
            for g, lst in add.items():
                out = [C.up(p) for _, p in fr.get(g, [])]
                for hid, mg in lst:
                    if any((mg & o).sum() >= HP['RA'] * mg.sum() for o in out): continue
                    fr.setdefault(g, []).append((hid, pack(mg))); out.append(mg); nheld += 1
            Bd = dict(A); Bd['frames'] = fr; Bd['hold64'] = dict(HP)
            pickle.dump(Bd, open(f'{OUT}/{os.path.basename(fn)}', 'wb'))
        nfr += nf
        with open(f'{OUT}/time_{tag}.txt', 'w') as fh: fh.write(f'{time.time() - t1:.2f} {nf} {Hd.nstep} {Hd.tstep:.2f} {Hd.tcol:.2f}\n')
    print(f'hold64 {st} {len(tags)} tags {nfr} frames, {nheld} held regions added, {time.time() - tt:.0f} s', flush=True)


if __name__ == '__main__':
    main()
