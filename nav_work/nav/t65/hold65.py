"""t65/hold65.py = t64/hold64.py + continuous self-verification (design 055 §115, flags MOVE / ST / ANC / BGK / BGC, see the T65 block below).
hold64 doc: SET TAG [TAG ...]: T64 APPEARANCE HOLD (design 055 §114) on top of a finished detector + post-filter + combo output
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
sys.path.insert(0, f'{C.N}/t61e'); import pf61e as PF
import bg65 as BG
PC = PF.P
import numpy as np, cv2
H, W = C.H, C.W
HP = dict(HOLD=1, NMIN=2, RF=8.0, MF=2.0, AMB=0.8, LABD=20.0, VIS=0.6, MINPX=20, SD=1.5, SA=0.1, SW=1.0, STILLF=3.0, STILLB=0.5,
          RA=0.3, R0=4, SCL=0.05, PAD=3, SMALL=400,
          PBA=20.0, PBK=3.0, PBF=0.25, RRMAX=12.0, BORD=2, VMIN=0.0, TRIM=0, MOVE=1, STOPCK=1, ST=1, ANC=1, BGK=1, BGC=0, NOMOVE=0.5, NMKEEP=0.2, MVT=2.5, GR=1.3, MCOS=0.3, MGS=0.15, STLAG=3, STRR=0, GL2=0.6, PXMOV=1, PXS=0.85, PXM=0.03, STCH=15.0, GLB=0.5, KEEPMIN=0.25, GROWMAX=1.3, CM=1, KO=3, KB=6, CR=0.7, TC=25.0, SEPO=0.6, SEPB=0.1, CAR0=0.5, CAR1=1.6, AMBC=0.5, RING=8)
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



# ---------------- T65 self-verification (design 055 §115)
TT = dict(mov=0.0, st=0.0, bg=0.0, anc=0.0, bgc=0.0)
def moving(clip, TRK, S, g, dirn, cache):
    """many-lag test (item 1): displacement of the region vs its ring-registered static surroundings (rotation warp + ring re-registration =
    rotation compensation + static-parallax tolerance, pf61c.reldisp) from g - dirn L to g, L = 2 / 4 / 8: a real mover's displacement grows
    with lag in one direction (|D_Lmax| >= MVT, >= GR |D_Lmin|, cos >= MCOS); sway stays bounded. Growing / shrinking (carried scale) counts.
    Returns True / False / None (untestable)."""
    t0 = time.time(); Ds = []
    for L in (2, 4, 8):
        h = g - dirn * L
        if h in TRK:
            q = PC.reldisp(clip, h, TRK[h], g, TRK[g], cache)
            if q is not None: Ds.append((L, q[0], h))
    TT['mov'] += time.time() - t0
    if not Ds: return None
    Lm, Dm, hm = Ds[-1]; n1 = np.linalg.norm(Dm)
    if S is not None and hm in S and g in S and abs(np.log(S[g] / S[hm])) >= HP['MGS']: return True
    if n1 < HP['MVT']: return False
    if len(Ds) == 1: return True
    L0, D0, _ = Ds[0]; n0 = np.linalg.norm(D0)
    return bool(n1 >= HP['GR'] * n0 and (n0 < 0.5 or float(D0 @ Dm) / (n0 * n1) >= HP['MCOS']))


def light_check(Hd, g, mg, excl, v):
    """item 2: see-through test re-run on a held frame. Lags: the item-4 far lags (the mover has moved more than its own size, so the spot
    under the region is uncovered at g -/+ L; a short lag compares a camera-followed smooth sphere with itself), both sides where available,
    rotation warp only (ring re-registration would lock onto the mover on a textureless floor). Light / reflection = 'light' at some far lag and
    'object' at none (texture of the surface kept under the region) -> True. Slow region (no far lag): untestable (a stopped region is its own see-through)."""
    t0 = time.time(); clip = Hd.clip; d = 2 * np.sqrt(mg.sum() / np.pi)
    lg = BG.lags_for(clip, g, d, v)
    if not lg: TT['st'] += time.time() - t0; return False, 'slow (untestable)'
    L = lg[0]
    ks = [k for k in (g - L, g + L) if 0 <= k < clip.n]; vds = []
    for k in ks:
        Hm, _, _ = PF.rot_H(clip, g, k)
        Lk = cv2.warpPerspective(Hd.lab(k), Hm, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        ch = mg & (np.sqrt(((Hd.lab(g) - Lk) ** 2).sum(-1)) > HP['STCH'])
        if ch.sum() < 8: vds.append('nochange'); continue
        PF.CUR['excl'] = excl | mg
        try: vd, info = PF.see_through(clip, g, k, ch, (0.0, 0.0))
        except Exception as e: vd, info = 'unknown', dict(err=str(e))
        if os.environ.get('STDBG'): print(k, info)
        vds.append(vd)
    TT['st'] += time.time() - t0
    lt = [x for x in vds if x != 'nochange']
    return ('light' in lt) and ('object' not in lt), ','.join(vds)


def vel_of(clip, tr, f, cache):
    for L in (1, 2, -1, -2):
        h = f - L
        if h in tr:
            q = PC.reldisp(clip, h, tr[h], f, tr[f], cache) if L > 0 else PC.reldisp(clip, f, tr[f], h, tr[h], cache)
            if q is not None: return q[0] / abs(L)
    return np.zeros(2)


def bg_apply(clip, g, mg, v, excl, objcols, BS, a0=None):
    """item 4: per-pixel static background + colour-zone separation; returns new mask or None (all background)"""
    t0 = time.time(); r = BG.check(clip, g, mg, v, excl=excl, objcols=objcols)
    BS['calls'] += 1; BS['rem'] += r.get('nrem', 0); BS['add'] += r.get('nadd', 0); BS['unkf'] += int(r.get('unkframe', False))
    if r.get('unkframe'): BS.setdefault('unkl', []).append(int(g))
    BS['untest'] += int(r.get('why', '') != 'ok'); BS['lead'] += r.get('lead', 0); BS['trail'] += r.get('trail', 0)
    k = r['keep']
    if k.sum() > HP['GROWMAX'] * (a0 if a0 else mg.sum()) or k.sum() > HP['GROWMAX'] * mg.sum(): k = k & mg   # snap completes closed zones, never beyond GROWMAX x the anchor
    TT['bg'] += time.time() - t0
    if k.sum() < max(HP['MINPX'], HP['KEEPMIN'] * mg.sum()): return None, r
    return k, r


def hold(Hd, tr, oi, f0, direction, a, b, conf_at, BS):
    """hold object oi (confirmed masks tr) from confirmed frame f0 in direction (+1 / -1) inside [a, b]."""
    clip = Hd.clip; T = clip.T
    m = tr[f0]; col0 = mean_lab(Hd.lab(f0), m); cache = {}
    ev0 = dict(obj=int(oi), f0=int(f0), dir=direction, n=0, ncol=0, cm=None, steps=[])
    v = np.zeros(2); rr = None; fp = f0 - direction
    if fp in tr:
        r = Hd.step(fp, f0, tr[fp], np.zeros(2))
        if 'mask' in r:
            rr = r['res1']; v = np.array(r['shift'], float)
            iou = (r['mask'] & m).sum() / max((r['mask'] | m).sum(), 1)
            if iou < 0.3: v = np.zeros(2)
    thr = max(HP['RF'], HP['MF'] * rr) if rr is not None else HP['RF'] * HP['MF'] * 0.75
    pbt = max(HP['PBA'], HP['PBK'] * (rr if rr is not None else HP['RF'])); Hd.pbt = pbt
    if rr is not None and rr > HP['RRMAX']:
        return {}, dict(ev0, why=f'unstable rr {rr:.1f}', rr=round(rr, 2))
    # item 3: anchors - static / glued anchors refused (positive evidence of no own motion)
    objcols = None
    if HP['ANC']:
        t0 = time.time()
        oth = np.zeros((H, W), bool)
        for c in conf_at(f0):
            if not (c == m).all(): oth |= c
        ra = BG.check(clip, f0, m, vel_of(clip, tr, f0, cache), excl=oth)
        objcols = ra.get('objcols'); TT['anc'] += time.time() - t0
        if ra.get('why') == 'ok' and ra['nbg'] >= HP['GLB'] * m.sum() and ra['nmov'] < 0.2 * m.sum():
            return {}, dict(ev0, why=f"static anchor bg {ra['nbg']}/{int(m.sum())}")
        r2 = BG.check(clip, f0, m, np.zeros(2), excl=oth, nbforce=[(-1, f0 - 8), (-1, f0 - 15), (1, f0 + 8), (1, f0 + 15)])
        if r2.get('why') == 'ok' and (r2['nbg2'] >= HP['GL2'] * m.sum() or (r2['nbg'] >= HP['PXS'] * m.sum() and r2['nmov'] < HP['PXM'] * m.sum())):
            TT['anc'] += time.time() - t0
            return {}, dict(ev0, why=f"anchor mostly static both sides {r2['nbg2']}/{int(m.sum())}")
        TT['anc'] += time.time() - t0
        if HP['BGK'] and ra['keep'].sum() >= max(HP['MINPX'], HP['KEEPMIN'] * m.sum()) and ra['keep'].sum() <= HP['GROWMAX'] * m.sum():
            m = ra['keep']; col0 = mean_lab(Hd.lab(f0), m)      # carry the background-free anchor (template + colour reference)
    m0 = m; TRK = {f: tr[f] for f in tr}; S = {f: 1.0 for f in tr}; vlast = None; nstop = 0
    an_mov = False
    if HP['MOVE']:
        for f in (f0, f0 - direction, f0 - 2 * direction):
            if f in tr and moving(clip, TRK, S, f, direction, cache): an_mov = True; break
    held = {}; P = {f0: np.zeros(2)}; A = {f0: float(m.sum())}; f = f0; why = 'chunk end'; still0 = None; info = []
    last_mov = f0 if an_mov else None; ever = an_mov; nlight = 0; pmv = an_mov; pxs = None; LV = []; LB = []
    limit = HP['STILLF'] if direction > 0 else HP['STILLB']
    if HP['VMIN'] > 0 and direction > 0 and (rr is None or np.hypot(*v) < HP['VMIN']): limit = HP['STILLB']
    CMd = ColourModel(Hd, f0, m) if HP['CM'] else None; ncol = 0
    while True:
        g = f + direction
        if g < a or g > b: break
        if g in tr: why = 'joined'; break
        r = Hd.step(f, g, m, v)
        if 'mask' not in r or r['vis'] < HP['VIS'] or r['mask'].sum() < HP['MINPX']: why = 'left view'; break
        mg = r['mask']; mtpl = mg
        b_ = HP['BORD']
        if mg[:b_].any() or mg[-b_:].any() or mg[:, :b_].any() or mg[:, -b_:].any(): why = 'border'; break
        cov = max([(mg & c).sum() / max(mg.sum(), 1) for c in conf_at(g)] + [0])
        if cov >= HP['RA']: why = 'reanchor'; break
        bad = None; cd = float(np.linalg.norm(mean_lab(Hd.lab(g), mg) - col0))
        pbf = float((r['E'] > pbt).mean()) if len(r['E']) else 1.0
        if r['res1'] > thr: bad = f"mismatch {r['res1']:.1f}>{thr:.1f}"
        elif pbf > HP['PBF']: bad = f"partial mismatch {pbf:.2f}"
        elif r['res1'] > HP['AMB'] * r['res2']: bad = f"ambiguous {r['res1']:.1f}/{r['res2']:.1f}"
        elif cd > HP['LABD']: bad = f'colour {cd:.1f}'
        if bad:
            if CMd is None or not CMd.ok: why = bad + ('' if CMd is None else f' (colour model unusable o{CMd.sepo:.2f} b{CMd.sepb:.2f})'); break
            rc = CMd.step(f, g, m, v)
            if 'mask' not in rc: why = bad + ' / ' + rc['why']; break
            r = rc; mg = r['mask']; mtpl = mg; ncol += 1
            if mg.sum() < HP['MINPX']: why = bad + ' / colour small'; break
            if mg[:b_].any() or mg[-b_:].any() or mg[:, :b_].any() or mg[:, -b_:].any(): why = 'border'; break
            cov = max([(mg & c).sum() / max(mg.sum(), 1) for c in conf_at(g)] + [0])
            if cov >= HP['RA']: why = 'reanchor'; break
            cd = float(np.linalg.norm(mean_lab(Hd.lab(g), mg) - col0))
        sh = np.array(r['shift'], float); P[g] = P[f] + sh; A[g] = float(mg.sum()); v = 0.5 * v + 0.5 * sh
        sc = r['sc'] if r.get('mode') != 'C' else 1.0
        excl = np.zeros((H, W), bool)
        for c in conf_at(g): excl |= c
        # item 4: per-pixel background removal of the carried mask
        if HP['BGK']:
            k_, rb = bg_apply(clip, g, mg, v, excl, objcols, BS, a0=float(m0.sum()))
            if k_ is None: why = 'background'; break
            if rb.get('objcols') is not None and objcols is None: objcols = rb['objcols']
            mg = k_
        # item 2: light / reflection re-test
        if HP['ST']:
            lt, lw = light_check(Hd, g, mg, excl, v); LV.append((int(g), lw))
            LB.append(bool(lt))
            if HP['ST'] == 1 and lt and (lw == 'light,light' or sum(LB[-4:]) >= 2): why = 'light ' + lw; break   # agreement: both sides or 2 of the last 4
        TRK[g] = mtpl; S[g] = S[f] * sc      # motion is measured on the carried (template-placed) mask, not on the trimmed / snapped one
        if HP['MOVE']:
            mv0 = moving(clip, TRK, S, g, direction, cache)
            if HP['PXMOV'] and mv0 and (len(held) % 5 == 0 or pxs is None):
                # per-px veto: static parallax of a near structure can look like motion vs the ring; the epipolar per-px test at lags 8 / 15
                # both sides decides: (almost) no px differ from the static prediction on both sides -> no own motion (5 frames)
                t0 = time.time(); r3 = BG.check(clip, g, mtpl, np.zeros(2), excl=excl, nbforce=[(-1, g - 8), (-1, g - 15), (1, g + 8), (1, g + 15)])
                TT['mov'] += time.time() - t0
                pxs = bool(r3.get('why') == 'ok' and r3['nbg'] >= HP['PXS'] * mtpl.sum() and r3['nmov'] < HP['PXM'] * mtpl.sum())
            if pxs: mv0 = False
            mv = bool(mv0) and pmv; pmv = bool(mv0)   # persistent: 2 consecutive frames
            if mv: last_mov = g; ever = True; vlast = v.copy(); nstop = 0
            elif last_mov is not None and HP['STOPCK'] and direction > 0:
                # stopped after moving: the spot must have shown background before the object arrived (frames >= its own size of travel
                # before the last motion); a static structure the carried shape slid onto matches those frames -> not a stopped target
                if nstop % 5 == 0 and vlast is not None and np.hypot(*vlast) > BG.BP['MINV']:
                    t0 = time.time(); dd_ = 2 * np.sqrt(mg.sum() / np.pi); L_ = int(np.ceil((dd_ + BG.BP['LMARG']) / np.hypot(*vlast)))
                    hs = [(-1, last_mov - L_), (-1, last_mov - int(1.5 * L_))]
                    rs_ = BG.check(clip, g, mg, v, excl=excl, nbforce=hs) if L_ <= 3 * BG.BP['LMAX'] else {}
                    TT['bg'] += time.time() - t0
                    if rs_.get('why') == 'ok' and rs_['nbg'] >= HP['GLB'] * mg.sum() and rs_['nmov'] < 0.2 * mg.sum():
                        held[g] = mg
                        for h in list(held):
                            if (h - last_mov) * direction > 0: held.pop(h)
                        why = f"static after stop bg {rs_['nbg']}/{int(mg.sum())}"; break
                nstop += 1
            held[g] = mg; info.append((g, round(r['res1'], 1), round(r['res2'], 1), round(cd, 1), r['sc'], int(bool(mv))))
            if last_mov is None:
                if abs(T[g] - T[f0]) > HP['NOMOVE']:
                    for h in list(held):
                        if abs(T[h] - T[f0]) > HP['NMKEEP'] + 1e-6: held.pop(h)
                    why = 'no own motion'; break
            elif abs(T[g] - T[last_mov]) > limit:
                for h in list(held):
                    if (h - last_mov) * direction > 0 and abs(T[h] - T[last_mov]) > limit + 1e-6: held.pop(h)
                why = 'still'; break
        else:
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
    return held, dict(ev0, n=len(held), ncol=ncol, cm=None if CMd is None else (round(CMd.sepo, 2), round(CMd.sepb, 2)), why=why,
                      rr=None if rr is None else round(rr, 2), thr=round(thr, 2), anmov=an_mov, ever=ever, lv=LV, steps=info[:3] + info[-3:])


def main():
    st, tags = sys.argv[1], sys.argv[2:]
    IN, OUT = os.environ['IN'], os.environ['OUT']; os.makedirs(OUT, exist_ok=True)
    hl = open(os.environ.get('HLOG', f'{OUT}/holdlog.jsonl'), 'a'); tt = time.time(); nfr = 0; nheld = 0
    for tag in tags:
        clip = C.clip_of(st, tag); Hd = Holder(clip); t1 = time.time(); nf = 0
        BS = dict(calls=0, rem=0, add=0, unkf=0, untest=0, lead=0, trail=0); BC = dict(calls=0, rem=0, add=0, unkf=0, untest=0, lead=0, trail=0, dropped=0)
        for k_ in TT: TT[k_] = 0.0
        for fn in sorted(glob.glob(f'{IN}/{tag}_*.pkl')):
            A = pickle.load(open(fn, 'rb')); a, b = A['a'], A['b']; nf += b - a + 1
            if not HP['HOLD'] and not HP['BGC']:
                pickle.dump(A, open(f'{OUT}/{os.path.basename(fn)}', 'wb')); continue
            fr = {f: list(v) for f, v in A['frames'].items()}
            if HP['BGC']:
                # item 4 on the confirmed (detector) regions: variant T65c
                t0 = time.time(); tb0 = TT['bg']; trk = {}
                for f, v in fr.items():
                    for oi, p in v: trk.setdefault(oi, {})[f] = C.up(p)
                newfr = {f: [] for f in fr}     # keep every chunk frame (the scorers use the frame keys)
                for f, v in fr.items():
                    allm = [C.up(p) for _, p in v]
                    for j, (oi, p) in enumerate(v):
                        m = allm[j]; ex = np.zeros((H, W), bool)
                        for jj, mm in enumerate(allm):
                            if jj != j: ex |= mm
                        k_, rb = bg_apply(clip, f, m, vel_of(clip, trk[oi], f, {}), ex, None, BC)
                        if k_ is None:
                            # a detector region goes only on positive static evidence (most px static-consistent); else it stays as it was
                            if rb.get('why') == 'ok' and rb.get('nbg', 0) >= HP['GLB'] * m.sum(): BC['dropped'] += 1; continue
                            k_ = m
                        newfr.setdefault(f, []).append((oi, pack(k_)))
                fr = newfr; TT['bgc'] += time.time() - t0; TT['bg'] = tb0
            tracks = {}; CONF = {}
            for f, v in fr.items():
                for oi, p in v:
                    u = C.up(p); tracks.setdefault(oi, {})[f] = u; CONF.setdefault(f, []).append(u)
            conf_at = lambda g: CONF.get(g, [])
            add = {}
            if HP['HOLD']:
                for oi, tr in tracks.items():
                    if len(tr) < HP['NMIN']: continue
                    if HP['ANC']:
                        t0 = time.time(); gl, gi = PC.glued(clip, tr, {}); TT['anc'] += time.time() - t0
                        if gl:
                            hl.write(json.dumps(dict(tag=tag, obj=int(oi), n=0, why='glued anchor', gi=gi)) + '\n'); continue
                    fs = sorted(tr); runs = [[fs[0]]]
                    for f in fs[1:]:
                        if f == runs[-1][-1] + 1: runs[-1].append(f)
                        else: runs.append([f])
                    for run in runs:
                        for f0, dr in ((run[-1], 1), (run[0], -1)):
                            held, ev = hold(Hd, tr, oi, f0, dr, a, b, conf_at, BS)
                            ev['tag'] = tag; hl.write(json.dumps(ev, default=str) + '\n')
                            for g, mg in held.items(): add.setdefault(g, []).append((100000 + oi, mg))
            for g, lst in add.items():
                out = [C.up(p) for _, p in fr.get(g, [])]
                for hid, mg in lst:
                    if any((mg & o).sum() >= HP['RA'] * mg.sum() for o in out): continue
                    fr.setdefault(g, []).append((hid, pack(mg))); out.append(mg); nheld += 1
            Bd = dict(A); Bd['frames'] = fr; Bd['hold65'] = dict(HP)
            pickle.dump(Bd, open(f'{OUT}/{os.path.basename(fn)}', 'wb'))
        nfr += nf
        with open(f'{OUT}/time_{tag}.txt', 'w') as fh:
            fh.write(f"{time.time() - t1:.2f} {nf} {Hd.nstep} {Hd.tstep:.2f} {Hd.tcol:.2f} {TT['mov']:.2f} {TT['st']:.2f} {TT['bg']:.2f} {TT['anc']:.2f} {TT['bgc']:.2f}\n")
        with open(f'{OUT}/bgstat_{tag}.json', 'w') as fh: json.dump(dict(held=BS, conf=BC), fh)
    print(f'hold65 {st} {len(tags)} tags {nfr} frames, {nheld} held regions added, {time.time() - tt:.0f} s', flush=True)


if __name__ == '__main__':
    main()
