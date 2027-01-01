"""t76/hold76.py = t72/hold72.py + two flags (defaults = T72 behaviour, bit-exact): GRM=1 (0: a change of the object's own size / carried
scale is NOT motion evidence - user 2026-12-31: only centre displacement counts; disables the MGS scale shortcut in moving(), the WS
scale_motion test and the area term of the MOVE=0 still test) and PRA=1 (0: a proposal object region, id % 100000 in [60000, 70000), does not
re-anchor = stop the hold of a NON-proposal object; T75 lost 40 hits this way).
"""
"""t70/hold70.py = t69/hold69.py + T70 (design 055 §120): CRM many-lag cover / reveal against the boundary's own static
parallax, MRG attached moving pieces merged / motion split, SAV stop-rule validity. All default off (= hold69).
t69/hold69.py = t68/hold68.py + T69 (design 055 §119): tex69 texture-statistics regions: TXS snap of held output masks, RQX
re-acquisition candidates = tex69 regions matched by region statistics vs the stored model, RQO light2 object required, RQSAT satellite
line refused, STS slow-object T65 light -> unknown, CRV cover / reveal own-motion evidence for slow objects. All default off.
t68/hold68.py = t67/hold67.py + T68 (design 055 §118): RQ appearance-memory re-acquisition after cannot-tell hold ends (dormant
model, predicted window, colour-separable unique candidate, no new motion proof, stop rule / static-structure refusal, backward fill;
re-acquired regions get id 300000 + obj) and DG gated deformable step (only within DGW s of measured own motion, refused when bg66 is
mostly unknown, light2 not object or a reflection satellite). T68a = RQ=1, T68b = DH=1,DG=1, T68 = both (all on SHO=1). hold67 doc:
t67/hold67.py = t66/hold66.py (T66c = HP SHO=1) + T67 deformable appearance hold (flag DH, default off; DHB border, UPD gradual update,
WS scale evidence, DHFL flow support; see the T67 block, design 055 §117). hold66 doc: t66/hold66.py = t65/hold65.py + T66 light / reflection / own-shadow tests (design 055 §116, flags LT2 / LANC / SAT / VSP / DROPC / SHC,
see the T66 block). hold65 doc: t65/hold65.py = t64/hold64.py + continuous self-verification (design 055 §115, flags MOVE / ST / ANC / BGK / BGC, see the T65 block below).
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
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t66')
import common61b as C
sys.path.insert(0, f'{C.N}/t61e'); import pf61e as PF
import bg66 as BG
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t69'); import tex69 as TX
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t70'); import t70lib as T7
PC = PF.P
import numpy as np, cv2
H, W = C.H, C.W
HP = dict(HOLD=1, NMIN=2, RF=8.0, MF=2.0, AMB=0.8, LABD=20.0, VIS=0.6, MINPX=20, SD=1.5, SA=0.1, SW=1.0, STILLF=3.0, STILLB=0.5,
          RA=0.3, R0=4, SCL=0.05, PAD=3, SMALL=400,
          PBA=20.0, PBK=3.0, PBF=0.25, RRMAX=12.0, BORD=2, VMIN=0.0, TRIM=0, MOVE=1, STOPCK=1, ST=1, ANC=1, BGK=1, BGC=0, NOMOVE=0.5, NMKEEP=0.2, MVT=2.5, GR=1.3, MCOS=0.3, MGS=0.15, STLAG=3, STRR=0, GL2=0.6, PXMOV=1, PXS=0.85, PXM=0.03, STCH=15.0, GLB=0.5, KEEPMIN=0.25, GROWMAX=1.3, CM=1, KO=3, KB=6, CR=0.7, TC=25.0, SEPO=0.6, SEPB=0.1, CAR0=0.5, CAR1=1.6, AMBC=0.5, RING=8)
HP.update(STA=0, STAT=3.0, STASTEP=3, VEB=0, MSPL=1, GRM=1, PRA=1, MRC=0, MRCA=1.25, MRCI=0.6, MRCR=12, MRCF=0.3)
VED = {}   # T72 VEB: oos72 drops (static-verified outline or slipped) of the current chunk, f -> [object ids]
HP.update(LT2=1, LANC=1, SAT=1, VSP=1, DROPC=0, SHC=0, SHZ=1, SHO=0, LTN=2, LTW=4, SATL=4, SATX=1.2, SATXF=0.3, SATM=1.5, SATG=4.0, SATW=1.6, SATC=0.35,
          BLA0=0.05, BLA1=0.8, BLP=0.6, BLS=0.015, BLL=4.0, BLD=0.02, SHB2=0.85, VSF=0.6, SLOWN=3)
for kv in [x for x in os.environ.get('HP', '').split(',') if x]:
    k, v = kv.split('=')
    if k in BG.BP: BG.BP[k] = type(BG.BP[k])(float(v))
    if k in HP: HP[k] = type(HP[k])(float(v))
BG.BP['SHZ'] = int(HP['SHZ'])
BG.BP['SHO'] = int(HP['SHO'])
def out_mask(mg, rb):
    """T66c (SHO=1): own-shadow px (bg66 'shz', computed on the carried T65-style mask) removed from the OUTPUT mask only; the carried
    template / matching / verification keep the mask without the shadow step. Largest piece kept; < half left -> output unchanged."""
    if not HP['SHO'] or rb is None or rb.get('shz') is None or not rb['shz'].any(): return mg
    k2 = mg & ~rb['shz']
    if k2.sum() < max(HP['MINPX'], 0.5 * mg.sum()): return mg
    n2, lb2, st2, _ = cv2.connectedComponentsWithStats(k2.astype(np.uint8), 8)
    return lb2 == 1 + int(np.argmax(st2[1:, 4])) if n2 > 2 else k2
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
    cv2.setRNGSeed(1234)     # T66: deterministic k-means (T65 results depended on the RNG state left by earlier clips)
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
TT = dict(mov=0.0, st=0.0, bg=0.0, anc=0.0, bgc=0.0, lt2=0.0, sat=0.0, vs=0.0, lanc=0.0, shc=0.0)
_QC = {}; MRCN = [0]
def _qcol(clip, f):
    """colour classes per px (blurred Lab quantised: L 16, a / b 10 units) = colour-boundary regions' interior colours"""
    k = (clip.tag, f)
    if k not in _QC:
        if len(_QC) > 24: _QC.pop(next(iter(_QC)))
        L = BG.blab(clip, f); q = (np.floor(L[..., 0] / 16) * 400 + np.floor(L[..., 1] / 10) * 20 + np.floor(L[..., 2] / 10)).astype(np.int32); _QC[k] = q
    return _QC[k]


def reldisp_mr(clip, a, ma, b, mb, cache):
    """T77 item 3 (MRC): displacement measured only on the part matched in both frames. As PC.reldisp (rotation warp + ring re-registration);
    when the outline changed (area ratio outside [1/MRCA, MRCA] or shape IoU after the centroid shift < MRCI: regions added / removed) the
    centroid shift is replaced by the shift that maximises the SAME-COLOUR overlap of the two masks (each colour class = the interiors of
    the colour regions, matched by their colours; px of regions present in one frame only find no partner and do not pull the shift),
    searched within MRCR px of the centroid shift. Matched part < MRCF of the smaller mask -> None (untestable)."""
    key = (a, b, 'mr')
    if key in cache: return cache[key]
    q = PC.reldisp(clip, a, ma, b, mb, cache)
    if q is None: cache[key] = None; return None
    d, iou, ar = q
    if (1 / HP['MRCA'] <= ar <= HP['MRCA']) and iou >= HP['MRCI']: cache[key] = q; return q
    Hm, _, _ = PC.rot_H(clip, b, a); off, J, ri = PC.rereg(clip, b, a, mb)
    if not ('dx' in ri and (off[0] or off[1]) and ri['rres'] < PC.PP['RRES'] and 0 <= ri['r0'] and ri['rres'] < PC.PP['RRGAIN'] * ri['r0']): off = (0.0, 0.0)
    Hh, Ww = mb.shape
    def wp(x, interp):
        y = cv2.warpPerspective(x, Hm, (Ww, Hh), flags=interp | cv2.WARP_INVERSE_MAP)
        return cv2.warpAffine(y, np.float32([[1, 0, -off[0]], [0, 1, -off[1]]]), (Ww, Hh), flags=interp)
    wa = wp(ma.astype(np.uint8), cv2.INTER_NEAREST) > 0; qa = wp(_qcol(clip, a).astype(np.float32), cv2.INTER_NEAREST).astype(np.int32); qb = _qcol(clip, b)
    R_ = int(HP['MRCR']); ys, xs = np.nonzero(wa | mb)
    if not len(xs): cache[key] = None; return None
    y0, y1, x0, x1 = max(ys.min() - R_ - 2, 0), min(ys.max() + R_ + 3, Hh), max(xs.min() - R_ - 2, 0), min(xs.max() + R_ + 3, Ww)
    A_ = np.where(wa[y0:y1, x0:x1], qa[y0:y1, x0:x1], -1); B_ = np.where(mb[y0:y1, x0:x1], qb[y0:y1, x0:x1], -1)
    ca, na = np.unique(A_[A_ >= 0], return_counts=True); cb_ = set(np.unique(B_[B_ >= 0]).tolist())
    hh, ww = A_.shape; cc = np.zeros((hh, ww))
    for c_, n_ in zip(ca, na):
        if n_ < 6 or c_ not in cb_: continue
        Fa = np.fft.rfft2((A_ == c_).astype(np.float32)); Fb = np.fft.rfft2((B_ == c_).astype(np.float32)); cc += np.fft.irfft2(Fb * np.conj(Fa), s=(hh, ww))
    cx, cy = int(round(d[0])), int(round(d[1])); best = (-1.0, d)
    for sy in range(cy - R_, cy + R_ + 1):
        for sx in range(cx - R_, cx + R_ + 1):
            v = cc[sy % hh, sx % ww]
            if v > best[0] + 1e-6 or (abs(v - best[0]) <= 1e-6 and np.hypot(sx - d[0], sy - d[1]) < np.hypot(best[1][0] - d[0], best[1][1] - d[1])): best = (v, np.array([sx, sy], float))
    if best[0] < HP['MRCF'] * min(wa.sum(), mb.sum()): cache[key] = None; return None
    MRCN[0] += 1
    cache[key] = (best[1], iou, ar); return cache[key]


def moving(clip, TRK, S, g, dirn, cache):
    """many-lag test (item 1): displacement of the region vs its ring-registered static surroundings (rotation warp + ring re-registration =
    rotation compensation + static-parallax tolerance, pf61c.reldisp) from g - dirn L to g, L = 2 / 4 / 8: a real mover's displacement grows
    with lag in one direction (|D_Lmax| >= MVT, >= GR |D_Lmin|, cos >= MCOS); sway stays bounded. Growing / shrinking (carried scale) counts.
    Returns True / False / None (untestable)."""
    t0 = time.time(); Ds = []
    for L in (2, 4, 8):
        h = g - dirn * L
        if h in TRK:
            q = (reldisp_mr if HP['MRC'] else PC.reldisp)(clip, h, TRK[h], g, TRK[g], cache)
            if q is not None: Ds.append((L, q[0], h))
    TT['mov'] += time.time() - t0
    if not Ds: return None
    Lm, Dm, hm = Ds[-1]; n1 = np.linalg.norm(Dm)
    if HP['GRM'] and S is not None and hm in S and g in S and abs(np.log(S[g] / S[hm])) >= HP['MGS']: return True   # growing / shrinking = motion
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
    BS['untest'] += int(r.get('why', '') != 'ok'); BS['lead'] += r.get('lead', 0); BS['trail'] += r.get('trail', 0); BS['shz'] = BS.get('shz', 0) + r.get('nshz', 0)
    k = r['keep']
    if k.sum() > HP['GROWMAX'] * (a0 if a0 else mg.sum()) or k.sum() > HP['GROWMAX'] * mg.sum(): k = k & mg   # snap completes closed zones, never beyond GROWMAX x the anchor
    TT['bg'] += time.time() - t0
    if k.sum() < max(HP['MINPX'], HP['KEEPMIN'] * mg.sum()): return None, r
    return k, r


# ---------------- T66 light / reflection / own shadow (design 055 §116)
def _cen(m): ys, xs = np.nonzero(m); return np.array([xs.mean(), ys.mean()]) if len(xs) else None
def _box(m): ys, xs = np.nonzero(m); return xs.min(), xs.max(), ys.min(), ys.max()
def _chroma(img, m):
    b = img[m].astype(np.float32); sm = b.sum(1, keepdims=True) + 3.0; return np.median(b[:, 1:] / sm, 0), float(np.median(b.mean(1)))


def blend_colour(clip, g, mg, host, excl):
    """colour of a satellite region vs the floor around it (ring 3..8 px outside every region) and the host object:
    shadow-like  = darker (grey ratio <= SHB2) with the floor's rg chromaticity (dist <= BLD, < BLP x dist to the host);
    reflection-like = chromaticity shifted from the floor TOWARDS the host's (projection alpha in [BLA0, BLA1] of the floor->host vector,
                      perpendicular part <= BLP x |shift|), or an achromatic gain change (|shift| <= BLS, |grey change| >= BLL).
    A second real object of the host's own colour is not a blend (alpha > BLA1). Returns 'shadow' | 'reflection' | None."""
    img = cv2.blur(clip.img(g), (3, 3))
    md = cv2.dilate(mg.astype(np.uint8), np.ones((17, 17), np.uint8)) > 0; mi = cv2.dilate(mg.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    ring = md & ~mi & ~(cv2.dilate((excl | host).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
    if ring.sum() < 20 or host.sum() < 10: return None
    cr, gr = _chroma(img, mg); cf, gf = _chroma(img, ring); co, _ = _chroma(img, host)
    s_ = cr - cf; d_ = co - cf; ns, nd = float(np.linalg.norm(s_)), float(np.linalg.norm(d_))
    if gr <= HP['SHB2'] * gf and ns <= HP['BLD'] and ns < HP['BLP'] * float(np.linalg.norm(cr - co)): return 'shadow'
    if ns <= HP['BLS'] and abs(gr - gf) >= HP['BLL']: return 'reflection'
    if nd >= 0.02:
        al = float(s_ @ d_) / nd ** 2; perp = float(np.linalg.norm(s_ - al * d_))
        if HP['BLA0'] <= al <= HP['BLA1'] and perp <= HP['BLP'] * max(ns, 1e-6): return 'reflection'
    return None


def satellite(clip, g, mg, hist, oi, confi, direction, excl):
    """mirror-line / shadow-line SUPPORT cue: the region lies straight below another confirmed object O of the same frame (columns aligned:
    |cx_R - cx_O| <= SATC w_O + 2, width <= SATW w_O + 4, top below O's bottom - 1, gap <= SATG h_O + 4), O moved (rotation-compensated,
    >= SATM px over SATL frames) and the region moved with it column for column (|dx_R - dx_O| <= max(SATX, SATXF |dx_O|)) -> the region is
    O's mirror image / shadow on the floor IF its colour is a blend of the floor and O or the floor darkened (blend_colour). Used only together
    with a gain see-through verdict that is not 'object'. Returns ('shadow' | 'reflection', host id) or (None, why)."""
    t0 = time.time(); cR = _cen(mg); x0, x1, y0, y1 = _box(mg); wR = x1 - x0 + 1
    best = (None, 'no host')
    for hid, O in confi.get(g, []):
        if hid == oi or O.sum() < 10 or (O & mg).any(): continue
        a0, a1, b0, b1 = _box(O); wO, hO = a1 - a0 + 1, b1 - b0 + 1; cO = _cen(O)
        if not (abs(cR[0] - cO[0]) <= HP['SATC'] * wO + 2 and wR <= HP['SATW'] * wO + 4 and y0 >= b1 - 1 and y0 - b1 <= HP['SATG'] * hO + 4): continue
        h = None
        for L in (int(HP['SATL']), 2):
            hh_ = g - direction * L
            if hh_ in hist and any(q == hid for q, _ in confi.get(hh_, [])): h = hh_; break
        if h is None: best = (None, 'host untracked'); continue
        Oh = [M_ for q, M_ in confi[h] if q == hid][0]; Hm = homog(clip, h, g)
        def wc(c): p = Hm @ np.array([c[0], c[1], 1.0]); return p[:2] / p[2]
        dO = cO - wc(_cen(Oh)); dR = cR - wc(_cen(hist[h]))
        if np.hypot(*dO) < HP['SATM']: best = (None, 'host still'); continue
        if abs(dR[0] - dO[0]) > max(HP['SATX'], HP['SATXF'] * abs(dO[0])): best = (None, f'not lockstep {dR[0]:.1f}/{dO[0]:.1f}'); continue
        bc = blend_colour(clip, g, mg, O, excl)
        if bc is None: best = (None, 'no blend'); continue
        TT['sat'] += time.time() - t0; return bc, int(hid)
    TT['sat'] += time.time() - t0
    return best


def light2(clip, g, mg, v, excl, hist, oi, confi, direction, rb=None, slow_ok=True):
    """T66 per-frame light / reflection / shadow verdict of a region: gain see-through (bg66.gain_verdict at the far lags; slow region ->
    fixed lags 8 / 15 both sides = a pulsing light changes in place with only a gain) + satellite support. 'light' if gain light, or satellite
    and gain not object; 'object' if gain object; else 'unknown' (never evidence). Returns (verdict, detail)."""
    t0 = time.time()
    if rb is None or rb.get('why') != 'ok':
        rb = BG.check(clip, g, mg, v, excl=excl) if rb is None else rb
        if rb.get('why') != 'ok' and slow_ok:
            rb = BG.check(clip, g, mg, np.zeros(2), excl=excl, nbforce=[(-1, g - 8), (-1, g - 15), (1, g + 8), (1, g + 15)])
    gv, gd = rb.get('gain', ('unknown', 'untestable')) if rb.get('why') == 'ok' else ('unknown', 'untestable')
    TT['lt2'] += time.time() - t0
    sat = satellite(clip, g, mg, hist, oi, confi, direction, excl) if HP['SAT'] else (None, 'off')
    if gv == 'light': return 'light', f'gain {gd} sat {sat[0]}'
    if gv == 'object': return 'object', f'gain {gd}'
    if sat[0] is not None: return 'light', f'sat {sat[0]} host {sat[1]} gain {gd}'
    return 'unknown', f'gain {gd} sat {sat[1]}'


def virtual_static(clip, g, m, excl):
    """parallax cue: the region is static at an inverse depth BEHIND the surface around it (rho = VSF x and 0 x the ring fit) on both sides
    at lags 8 / 15 (>= PXS static px, < PXM moving px) while not static at the surface depth = a mirror image (virtual depth below the floor)
    or a see-through view, no own motion."""
    t0 = time.time(); nb = [(-1, g - 8), (-1, g - 15), (1, g + 8), (1, g + 15)]
    for f_ in (HP['VSF'], 0.0):
        r = BG.check(clip, g, m, np.zeros(2), excl=excl, nbforce=nb, rhof=f_)
        if r.get('why') == 'ok' and r.get('fitn', 0) >= 15 and r['nbg2'] >= HP['PXS'] * m.sum() and r['nmov'] < HP['PXM'] * m.sum():
            TT['vs'] += time.time() - t0; return True, f_
    TT['vs'] += time.time() - t0; return False, None


def anchor_light(clip, tr, f0, direction, oi, confi, conf_at, cache, ra=None):
    """LANC: the anchor's own confirmed frames f0, f0 - dir, f0 - 2 dir judged by light2 (history = the confirmed track); >= LTN light and no
    object -> light / reflection / own-shadow anchor, refused."""
    t0 = time.time(); vs = []
    for j, f in enumerate([f0, f0 - direction, f0 - 2 * direction]):
        if f not in tr: continue
        oth = np.zeros((H, W), bool)
        for q, c in confi.get(f, []):
            if q != oi: oth |= c
        vd, dt = light2(clip, f, tr[f], vel_of(clip, tr, f, cache), oth, tr, oi, confi, direction, rb=ra if j == 0 else None)
        vs.append((int(f), vd, dt))
    TT['lanc'] += time.time() - t0
    nl = sum(v[1] == 'light' for v in vs); no = sum(v[1] == 'object' for v in vs)
    return (nl >= HP['LTN'] and no == 0), vs


# ---------------- T67 deformable appearance hold + gradual update + scale (walk-away / approach) evidence (design 055 §117)
HP.update(DH=0, DHB=1, UPD=1, WS=1, DHFL=1, DPMIN=4, DPG=1, DNC=0.6, DCH=8.0, DTX=4.0, DPW=1, DPN=3, DPT=0.2, DPR=1.0, DPA=0.85, DPC=0.5, DFV=0.7, DFW=0.3, DFT=0.3, DFS=1.5,
          DCOV=0.5, DSO=0.25, DSB=0.15, DA0=0.5, DA1=1.8, DAK0=0.3, DAK1=2.5, DGRW=0.5, DM=0.25, DAMB=0.5, UPA=0.3, UVM=0.4, UVB=0.3,
          WSL1=6, WSL2=12, WSG=0.05, WSR=0.92, WSB=0.97, DBA=0.7, DUA=1, DIOU=0.3)
for kv in [x for x in os.environ.get('HP', '').split(',') if x]:
    k, v = kv.split('=')
    if k in HP: HP[k] = type(HP[k])(float(v))
TT.update(dh=0.0, dhf=0.0, ws=0.0, upd=0.0)
DHS = dict(calls=0, ok=0, parts=0, flow=0, both=0, ends={}, ws_calls=0, ws_true=0, upd=0, border=0)


def _up(m, s): return m if s == 1 else cv2.resize(m.astype(np.uint8), (C.W * 2, C.H * 2), interpolation=cv2.INTER_NEAREST) > 0
def _down(m, s): return m if s == 1 else cv2.resize(m.astype(np.float32), (C.W, C.H), interpolation=cv2.INTER_AREA) >= 0.5
def _shiftm(m, dx, dy):
    return cv2.warpAffine(m.astype(np.uint8), np.float32([[1, 0, dx], [0, 1, dy]]), (m.shape[1], m.shape[0]), flags=cv2.INTER_NEAREST) > 0
def _dil(m, r): r = max(int(round(r)), 0); return cv2.dilate(m.astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8)) > 0 if r else m.copy()


def _search(Lg, T, Mk, cy, cx, RW):
    """masked Lab SSD search of template T (mask Mk) with top-left nominal (cy, cx) within +-RW; returns (dy, dx, r1, R map, iy, ix)"""
    Hs, Ws = Lg.shape[:2]; th, tw = T.shape[:2]
    sy0, sx0 = cy - RW, cx - RW; sy1, sx1 = cy + th + RW, cx + tw + RW
    S = np.full((sy1 - sy0, sx1 - sx0, 3), BIG, np.float32)
    a_, b_, c_, e_ = max(sy0, 0), min(sy1, Hs), max(sx0, 0), min(sx1, Ws)
    if a_ >= b_ or c_ >= e_: return None
    S[a_ - sy0:b_ - sy0, c_ - sx0:e_ - sx0] = Lg[a_:b_, c_:e_]
    n = Mk.sum()
    if n < 4: return None
    R = cv2.matchTemplate(S, T, cv2.TM_SQDIFF, mask=cv2.merge([Mk, Mk, Mk])); R = np.sqrt(np.maximum(R, 0) / (3 * n))
    iy, ix = np.unravel_index(np.argmin(R), R.shape)
    return iy - RW, ix - RW, float(R[iy, ix]), R, iy, ix


class DeformHold:
    """T67 item 1: deformable appearance hold, used when the rigid template step fails (mismatch / partial / ambiguous / colour drift / border).
    Shift evidence: (a) PART matching (the object's box split into <= DPN x DPN cells, each masked Lab cell matched on its own around the
    prediction; parts that agree within DPT x size give the shift; local shape change allowed), from the last VERIFIED key frame and from the
    previous frame (whichever gives more agreeing parts); (b) short-lag DIS flow (lag 1, rotation pre-warped, crop) on the previous mask:
    median flow, used when its spread is small and enough px are valid. Mask: colour zones (object colours vs the ring's colours) inside the
    dilated placed shape, never beyond it (an object-coloured region that continues far outside = joined to a neighbour -> cannot separate ->
    end); then the caller's per-px static background check (bg66). Ambiguity ends the hold: other object-coloured candidates in the window,
    parts and flow disagreeing, no part / flow support (low texture, unknown)."""
    def __init__(self, Hd, f0, m0, CMd, col0):
        self.Hd = Hd; self.key = (f0, m0); self.A0 = float(m0.sum())
        self.O = None if CMd is None else CMd.O.copy(); self.B = None if CMd is None else CMd.B.copy()
        # colour usable for the deformable hold when object-coloured px are rare in the ring (<= DSB) and cover >= DSO of the object; the
        # coverage test then asks for DCOV x the anchor's own object-coloured fraction (a partly ground-coloured animal keeps its partial cue)
        self.ok = CMd is not None and CMd.sepb <= HP['DSB'] and CMd.sepo >= HP['DSO']; self.sepo = CMd.sepo if CMd is not None else 0.0; self.strong = CMd is not None and CMd.ok; self.col0 = col0.copy()
    def like(self, X):
        do = dmin(X, self.O); db = dmin(X, self.B); return (do < HP['CR'] * db) & (do < HP['TC']), db < HP['CR'] * do
    def parts(self, fk, mk, g, base, s, RW, thr):
        """part matching of (fk, mk) in g; base = predicted shift (scale-s px) of the rotation-warped mk; returns dict or None"""
        Hd = self.Hd; Hs, Ws = C.H * s, C.W * s
        Hm = homog(Hd.clip, fk, g, s); mks = _up(mk, s)
        mw = cv2.warpPerspective(mks.astype(np.uint8), Hm, (Ws, Hs), flags=cv2.INTER_NEAREST) > 0
        if mw.sum() < HP['MINPX'] * s * s: return None
        Lw = cv2.warpPerspective(Hd.lab(fk, s), Hm, (Ws, Hs), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        y0, y1, x0, x1 = bbox(mw); hh, ww = y1 - y0, x1 - x0; cm = HP['DPMIN'] * s
        ny, nx = int(np.clip(hh // cm, 1, HP['DPN'])), int(np.clip(ww // cm, 1, HP['DPN']))
        Lg = Hd.lab(g, s); bx, by = int(round(base[0])), int(round(base[1])); P_ = []
        d = 2 * np.sqrt(mw.sum() / np.pi)
        for i in range(ny):
            for j in range(nx):
                cy0, cy1 = y0 + i * hh // ny, y0 + (i + 1) * hh // ny; cx0, cx1 = x0 + j * ww // nx, x0 + (j + 1) * ww // nx
                cmk = mw[cy0:cy1, cx0:cx1]
                if cmk.sum() < max(12 * s * s, 0.3 * cmk.size): continue
                q = self.part1(Lg, Lw, mw, (cy0, cy1, cx0, cx1), bx, by, RW, thr, s)
                if q is not None: P_.append(q)
        if HP['DPW'] and len(P_) <= 2:
            # small object: the whole carried shape is one more (gain-tolerant) part
            q = self.part1(Lg, Lw, mw, (y0, y1, x0, x1), bx, by, RW, thr, s)
            if q is not None: q['whole'] = True; P_.append(q)
        if not P_: return None
        good = [p for p in P_ if p['ok']]; out = dict(n=len(P_), nc=0, mw=mw, parts=P_)
        if len(good) < 2: return out
        med = np.median(np.array([p['d'] for p in good], float), 0); tol = max(1.5 * s, HP['DPT'] * d)
        cons = [p for p in good if np.hypot(*(np.array(p['d']) - med)) <= tol]
        out.update(nc=len(cons), med=med)
        if len(cons) >= 2 and len(cons) >= HP['DPC'] * len(P_):
            sh = np.array([p['d'] for p in cons], float).mean(0)
            pm = np.zeros((Hs, Ws), bool)       # deformable placement: agreeing parts at their own shift, the rest at the mean shift
            for p in P_:
                cy0, cy1, cx0, cx1 = p['box']; dd = p['d'] if p in cons else sh
                q = np.zeros((Hs, Ws), bool); q[cy0:cy1, cx0:cx1] = mw[cy0:cy1, cx0:cx1]; pm |= _shiftm(q, int(round(dd[0])), int(round(dd[1])))
            out.update(ok=True, shift=sh, pm=pm)
        return out
    def bgr(self, f, s):
        c = self.__dict__.setdefault('_bgr', {})
        if (f, s) not in c:
            if len(c) > 12: c.pop(next(iter(c)))
            c[(f, s)] = self.Hd.clip.img(f) if s == 1 else cv2.imread(f'{C.M.RUNS}/{self.Hd.clip.tag}_frames/{f:06d}.jpg')
        return c[(f, s)]
    def part1(self, Lg, Lw, mw, box, bx, by, RW, thr, s):
        """one part: DPG=1 gain-tolerant (shading / lighting change with posture): masked normalised correlation on L (gain + offset free)
        plus the chroma (a, b) residual at the best position; needs L texture (masked std >= DTX), ncc >= DNC, distinct (1 - ncc1 <= DPA x
        (1 - ncc2) away from the best), chroma residual <= DCH. DPG=0: masked Lab SSD (T64 style)."""
        cy0, cy1, cx0, cx1 = box; cmk = mw[cy0:cy1, cx0:cx1].astype(np.float32); T = Lw[cy0:cy1, cx0:cx1]
        if not HP['DPG']:
            r = _search(Lg, T, cmk, cy0 + by, cx0 + bx, RW)
            if r is None: return None
            dy, dx, r1, R, iy, ix = r
            yy, xx = np.mgrid[0:R.shape[0], 0:R.shape[1]]; far = np.hypot(yy - iy, xx - ix) >= max(2.0 * s, 0.3 * max(cy1 - cy0, cx1 - cx0))
            r2 = float(R[far].min()) if far.any() else np.inf
            return dict(box=box, d=(dx + bx, dy + by), r1=r1, r2=r2, ok=bool(r1 <= HP['DPR'] * thr and r1 <= HP['DPA'] * r2))
        tl = T[..., 0][cmk > 0]
        if len(tl) < 8 or tl.std() < HP['DTX']: return dict(box=box, d=(bx, by), r1=1.0, r2=1.0, ok=False, tex=False)
        Hs, Ws = Lg.shape[:2]; th, tw = T.shape[:2]; cy, cx = cy0 + by, cx0 + bx
        sy0, sx0 = cy - RW, cx - RW; sy1, sx1 = cy + th + RW, cx + tw + RW
        if sy0 < 0 or sx0 < 0 or sy1 > Hs or sx1 > Ws:
            a_, b_, c_, e_ = max(sy0, 0), min(sy1, Hs), max(sx0, 0), min(sx1, Ws)
            if b_ - a_ < th or e_ - c_ < tw: return None
            sy0, sy1, sx0, sx1 = a_, b_, c_, e_
        S = Lg[sy0:sy1, sx0:sx1]
        R = cv2.matchTemplate(np.ascontiguousarray(S[..., 0]), np.ascontiguousarray(T[..., 0]), cv2.TM_CCOEFF_NORMED, mask=cmk)
        R = np.nan_to_num(R, nan=-1.0, posinf=-1.0, neginf=-1.0)
        iy, ix = np.unravel_index(np.argmax(R), R.shape); n1 = float(R[iy, ix])
        yy, xx = np.mgrid[0:R.shape[0], 0:R.shape[1]]; far = np.hypot(yy - iy, xx - ix) >= max(2.0 * s, 0.3 * max(th, tw))
        n2 = float(R[far].max()) if far.any() else -1.0
        Sb = S[iy:iy + th, ix:ix + tw]; mm = cmk > 0
        chr_ = float(np.sqrt(((Sb[..., 1:][mm] - T[..., 1:][mm]) ** 2).sum(-1).mean()))
        dx, dy = sx0 + ix - cx0, sy0 + iy - cy0
        ok = n1 >= HP['DNC'] and (1 - n1) <= HP['DPA'] * (1 - n2) and chr_ <= HP['DCH']
        return dict(box=box, d=(float(dx), float(dy)), r1=round(1 - n1, 3), r2=round(1 - n2, 3), chr=round(chr_, 1), ok=bool(ok))
    def flow(self, f, g, m, v):
        """lag-1 DIS flow f -> rotation-prewarped g, pre-shifted by the predicted own shift v (DIS then finds only the residual), on a crop
        around m; small objects (< SMALL half px) at full resolution (the DIS patch must be smaller than the object). Valid px: photometric
        match within +-1 px (a small object is mostly outline). Returns (shift incl. v in half px, spread (half px), valid frac) or None"""
        t0 = time.time(); clip = self.Hd.clip; s = 2 if m.sum() < HP['SMALL'] else 1; Hs, Ws = C.H * s, C.W * s
        ms = _up(m, s); y0, y1, x0, x1 = bbox(ms); pd = 16 * s
        y0, y1, x0, x1 = max(0, y0 - pd), min(Hs, y1 + pd), max(0, x0 - pd), min(Ws, x1 + pd)
        if y1 - y0 < 16 or x1 - x0 < 16: TT['dhf'] += time.time() - t0; return None
        Hm = homog(clip, f, g, s)
        vx, vy = int(round(v[0] * s)), int(round(v[1] * s))
        # g pre-warped into f's frame and shifted by v: Ik(x) = g(Hm (x + v))
        Tm = np.float64([[1, 0, vx], [0, 1, vy], [0, 0, 1]]); Hc = Hm @ Tm @ np.float64([[1, 0, x0], [0, 1, y0], [0, 0, 1]])
        hh, ww = y1 - y0, x1 - x0
        Ik = cv2.warpPerspective(self.bgr(g, s), Hc, (ww, hh), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        inb = cv2.warpPerspective(np.ones((Hs, Ws), np.uint8), Hc, (ww, hh), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP) > 0
        Ir = self.bgr(f, s)[y0:y1, x0:x1]
        fl = C.M.dis().calc(C.M.gray(Ir), C.M.gray(Ik), None)
        yy, xx = np.mgrid[0:hh, 0:ww].astype(np.float32)
        Iw2 = cv2.remap(Ik, xx + fl[..., 0], yy + fl[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.int16)
        Irp = np.pad(Ir.astype(np.int16), ((1, 1), (1, 1), (0, 0)), mode='edge'); ph = None
        for dy in (0, 1, 2):
            for dx in (0, 1, 2):
                q = np.abs(Iw2 - Irp[dy:dy + hh, dx:dx + ww]).max(-1); ph = q if ph is None else np.minimum(ph, q)
        mr = ms[y0:y1, x0:x1]; val = mr & (ph < C.M.P['PHOTO']) & inb
        TT['dhf'] += time.time() - t0
        vf = float(val.sum() / max(mr.sum(), 1))
        if val.sum() < 6 * s * s: return None
        F = fl[val]; md = np.median(F, 0); spread = float(np.median(np.hypot(*(F - md).T)))
        return (md + np.array([vx, vy], float)) / s, spread / s, vf
    def colour_pos(self, g, mw, v, s, RW, d):
        """position from the object-coloured zones touching the dilated prediction: unique (no other candidate >= DAMB x its size within
        2 RW), not joined to a large outside region; shift = its centroid vs the warped mask's centroid (scale-s px)"""
        Hs, Ws = mw.shape; pm0 = _shiftm(mw, int(round(v[0] * s)), int(round(v[1] * s)))
        if not pm0.any(): return dict(why='colour left-view')
        R2 = 2 * RW; y0, y1, x0, x1 = bbox(pm0); y0, y1, x0, x1 = max(0, y0 - R2), min(Hs, y1 + R2), max(0, x0 - R2), min(Ws, x1 + R2)
        L = self.Hd.lab(g, s)[y0:y1, x0:x1]; ol, bl = self.like(L.reshape(-1, 3)); ol = ol.reshape(L.shape[:2]); bl = bl.reshape(L.shape[:2])
        pk = _dil(pm0[y0:y1, x0:x1], max(2 * s, 0.25 * d))
        n, lb, st, _ = cv2.connectedComponentsWithStats(ol.astype(np.uint8), 8)
        touch = [i for i in range(1, n) if (lb == i)[pk].any()]
        if not touch: return dict(why='colour none')
        comp = np.isin(lb, touch); a = comp.sum()
        if a < 0.3 * pm0.sum(): return dict(why=f'colour small {a / pm0.sum():.2f}')
        if (comp & ~_dil(pk, RW)).sum() > HP['DGRW'] * (comp & pk).sum(): return dict(why='colour joined')
        big = [int(st[i, 4]) for i in range(1, n) if i not in touch and st[i, 4] >= HP['DAMB'] * a]
        if big: return dict(why=f'colour ambiguous {big}/{int(a)}')
        # shift: the carried shape placed where it covers the most object-coloured and the fewest background-coloured px (a partial
        # anchor shape is not pulled by the zone's centroid)
        my0, my1, mx0, mx1 = bbox(mw); Tm = mw[my0:my1, mx0:mx1].astype(np.float32)
        Sc = (ol.astype(np.float32) - bl.astype(np.float32))
        vy, vx = int(round(v[1] * s)), int(round(v[0] * s)); sy0, sx0 = my0 + vy - RW - y0, mx0 + vx - RW - x0
        Sp = np.full((Tm.shape[0] + 2 * RW, Tm.shape[1] + 2 * RW), -1.0, np.float32)
        a_, b_, c_, e_ = max(sy0, 0), min(sy0 + Sp.shape[0], Sc.shape[0]), max(sx0, 0), min(sx0 + Sp.shape[1], Sc.shape[1])
        if a_ >= b_ or c_ >= e_: return dict(why='colour left-view')
        Sp[a_ - sy0:b_ - sy0, c_ - sx0:e_ - sx0] = Sc[a_:b_, c_:e_]
        R = cv2.matchTemplate(Sp, Tm, cv2.TM_CCORR); iy, ix = np.unravel_index(np.argmax(R), R.shape)
        if R[iy, ix] <= 0.3 * Tm.sum(): return dict(why=f'colour weak {R[iy, ix] / Tm.sum():.2f}')
        return dict(shift=np.array([vx + ix - RW, vy + iy - RW], float))
    def step(self, f, g, m, v, P, thr, b_):
        t0 = time.time(); Hd = self.Hd; DHS['calls'] += 1
        r = self._step(f, g, m, v, P, thr, b_)
        TT['dh'] += time.time() - t0
        if 'mask' in r: DHS['ok'] += 1
        else: w = r['why'].split(' ')[1] if ' ' in r['why'] else r['why']; DHS['ends'][w] = DHS['ends'].get(w, 0) + 1
        return r
    def _step(self, f, g, m, v, P, thr, b_):
        Hd = self.Hd; s = 2 if m.sum() < HP['SMALL'] else 1; Hs, Ws = C.H * s, C.W * s
        if not self.ok: return dict(why='deform colour-model-unusable')
        Hm = homog(Hd.clip, f, g, s); ms = _up(m, s)
        mw = cv2.warpPerspective(ms.astype(np.uint8), Hm, (Ws, Hs), flags=cv2.INTER_NEAREST) > 0
        if mw.sum() < HP['VIS'] * ms.sum() * (HP['DBA'] if HP['DHB'] else 1.0) or mw.sum() < HP['MINPX'] * s * s: return dict(why='deform left-view')
        d = 2 * np.sqrt(mw.sum() / np.pi); RW = int(max(HP['R0'] * s + np.ceil(0.5 * np.hypot(*v) * s), 0.35 * d + 2))
        # (b) flow (lag 1, pre-shifted by v) on the previous mask: shift of the warped mask in half px
        fz = self.flow(f, g, m, v) if HP['DHFL'] else None
        fsh = None; fstrong = False
        if fz is not None and fz[2] >= HP['DFW'] and fz[1] <= HP['DFS'] * max(1.0, 0.15 * d / s):
            fsh = np.array(fz[0], float) * s; fstrong = fz[2] >= HP['DFV']
        # (a) parts: previous frame and key frame (key: predicted placement from the accumulated own shift since the key frame), searched
        # around the velocity prediction and, if the flow points elsewhere, around the flow shift too
        bases = [np.array(v, float) * s]
        if fsh is not None and np.hypot(*(fsh - bases[0])) > 0.5 * RW: bases.append(fsh)
        cand = []; fk, mk = self.key
        for bp in bases:
            cand.append(self.parts(f, m, g, bp, s, RW, thr))
            if fk != f and fk in P:
                pk = (P[f] - P[fk]) * s + bp; cand.append(self.parts(fk, mk, g, pk, s, RW + int(np.ceil(0.15 * d)), thr))
        cand = [c for c in cand if c is not None]
        pr = max(cand, key=lambda c: (c.get('ok', False), c['nc'], sum(q['ok'] for q in c['parts']))) if cand else None
        pok = pr is not None and pr.get('ok', False)
        tol = max(2.0 * s, HP['DFT'] * d)
        if os.environ.get('DHDBG'):
            print('DH', f, '->', g, 's', s, 'v', np.round(v, 1), 'RW', RW, 'thr', round(thr, 1), 'flow', None if fz is None else (np.round(fz[0], 1), round(fz[1], 1), round(fz[2], 2)))
            for c in cand: print('   cand n', c['n'], 'nc', c['nc'], [(tuple(np.round(np.array(q['d']) / s, 1)), round(q['r1'], 1), round(q['r2'], 1), q['ok']) for q in c['parts']])
        src = None
        if pok and fsh is not None:
            if np.hypot(*(pr['shift'] - fsh)) > tol:
                if fstrong: return dict(why=f"deform ambiguous parts/flow {np.round(pr['shift'] / s, 1)} vs {np.round(fsh / s, 1)}")
            else: DHS['both'] += 1; src = 'PF'
        if pok: est = pr['shift']; pm = pr['pm']; DHS['parts'] += 1; src = src or 'P'
        one = [q for c in cand for q in c['parts'] if q['ok'] and fsh is not None and np.hypot(*(np.array(q['d']) - fsh)) <= tol]
        anti = [q for c in cand for q in c['parts'] if q['ok'] and fsh is not None and np.hypot(*(np.array(q['d']) - fsh)) > tol]
        if src: pass
        elif fsh is not None and ((one and len(one) >= len(anti)) or (fstrong and not anti)):
            # one distinct part agreeing with the flow (weak or strong), or strong flow with no distinct part against it
            src = 'F1' if one else 'F'
            est = fsh; pm = _shiftm(mw, int(round(fsh[0])), int(round(fsh[1]))); DHS['flow'] += 1
        elif self.strong and not anti:
            # colour-separated object (anchor colours rare in its ring, >= SEPO own coverage): the unique object-coloured zone at the
            # prediction is the position evidence (low-texture small objects: parts are uninformative)
            cz = self.colour_pos(g, mw, v, s, RW, d)
            if 'why' in cz: return dict(why=f"deform no-support parts {None if pr is None else (pr['nc'], pr['n'])} flow {None if fz is None else (round(fz[1], 1), round(fz[2], 2))} / {cz['why']}")
            est = cz['shift']
            if fsh is not None:     # a (weak) flow must agree with the colour position
                if np.hypot(*(est - fsh)) > tol: return dict(why=f"deform ambiguous colour/flow {np.round(est / s, 1)} vs {np.round(fsh / s, 1)}")
                est = fsh
            pm = _shiftm(mw, int(round(est[0])), int(round(est[1]))); src = 'C'; DHS['colour'] = DHS.get('colour', 0) + 1
        else: return dict(why=f"deform no-support parts {None if pr is None else (pr['nc'], pr['n'])} flow {None if fz is None else (round(fz[1], 1), round(fz[2], 2))}")
        if not pm.any(): return dict(why='deform left-view')
        # (c) colour zones inside the dilated placed shape (one-object rule: never beyond it)
        rr_ = int(np.ceil(max(2 * s, HP['DM'] * d))); clipm = _dil(pm, rr_)
        y0, y1, x0, x1 = bbox(clipm); R2 = rr_ + RW
        y0, y1, x0, x1 = max(0, y0 - R2), min(Hs, y1 + R2), max(0, x0 - R2), min(Ws, x1 + R2)
        L = Hd.lab(g, s)[y0:y1, x0:x1]; ol, bl = self.like(L.reshape(-1, 3)); ol = ol.reshape(L.shape[:2]); bl = bl.reshape(L.shape[:2])
        cw = clipm[y0:y1, x0:x1]; pw = pm[y0:y1, x0:x1]
        n, lb, st, _ = cv2.connectedComponentsWithStats(ol.astype(np.uint8), 8)
        touch = [i for i in range(1, n) if (lb == i)[pw].any()]
        comp = np.isin(lb, touch) if touch else np.zeros_like(ol)
        inside = comp & cw; outside = comp & ~_dil(cw, s)
        if outside.sum() > HP['DGRW'] * max(inside.sum(), 1): return dict(why=f'deform joined {int(outside.sum())}/{int(inside.sum())}')
        if src in ('F', 'F1'):
            # flow alone (no distinct part match): another object-coloured candidate of similar size in the window = cannot tell which
            oth = ol & ~_dil(comp | cw, 2 * s); n3, _, st3, _ = cv2.connectedComponentsWithStats(oth.astype(np.uint8), 8)
            big = [int(st3[i, 4]) for i in range(1, n3) if st3[i, 4] >= HP['DAMB'] * max(inside.sum(), 0.5 * pw.sum())]
            if big: return dict(why=f'deform ambiguous colour {big}/{int(inside.sum())}')
        fin = (pw | inside) & ~bl & cw
        n2, lb2, st2, _ = cv2.connectedComponentsWithStats(fin.astype(np.uint8), 8)
        if n2 <= 1: return dict(why='deform empty')
        ov = [((lb2 == i) & pw).sum() for i in range(n2)]; fin = lb2 == int(np.argmax([0] + ov[1:]))
        cov = float((fin & ol).sum() / max(fin.sum(), 1))
        if cov < HP['DCOV'] * self.sepo: return dict(why=f'deform colour {cov:.2f}')
        full = np.zeros((Hs, Ws), bool); full[y0:y1, x0:x1] = fin
        out = _down(full, s); a1 = out.sum()
        if a1 < HP['MINPX']: return dict(why='deform small')
        if not HP['DA0'] <= a1 / max(m.sum(), 1) <= HP['DA1'] or not HP['DAK0'] <= a1 / self.A0 <= HP['DAK1']: return dict(why=f'deform area {a1 / max(m.sum(), 1):.2f}/{a1 / self.A0:.2f}')
        if out[:b_].any() or out[-b_:].any() or out[:, :b_].any() or out[:, -b_:].any():
            if not HP['DHB'] or a1 < HP['DBA'] * m.sum(): return dict(why='deform border')
            DHS['border'] += 1
        # background model follows the scene (ring of the new mask); the object model only learns on verified frames (update())
        rg = ring_of(full, s)
        if rg.sum() >= 10: self.B = kcent(Hd.lab(g, s)[rg], HP['KB'])
        return dict(mask=out, shift=(est[0] / s, est[1] / s), res1=-1.0, res2=-1.0, sc=1.0, vis=1.0, mode='D', src=src, cov=round(cov, 2),
                    parts=None if pr is None else (pr['nc'], pr['n']), flow=None if fz is None else (round(float(fz[0][0]), 1), round(float(fz[0][1]), 1), round(fz[1], 1), round(fz[2], 2)))
    def update(self, g, mg):
        """T67 item 2: blend a VERIFIED frame into the appearance model (key frame, object colours, colour reference)."""
        t0 = time.time(); a = HP['UPA']; Hd = self.Hd; s = 2 if mg.sum() < HP['SMALL'] else 1
        self.key = (g, mg); self.A0 = (1 - a) * self.A0 + a * float(mg.sum())
        if self.O is not None:
            X = Hd.lab(g, s)[_up(mg, s)]
            if len(X) >= 10:
                kc = kcent(X, HP['KO']); j = np.argmin(np.sqrt(((self.O[:, None] - kc[None]) ** 2).sum(-1)), 1)
                self.O = ((1 - a) * self.O + a * kc[j]).astype(np.float32)
        self.col0 = (1 - a) * self.col0 + a * mean_lab(Hd.lab(g), mg); DHS['upd'] += 1
        TT['upd'] += time.time() - t0


def scale_motion(Hd, TRK, g, dirn, excl):
    """T67 item 3: own scale change (walk-away / approach) vs the static background's scale change. At lags WSL1 / WSL2: the object
    template (mask TRK[h], Lab of h, rotation-warped to g) and the ring around it (background, other objects excluded) are each matched in g
    over scales 0.88-1.12 (+-2 px); own = log s_obj - log s_bg (the ring gives the expected scale change from camera motion incl. parallax).
    Moving if |own| >= WSG at the long lag, same sign and >= 0.4 WSG at the short lag, |own| grows with lag, and both scale minima are
    clear (residual at the best scale <= WSR x at scale 1 for the object; the ring fit valid). Returns True / False / None."""
    t0 = time.time(); DHS['ws_calls'] += 1; out = []
    mg = TRK[g]; s = 2 if mg.sum() < HP['SMALL'] else 1; Hs, Ws = C.H * s, C.W * s
    SCS = np.array([0.88, 0.91, 0.94, 0.97, 1.0, 1.03, 1.06, 1.09, 1.12])
    for L in (HP['WSL1'], HP['WSL2']):
        h = g - dirn * L
        if h not in TRK: TT['ws'] += time.time() - t0; return None
        Hm = homog(Hd.clip, h, g, s); mh = cv2.warpPerspective(_up(TRK[h], s).astype(np.uint8), Hm, (Ws, Hs), flags=cv2.INTER_NEAREST) > 0
        if mh.sum() < 20 * s * s: TT['ws'] += time.time() - t0; return None
        Lw = cv2.warpPerspective(Hd.lab(h, s), Hm, (Ws, Hs), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        Lg = Hd.lab(g, s); mgs = _up(mg, s)
        ch = np.array([np.nonzero(mh)[1].mean(), np.nonzero(mh)[0].mean()]); cg = np.array([np.nonzero(mgs)[1].mean(), np.nonzero(mgs)[0].mean()])
        d = 2 * np.sqrt(mh.sum() / np.pi)
        ex = _dil(mh | _up(excl, s), 2 * s); rg = _dil(mh, max(3 * s, 0.6 * d)) & ~ex
        res = {}
        for nm, M_, c0, c1 in (('o', mh, ch, cg), ('b', rg, ch, ch)):
            if M_.sum() < 15 * s * s: res[nm] = None; continue
            y0, y1, x0, x1 = bbox(M_); T0 = Lw[y0:y1, x0:x1]; K0 = M_[y0:y1, x0:x1].astype(np.float32); rs = []
            for sc in SCS:
                hh, ww = max(3, int(round((y1 - y0) * sc))), max(3, int(round((x1 - x0) * sc)))
                T = cv2.resize(T0, (ww, hh), interpolation=cv2.INTER_LINEAR); K = cv2.resize(K0, (ww, hh), interpolation=cv2.INTER_NEAREST)
                # template centre placed so the scaling is about the object centre c0 (moved to c1)
                cy = int(round(c1[1] - (c0[1] - y0) * sc)); cx = int(round(c1[0] - (c0[0] - x0) * sc))
                r = _search(Lg, T, K, cy, cx, 2 * s); rs.append(np.inf if r is None else r[2])
            rs = np.array(rs); res[nm] = rs
        if res['o'] is None or res['b'] is None or not np.isfinite(res['o']).all() or not np.isfinite(res['b']).all(): TT['ws'] += time.time() - t0; return None
        io, ib = int(np.argmin(res['o'])), int(np.argmin(res['b']))
        clear = res['o'][io] <= HP['WSR'] * res['o'][4] and 0 < io < len(SCS) - 1 and 0 < ib < len(SCS) - 1 and res['b'][ib] <= HP['WSB'] * res['b'][[0, -1]].min()
        out.append((L, float(np.log(SCS[io]) - np.log(SCS[ib])), bool(clear)))
    TT['ws'] += time.time() - t0
    (L1, o1, c1_), (L2, o2, c2_) = out
    ok = c1_ and c2_ and abs(o2) >= HP['WSG'] and o1 * o2 > 0 and abs(o1) >= 0.4 * HP['WSG'] and abs(o2) >= abs(o1)
    DHS['ws_true'] += int(ok)
    return bool(ok), out


# ---------------- T68 appearance-memory re-acquisition (RQ) + gated deformable step (DG) (design 055 §118)
HP.update(RQ=0, DG=0, DGW=0.5, DGU=0.5, RQT=3.0, RQR0=1.5, RQG=1.0, RQV=0.5, RQRM=80.0, RQA0=0.3, RQA1=2.5, RQSEP=0.15, RQAMB=0.75,
          RQRES=16.0, RQLG=25.0, RQN=6, RQBF=1, RQNR=0.5, RQBAN=12.0, RQSC=6, RQCMAX=2.5, RQMARG=0.3, RQRES2=32.0, RQCC=0.6)
for kv in [x for x in os.environ.get('HP', '').split(',') if x]:
    k, v = kv.split('=')
    if k in HP: HP[k] = type(HP[k])(float(v))
if not HP['MSPL']: T7.MP['MSMIN'] = 10 ** 9   # T72: MRG split off (no colour zone qualifies), merge part unchanged
TT.update(dg=0.0, rq=0.0, rqc=0.0, rqall=0.0)
DGS = dict(win=0)
RQS = dict(dormant=0, searched=0, reacq=0, refused={}, frames_fwd=0, frames_bwd=0)
COUNTER = ('light', 'still', 'static', 'no own motion', 'reanchor', 'joined', 'chunk end', 'unstable', 'glued', 'anchor',
           'dg satellite', 'oos72 drop')


def cannot_tell(why):
    """T68: a hold end that is NOT positive counter-evidence (ambiguity, border, occlusion / left view, mismatch, no support, bg66-unknown)."""
    w = why.split(' / ')
    if any(x.startswith(COUNTER) for x in w): return False
    if any(x.startswith('dg light2 light') for x in w): return False
    return True


def sat_geom(mg, confs, oi):
    """T68 DG: the region sits straight below another confirmed object of the same frame (column aligned, top below its bottom, gap <= SATG
    x its height): the mirror / shadow line of that object (reflection satellite geometry; no motion / colour test needed for a refusal)."""
    cR = _cen(mg); x0, x1, y0, y1 = _box(mg); wR = x1 - x0 + 1
    for hid, O in confs:
        if hid == oi or O.sum() < 10 or (O & mg).sum() > 0.3 * mg.sum(): continue
        a0, a1, b0, b1 = _box(O); wO, hO = a1 - a0 + 1, b1 - b0 + 1; cO = _cen(O)
        if abs(cR[0] - cO[0]) <= HP['SATC'] * wO + 2 and wR <= HP['SATW'] * wO + 4 and y0 >= b1 - 1 and y0 - b1 <= HP['SATG'] * hO + 4: return True
    return False


def _fill(m):
    """fill holes of a boolean mask (closed zones: eye / beak px of another colour belong to the body)."""
    u = np.pad(m.astype(np.uint8), 1); ff = u.copy(); mk = np.zeros((u.shape[0] + 2, u.shape[1] + 2), np.uint8)
    cv2.floodFill(ff, mk, (0, 0), 1); return (m | (ff[1:-1, 1:-1] == 0))


def _gtres(Lg, T, Mk, cy, cx, R):
    """gain-tolerant masked residual of template T (mask Mk) placed with its centre near (cy, cx) +-R px: L offset removed (|offset| <=
    RQLG), RMS over the mask of (L, a, b). Returns min residual."""
    th, tw = T.shape[:2]; best = np.inf; n = Mk.sum()
    if n < 4: return best
    for dy in range(-R, R + 1):
        for dx in range(-R, R + 1):
            y0, x0 = int(round(cy - th / 2)) + dy, int(round(cx - tw / 2)) + dx
            if y0 < 0 or x0 < 0 or y0 + th > Lg.shape[0] or x0 + tw > Lg.shape[1]: continue
            S = Lg[y0:y0 + th, x0:x0 + tw][Mk]; Tm = T[Mk]; D = S - Tm
            off = float(D[:, 0].mean())
            if abs(off) > HP['RQLG']: continue
            D[:, 0] -= off; r = float(np.sqrt((D ** 2).sum(1).mean() / 3))
            best = min(best, r)
    return best


def reacquire(Hd, tr, oi, st, b, conf_at, BS, confi, bans, nxt):
    """T68 item 1: dormant appearance model of an object whose hold ended for cannot-tell reasons. Frames fe+1 .. (fe + RQT s, next confirmed
    frame of the object - 1, chunk end) are searched in a predicted window (last position warped by the camera rotation + own velocity x
    frames; radius RQR0 x size + RQG px / frame + RQV |v| x frames). Candidates = connected object-colour zones (anchor colours vs the window's
    border colours + the anchor ring colours, confirmed px excluded). Re-acquired when the best candidate is (a) a CLOSED colour zone (not
    touching the window / image border, ring <= RQSEP object-like), (b) of plausible size (RQA0..RQA1 x the anchor area), (c) clearly the best
    appearance match (gain-tolerant key-frame template residual <= RQRES and <= RQAMB x any other candidate's), (d) not a banned spot,
    (e) not static structure: static vs the dormant start frame and away from the object's position there -> refused (+ ban); static near it
    -> only within the 3 s stop window; (f) light2 not 'light', (g) bg66 keeps >= KEEPMIN of it. Returns (g, mask, rb, v, info) or None."""
    t0 = time.time(); clip = Hd.clip; T = clip.T; AP = st['AP']; fe = st['f']; me = st['m']; v = st['v']; lm = st['last_mov']
    if AP.get('O') is None: return None, 'no colour model'
    s = AP['s']; Hs, Ws = C.H * s, C.W * s; A0 = AP['A0']; d = 2 * np.sqrt(A0 / np.pi)
    m0s = _up(AP['m0'], s); y0_, y1_, x0_, x1_ = bbox(m0s); Tk = Hd.lab(AP['f0'], s)[y0_:y1_, x0_:x1_]; Mk0 = m0s[y0_:y1_, x0_:x1_]
    ce = _cen(me) if me.any() else _cen(AP['m0']); Aref = float(me.sum()) if me.any() else A0
    TM = tex_model(Hd, tr, AP) if HP['RQX'] else None
    if HP['RQX'] and TM is None: return None, 'no tex model'
    X0 = Hd.lab(AP['f0'], s)[m0s]; P0 = np.bincount(np.argmin(((X0[:, None] - AP['O'][None]) ** 2).sum(-1), 1), minlength=len(AP['O'])) / max(len(X0), 1)
    why = 'no candidate'; nlast = 0
    g = fe
    while True:
        g += 1
        if g > b or g >= nxt or T[g] - T[fe] > HP['RQT'] + 1e-6: break
        if os.environ.get('RQDBG') and g > fe + 1: print('RQW', g - 1, why)
        n = g - fe; RQS['searched'] += 1
        Hm = homog(clip, fe, g, 1); p = Hm @ np.array([ce[0], ce[1], 1.0]); pc = p[:2] / p[2] + v * n
        R = min(HP['RQRM'], HP['RQR0'] * d + HP['RQG'] * n + HP['RQV'] * np.hypot(*v) * n)
        wy0, wy1 = int(max(0, (pc[1] - R - d) * s)), int(min(Hs, (pc[1] + R + d) * s)); wx0, wx1 = int(max(0, (pc[0] - R - d) * s)), int(min(Ws, (pc[0] + R + d) * s))
        if wy1 - wy0 < 6 * s or wx1 - wx0 < 6 * s: why = 'window outside'; continue
        L = Hd.lab(g, s)[wy0:wy1, wx0:wx1]; bw = 3 * s
        band = np.ones(L.shape[:2], bool); band[bw:-bw, bw:-bw] = False
        B = np.vstack([kcent(L[band], HP['KB']), AP['B0']])
        X = L.reshape(-1, 3); do = dmin(X, AP['O']); db = dmin(X, B); ol = ((do < HP['CR'] * db) & (do < HP['TC'])).reshape(L.shape[:2])
        ex = np.zeros((C.H, C.W), bool)
        for c in conf_at(g): ex |= c
        exs = _up(_dil(ex, 2), s)[wy0:wy1, wx0:wx1]; olx = ol & ~exs
        if HP['RQX']:
            t1 = time.time(); SX = tex_cands(Hd, g, s, wy0, wy1, wx0, wx1); TT['txr'] += time.time() - t1
            lb = SX['lab'] + 1; lb[exs] = 0; nc = SX['n'] + 1
            stt = np.zeros((nc, 5), int); stt[:, 4] = np.bincount(lb.ravel(), minlength=nc)
            for i in range(1, nc):
                if stt[i, 4]:
                    ys_, xs_ = np.nonzero(lb == i); stt[i, :4] = (xs_.min(), ys_.min(), xs_.max() - xs_.min() + 1, ys_.max() - ys_.min() + 1)
        else: nc, lb, stt, _ = cv2.connectedComponentsWithStats(olx.astype(np.uint8), 8)
        cands = []
        for i in range(1, nc):
            ar = stt[i, 4] / (s * s)
            if ar < max(HP['MINPX'] * 0.5, 0.5 * HP['RQA0'] * Aref): continue
            cm = _fill(lb == i); x, y, w_, h_ = stt[i, :4]
            touch = x == 0 or y == 0 or x + w_ >= L.shape[1] or y + h_ >= L.shape[0]
            rr_ = int(np.ceil(max(2 * s, 0.3 * d * s))); rg = _dil(cm, rr_) & ~cm
            rfrac = float(ol[rg].mean()) if rg.any() else 1.0
            fm = np.zeros((Hs, Ws), bool); fm[wy0:wy1, wx0:wx1] = cm; fh = _down(fm, s); b_ = HP['BORD']
            ib = fh[:b_].any() or fh[-b_:].any() or fh[:, :b_].any() or fh[:, -b_:].any()
            k = float(np.clip(np.sqrt(ar / A0), 0.6, 1.6)); th, tw = max(3, int(round(Tk.shape[0] * k))), max(3, int(round(Tk.shape[1] * k)))
            Tr = cv2.resize(Tk, (tw, th), interpolation=cv2.INTER_LINEAR); Mr = cv2.resize(Mk0.astype(np.uint8), (tw, th), interpolation=cv2.INTER_NEAREST) > 0
            ys, xs = np.nonzero(cm); sc_ = _gtres(L, Tr, Mr, ys.mean(), xs.mean(), 2 * s)
            # multi-cue match cost: colour distribution vs the anchor's (histogram intersection over the anchor colour clusters + distance),
            # template (gain-tolerant, pose may change -> low weight), distance from the predicted position, size change, separability
            Xc = L[cm]; D_ = np.sqrt(((Xc[:, None] - AP['O'][None]) ** 2).sum(-1)); pcl = np.bincount(np.argmin(D_, 1), minlength=len(AP['O'])) / max(len(Xc), 1)
            cc = 1.0 - float(np.minimum(pcl, P0).sum()) + 0.5 * float(np.median(D_.min(1))) / HP['TC']
            if HP['RQX']:
                # region statistics vs the stored model, in units of the model's own variability (+ sampling floor of the smaller sample)
                uc_, nn_ = TX.mask_desc(SX['F'], cm, SX['nc'])
                cc = TX.dist(uc_, TM['u']) / max(TX.P['KM'] * TM['nu'], TX.floor_(min(nn_, TM['n'])), 0.05)
            dist = float(np.hypot(xs.mean() / s + wx0 / s - pc[0], ys.mean() / s + wy0 / s - pc[1])) / max(R, 1.0)
            cost = 0.5 * min(sc_ / HP['RQRES'], 2.0) + cc + dist + 0.5 * abs(np.log(ar / Aref)) + 0.5 * rfrac / HP['RQSEP']
            cands.append(dict(i=i, ar=ar, closed=(not touch) and (not ib) and rfrac <= HP['RQSEP'], rfrac=round(rfrac, 2), touch=bool(touch), ib=bool(ib),
                              size=HP['RQA0'] <= ar / Aref <= HP['RQA1'], sc=sc_, cc=cc, dist=dist, cost=cost, m=fh))
        if not cands: why = 'no candidate'; continue
        excl = np.zeros((C.H, C.W), bool)
        for c in conf_at(g): excl |= c
        pw = p[:2] / p[2]; NCH = [0]
        def stat(c):
            """(e) static vs the dormant start frame (and the last motion frame): positively static + away from the object's position at fe
            = static structure, not the object (and not a rival)."""
            if 'st' not in c:
                t1 = time.time(); NCH[0] += 1
                rs = BG.check(clip, g, c['m'], np.zeros(2), excl=excl, nbforce=[(-1, fe)] + ([(-1, lm)] if lm is not None and lm < fe - 2 else []))
                TT['rqc'] += time.time() - t1
                c['st'] = bool(rs.get('why') == 'ok' and rs['nbg'] >= HP['GLB'] * c['m'].sum() and rs['nmov'] < 0.2 * c['m'].sum())
                c['far'] = bool(np.hypot(*(_cen(c['m']) - pw)) > HP['RQNR'] * d + 2)
            return c['st']
        cands.sort(key=lambda c: c['cost'])
        if os.environ.get('RQDBG'): print('RQ', g, 'pc', np.round(pc, 1), 'R', round(R, 1), [(round(c['cost'], 2), round(c['ar'] / Aref, 2), round(c['sc'], 1), round(c['cc'], 2), round(c['dist'], 2), int(c['closed']), c['rfrac'], tuple(int(q) for q in _cen(c['m']))) for c in cands[:4]])
        pool = list(cands); c1 = None
        while pool and pool[0]['cost'] <= HP['RQCMAX']:
            if NCH[0] < HP['RQSC'] and stat(pool[0]) and pool[0]['far']: pool.pop(0); continue
            c1 = pool.pop(0); break
        if c1 is None: why = 'no plausible candidate'; continue
        for c in list(pool):
            if c['cost'] < c1['cost'] + HP['RQMARG'] and NCH[0] < HP['RQSC'] and stat(c) and c['far']: pool.remove(c)
        c2 = min([c['cost'] for c in pool] + [np.inf])
        if not c1['closed']: why = f"best not closed r{c1['rfrac']} t{int(c1['touch'])} b{int(c1['ib'])}"; continue
        if not c1['size']: why = f"best size {c1['ar'] / Aref:.2f}"; continue
        if not (c1['sc'] <= HP['RQRES2'] and c1['cc'] <= (1.0 if HP['RQX'] else HP['RQCC'])): why = f"best match res {c1['sc']:.1f} colour {c1['cc']:.2f}"; continue
        if not c2 - c1['cost'] >= HP['RQMARG']: why = f"ambiguous {c1['cost']:.2f}/{c2:.2f}"; continue
        if os.environ.get('RQDBG'): print('RQSEL', g, round(c1['cost'], 2), 'st', stat(c1), c1.get('far'))
        mg = c1['m']
        if mg.sum() < HP['MINPX']: why = 'small'; continue
        # (d) banned spot (a stopped target dropped there; the ban holds while the spot shows no change)
        bn = False
        for bb in bans:
            if not bb['live']: continue
            wb = cv2.warpPerspective(bb['m'].astype(np.uint8), homog(clip, bb['f'], g, 1), (C.W, C.H), flags=cv2.INTER_NEAREST) > 0
            if (wb & mg).sum() >= 0.5 * mg.sum():
                Lb = cv2.warpPerspective(Hd.lab(bb['f']), homog(clip, bb['f'], g, 1), (C.W, C.H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                if wb.any() and float(np.sqrt(((Hd.lab(g)[wb] - Lb[wb]) ** 2).sum(1).mean())) < HP['RQBAN']: bn = True
                else: bb['live'] = False
        if bn: why = 'banned spot'; RQS['refused']['ban'] = RQS['refused'].get('ban', 0) + 1; continue
        # static near the object's last position = the object stopped: only within the 3 s stop window since its last measured motion
        if stat(c1) and (c1['far'] or lm is None or T[g] - T[lm] > HP['STILLF']):
            why = 'static ' + ('far' if c1['far'] else 'stopped > 3 s'); RQS['refused'][why] = RQS['refused'].get(why, 0) + 1
            bans.append(dict(f=int(g), m=mg.copy(), live=True)); continue
        rs = dict(why='ok' if c1['st'] else '', nbg=0)
        vg = (_cen(mg) - (p[:2] / p[2] - v * n)) / n if n <= 5 else np.zeros(2)
        if np.hypot(*vg) > 0.5 * d: vg = np.zeros(2)
        # (g) bg66 per-px background + (f) light / reflection verdict
        t1 = time.time(); k_, rb = bg_apply(clip, g, mg, vg, excl, None, BS, a0=A0); TT['rqc'] += time.time() - t1
        if k_ is None: why = 'bg all background'; RQS['refused']['bg'] = RQS['refused'].get('bg', 0) + 1; continue
        t1 = time.time(); hist = dict(tr); hist[g] = k_
        v2, d2 = light2(clip, g, k_, vg, excl, hist, oi, confi, 1, rb=rb) if HP['LT2'] and confi is not None else ('unknown', '')
        TT['rqc'] += time.time() - t1
        if v2 == 'light': why = 'light ' + d2[:40]; RQS['refused']['light'] = RQS['refused'].get('light', 0) + 1; continue
        if HP['RQO'] and v2 != 'object': why = 'light2 not object ' + d2[:30]; TXS_['rq_notobj'] += 1; continue
        if HP['RQSAT'] and confi is not None and sat_geom(k_, confi.get(g, []), oi): why = 'satellite line'; TXS_['rq_sat'] += 1; continue
        TT['rq'] += time.time() - t0
        return (g, k_, rb, vg, dict(fe=int(fe), g=int(g), n=int(n), sc=round(c1['sc'], 1), cost=round(c1['cost'], 2), cost2=round(float(c2), 2) if np.isfinite(c2) else None,
                                    cc=round(c1['cc'], 2), dist=round(c1['dist'], 2), ar=round(c1['ar'] / Aref, 2), rfrac=c1['rfrac'], ncand=len(cands), v2=v2, static=bool(c1['st']))), None
    TT['rq'] += time.time() - t0
    return None, why


def rq_chain(Hd, tr, oi, ev, a, b, conf_at, BS, confi, bans, nxt, hl, tag):
    """T68: dormant search after a cannot-tell forward hold end; on re-acquisition: backward fill to the gap, forward hold (stop rule via the
    original last motion), repeated up to RQN times. Returns {frame: mask} (output id 300000 + obj)."""
    out = {}; k = 0
    while k < HP['RQN']:
        st = ev.get('_st')
        if st is None or not cannot_tell(ev['why']) or st['last_mov'] is None: break
        RQS['dormant'] += 1
        r, why = reacquire(Hd, tr, oi, st, b, conf_at, BS, confi, bans, nxt)
        if r is None:
            hl.write(json.dumps(dict(tag=tag, obj=int(oi), kind='rq-none', fe=st['f'], why=why, end=ev['why'][:60])) + '\n'); break
        g, mk, rb, vg, info = r; RQS['reacq'] += 1; k += 1
        out[g] = tex_snap(Hd, g, out_mask(mk, rb)) if HP['TXS'] else out_mask(mk, rb); tr2 = dict(tr); tr2[g] = mk; nb_ = 0; lm = st['last_mov']
        if HP['RQBF'] and g - 1 > st['f']:
            hb, evb = hold(Hd, tr2, oi, g, -1, st['f'] + 1, g, conf_at, BS, confi=confi, rq=dict(last_mov=g, limit=HP['STILLF'], v=-vg))
            for h, mm in hb.items(): out[h] = mm
            nb_ = len(hb); RQS['frames_bwd'] += nb_
            if evb.get('_st') and evb['_st']['mvf']: lm = max(lm, max(evb['_st']['mvf']))
            tr2.update({h: mm for h, mm in hb.items()})
        hf, ev = hold(Hd, tr2, oi, g, 1, a, min(b, nxt - 1), conf_at, BS, confi=confi, rq=dict(last_mov=lm, v=vg))
        for h, mm in hf.items(): out[h] = mm
        RQS['frames_fwd'] += len(hf)
        if ev['why'].startswith(('still', 'static after stop')) and hf:
            lf = max(hf); bans.append(dict(f=int(lf), m=hf[lf].copy(), live=True))
        hl.write(json.dumps(dict(tag=tag, obj=int(oi), kind='reacq', **info, nbwd=nb_, nfwd=len(hf), fwd_end=ev['why'][:60]), default=str) + '\n')
        if ev.get('_st') is not None: ev['_st']['AP'] = st['AP']      # the dormant model stays the anchor's verified appearance
    return out


def hold(Hd, tr, oi, f0, direction, a, b, conf_at, BS, confi=None, rq=None):
    """hold object oi (confirmed masks tr) from confirmed frame f0 in direction (+1 / -1) inside [a, b]."""
    clip = Hd.clip; T = clip.T
    m = tr[f0]; col0 = mean_lab(Hd.lab(f0), m); cache = {}
    isp_ = lambda o: 60000 <= int(o) % 100000 < 70000
    if not HP['PRA'] and confi is not None and not isp_(oi):
        conf_ra = lambda g: [u for q_, u in confi.get(g, []) if not isp_(q_)]
    else: conf_ra = conf_at
    if HP['OWNX'] and confi is not None:
        # T79 OWNX: the object's OWN confirmed regions are its verified support, never a 'reanchor' onto another object: a hold passing frames
        # where the same track has proposals outside its anchor set (TSF second hold) continues instead of ending there
        _cr0 = conf_ra; _own = lambda g: [u for q_, u in confi.get(g, []) if q_ == oi]
        conf_ra = lambda g: [u for u in _cr0(g) if not any(u is w for w in _own(g))]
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
    unst = rr is not None and rr > HP['RRMAX']
    if rq is not None:      # T68 re-acquired start: identity known, no anchor tests (done on the re-acquired frame), default thresholds if unstable
        if unst: unst = False; rr = None; thr = HP['RF'] * HP['MF'] * 0.75; pbt = HP['PBA']; Hd.pbt = pbt
        if fp not in tr: v = np.array(rq.get('v', (0.0, 0.0)), float)
    if unst and not (HP['DH'] and HP['DUA']):
        return {}, dict(ev0, why=f'unstable rr {rr:.1f}', rr=round(rr, 2))
    if unst:      # T67: rigid pair unstable (posture change) -> confirmed later by the deformable pair test; rigid thresholds back to default
        thr = HP['RF'] * HP['MF'] * 0.75; pbt = HP['PBA']; Hd.pbt = pbt
        wp = C.warp(clip, tr[fp], fp, f0); v = (_cen(m) - _cen(wp)) if wp.any() else np.zeros(2)
    # item 3: anchors - static / glued anchors refused (positive evidence of no own motion)
    objcols = None; sta_mov = None
    if HP['STA'] and HP['ANC'] and rq is None:
        # T72 STA: positive own motion of the object within STAT s on the side the hold comes from (f0 itself first)
        TK_ = {f: tr[f] for f in tr}; S_ = {f: 1.0 for f in tr}; k_ = 0
        while True:
            fm = f0 - k_ * direction
            if fm not in tr or abs(T[f0] - T[fm]) > HP['STAT']: break
            if moving(clip, TK_, S_, fm, direction, cache):
                if np.linalg.norm(mean_lab(Hd.lab(fm), tr[fm]) - col0) <= HP['LABD']: sta_mov = fm
                break
            k_ += 1 if k_ < 2 else int(HP['STASTEP'])
        ev0['sta'] = None if sta_mov is None else int(sta_mov)
    if HP['GLS'] and rq is None and (CUR.get('tag'), int(oi) % 100000) in SCM and sta_mov is None:
        sta_mov = f0; ev0['sta'] = int(f0); ev0['gls'] = 1      # item 3: verified scale motion (approach / retreat) = own motion
    if HP['ANC'] and rq is None:
        t0 = time.time()
        oth = np.zeros((H, W), bool)
        for c in conf_at(f0):
            if not (c == m).all(): oth |= c
        ra = BG.check(clip, f0, m, vel_of(clip, tr, f0, cache), excl=oth)
        objcols = ra.get('objcols'); TT['anc'] += time.time() - t0
        if ra.get('why') == 'ok' and ra['nbg'] >= HP['GLB'] * m.sum() and ra['nmov'] < 0.2 * m.sum():
            if sta_mov is None: return {}, dict(ev0, why=f"static anchor bg {ra['nbg']}/{int(m.sum())}")
            ev0['sta_skip'] = f"static anchor bg {ra['nbg']}/{int(m.sum())}"
        r2 = BG.check(clip, f0, m, np.zeros(2), excl=oth, nbforce=[(-1, f0 - 8), (-1, f0 - 15), (1, f0 + 8), (1, f0 + 15)])
        if r2.get('why') == 'ok' and (r2['nbg2'] >= HP['GL2'] * m.sum() or (r2['nbg'] >= HP['PXS'] * m.sum() and r2['nmov'] < HP['PXM'] * m.sum())):
            TT['anc'] += time.time() - t0
            if sta_mov is None: return {}, dict(ev0, why=f"anchor mostly static both sides {r2['nbg2']}/{int(m.sum())}")
            ev0['sta_skip2'] = f"anchor mostly static both sides {r2['nbg2']}/{int(m.sum())}"
        TT['anc'] += time.time() - t0
    if HP['LANC'] and confi is not None and rq is None:
        lt_, lvs = anchor_light(clip, tr, f0, direction, oi, confi, conf_at, cache, ra=ra if HP['ANC'] else None)
        if lt_: return {}, dict(ev0, why='light anchor', lanc=lvs)
        ev0['lanc'] = [(q[0], q[1], q[2][:40]) for q in lvs]
    if HP['ANC'] and rq is None:
        if HP['BGK'] and ra['keep'].sum() >= max(HP['MINPX'], HP['KEEPMIN'] * m.sum()) and ra['keep'].sum() <= HP['GROWMAX'] * m.sum():
            m = ra['keep']; col0 = mean_lab(Hd.lab(f0), m)      # carry the background-free anchor (template + colour reference)
    if HP['DH'] and not unst and fp in tr and not np.any(v):
        wp = C.warp(clip, tr[fp], fp, f0); v = (_cen(tr[f0]) - _cen(wp)) if wp.any() else np.zeros(2)
    m0 = m; TRK = {f: tr[f] for f in tr}; S = {f: 1.0 for f in tr}; vlast = None; nstop = 0
    an_mov = False
    if HP['MOVE'] and rq is None:
        for f in (f0, f0 - direction, f0 - 2 * direction):
            if f in tr and moving(clip, TRK, S, f, direction, cache): an_mov = True; break
    held = {}; P = {f0: np.zeros(2)}; A = {f0: float(m.sum())}; f = f0; why = 'chunk end'; still0 = None; info = []
    last_mov = f0 if an_mov else None; ever = an_mov; nlight = 0; pmv = an_mov; pxs = None; LV = []; LB = []
    if sta_mov is not None and not an_mov: last_mov = sta_mov; ever = True
    limit = HP['STILLF'] if direction > 0 else HP['STILLB']
    if rq is not None:
        last_mov = rq['last_mov']; ever = True; limit = rq.get('limit', limit)
    AP = dict(f0=int(f0), m0=m.copy(), col0=col0.copy(), A0=float(m.sum())); MVF = []
    if HP['VMIN'] > 0 and direction > 0 and (rr is None or np.hypot(*v) < HP['VMIN']): limit = HP['STILLB']
    CMd = ColourModel(Hd, f0, m) if HP['CM'] else None; ncol = 0
    DHd = DeformHold(Hd, f0, m, CMd, col0) if HP['DH'] and CMd is not None else None; nd = 0; nupd = 0
    if unst:
        rp = DHd.step(fp, f0, tr[fp], v, {fp: np.zeros(2)}, thr, HP['BORD']) if DHd is not None else dict(why='no colour model')
        iou = (rp['mask'] & tr[f0]).sum() / max((rp['mask'] | tr[f0]).sum(), 1) if 'mask' in rp else 0.0
        if iou < HP['DIOU']: return {}, dict(ev0, why=f"unstable rr {rr:.1f} / deform pair {rp.get('why', 'iou %.2f' % iou)}", rr=round(rr, 2))
        DHd.B = CMd.B.copy(); ev0['dpair'] = round(float(iou), 2)
    if CMd is not None: AP.update(s=CMd.s, O=CMd.O.copy(), B0=CMd.B.copy(), ok=CMd.ok)
    HM = dict(tr); L2 = []; v2 = 'unknown'; rb = None; SHOL = []; ndg = 0; MRH = []; TMs = {}
    while True:
        g = f + direction; isD = False
        if g < a or g > b: break
        if g in tr: why = 'joined'; break
        if HP['VEB'] and oi in VED.get(g, ()): why = 'oos72 drop'; break
        r = Hd.step(f, g, m, v)
        if 'mask' not in r or r['vis'] < HP['VIS'] or r['mask'].sum() < HP['MINPX']: why = 'left view'; break
        mg = r['mask']; mtpl = mg
        b_ = HP['BORD']
        bord = mg[:b_].any() or mg[-b_:].any() or mg[:, :b_].any() or mg[:, -b_:].any()
        if bord and (DHd is None or (HP['DG'] and (last_mov is None or abs(T[g] - T[last_mov]) > HP['DGW'] + 1e-6))): why = 'border'; break
        cov = max([(mg & c).sum() / max(mg.sum(), 1) for c in conf_ra(g)] + [0])
        if cov >= HP['RA']: why = 'reanchor'; break
        bad = None; cd = float(np.linalg.norm(mean_lab(Hd.lab(g), mg) - col0))
        pbf = float((r['E'] > pbt).mean()) if len(r['E']) else 1.0
        if r['res1'] > thr: bad = f"mismatch {r['res1']:.1f}>{thr:.1f}"
        elif pbf > HP['PBF']: bad = f"partial mismatch {pbf:.2f}"
        elif r['res1'] > HP['AMB'] * r['res2']: bad = f"ambiguous {r['res1']:.1f}/{r['res2']:.1f}"
        elif cd > HP['LABD']: bad = f'colour {cd:.1f}'
        if bord and not bad: bad = 'border'
        useD = bad and DHd is not None
        if useD and HP['DG'] and (last_mov is None or abs(T[g] - T[last_mov]) > HP['DGW'] + 1e-6):
            useD = False; DGS['win'] += 1      # T68 DG: deformable step only shortly after measured own motion; else the T66c colour fallback
        if useD:
            # T67: deformable step replaces the rigid colour-zone fallback
            rc = DHd.step(f, g, m, v, P, thr, b_)
            if 'mask' not in rc: why = bad + ' / ' + rc['why']; break
            r = rc; mg = r['mask']; mtpl = mg; nd += 1; isD = True
            cov = max([(mg & c).sum() / max(mg.sum(), 1) for c in conf_ra(g)] + [0])
            if cov >= HP['RA']: why = 'reanchor'; break
            cd = float(np.linalg.norm(mean_lab(Hd.lab(g), mg) - col0))
        elif bad:
            if CMd is None or not CMd.ok: why = bad + ('' if CMd is None else f' (colour model unusable o{CMd.sepo:.2f} b{CMd.sepb:.2f})'); break
            rc = CMd.step(f, g, m, v)
            if 'mask' not in rc: why = bad + ' / ' + rc['why']; break
            r = rc; mg = r['mask']; mtpl = mg; ncol += 1
            if mg.sum() < HP['MINPX']: why = bad + ' / colour small'; break
            if mg[:b_].any() or mg[-b_:].any() or mg[:, :b_].any() or mg[:, -b_:].any(): why = 'border'; break
            cov = max([(mg & c).sum() / max(mg.sum(), 1) for c in conf_ra(g)] + [0])
            if cov >= HP['RA']: why = 'reanchor'; break
            cd = float(np.linalg.norm(mean_lab(Hd.lab(g), mg) - col0))
        sh = np.array(r['shift'], float); P[g] = P[f] + sh; A[g] = float(mg.sum()); v = 0.5 * v + 0.5 * sh
        sc = r['sc'] if r.get('mode') != 'C' else 1.0
        excl = np.zeros((H, W), bool)
        for c in conf_at(g): excl |= c
        # item 4: per-pixel background removal of the carried mask
        rb = None
        if HP['BGK']:
            k_, rb = bg_apply(clip, g, mg, v, excl, objcols, BS, a0=float(m0.sum()))
            if k_ is None: why = 'background'; break
            if rb.get('objcols') is not None and objcols is None: objcols = rb['objcols']
            mg = k_
        mo = out_mask(mg, rb)
        if HP['TXS']: mo = tex_snap(Hd, g, mo)
        if HP['MRG']: mo, _mi = T7.merge_split(clip, g, mo, v, excl, MRH)
        if HP['SHO'] and rb is not None and rb.get('shz') is not None: SHOL.append((int(g), int(mg.sum()), int((rb['shz'] & mg).sum()), int(mo.sum())))
        # item 2: light / reflection re-test
        if HP['ST']:
            lt, lw = light_check(Hd, g, mg, excl, v)
            if HP['STS'] and lt:
                hb_ = [h for h in P if 0 < (g - h) * direction <= 8]
                dd_ = 2 * np.sqrt(mg.sum() / np.pi)
                if hb_ and np.linalg.norm(P[g] - P[max(hb_, key=lambda h: (g - h) * direction)]) < dd_:
                    lt = False; lw = lw + ' slow->unknown'; TXS_['sts'] += 1
            LV.append((int(g), lw))
            LB.append(bool(lt))
            if HP['ST'] == 1 and lt and (lw == 'light,light' or sum(LB[-4:]) >= 2): why = 'light ' + lw; break   # agreement: both sides or 2 of the last 4
        # T66: gain see-through + satellite verdict; >= LTN light in the last LTW verdicts and no object -> the hold ends, and every held frame
        # after the last 'object' verdict goes (a region shown to be light was light since its last positive object evidence)
        if HP['LT2'] and confi is not None:
            HM[g] = mg
            v2, d2 = light2(clip, g, mg, v, excl, HM, oi, confi, direction, rb=rb, slow_ok=(len(L2) % HP['SLOWN'] == 0))
            L2.append((int(g), v2, d2[:60])); w_ = [q[1] for q in L2[-HP['LTW']:]]
            if w_.count('light') >= HP['LTN'] and 'object' not in w_:
                lo = [q[0] for q in L2 if q[1] == 'object']
                for h in list(held):
                    if not lo or (h - lo[-1]) * direction > 0: held.pop(h)
                why = 'light2 ' + d2[:50]; break
        if isD and HP['DG']:
            # T68 DG: a deformable frame needs positive support: bg66 testable and not mostly unknown, light2 'object', no reflection satellite
            t0 = time.time(); dgw = None
            if rb is None or rb.get('why') != 'ok' or rb.get('nunk', 0) >= HP['DGU'] * mg.sum(): dgw = 'dg unknown'
            elif confi is not None and sat_geom(mg, confi.get(g, []), oi): dgw = 'dg satellite'
            elif v2 != 'object': dgw = f'dg light2 {v2}'
            TT['dg'] += time.time() - t0
            if dgw: DGS[dgw.split(' ')[1]] = DGS.get(dgw.split(' ')[1], 0) + 1; why = bad + ' / ' + dgw; break
            ndg += 1
        TRK[g] = mtpl; S[g] = S[f] * sc      # motion is measured on the carried (template-placed) mask, not on the trimmed / snapped one
        if HP['MOVE']:
            mv0 = moving(clip, TRK, S, g, direction, cache); _tr = dict(g=int(g), d=direction, f0=int(f0), mov=mv0, v2=v2)
            if HP['PXMOV'] and mv0 and (len(held) % 5 == 0 or pxs is None):
                # per-px veto: static parallax of a near structure can look like motion vs the ring; the epipolar per-px test at lags 8 / 15
                # both sides decides: (almost) no px differ from the static prediction on both sides -> no own motion (5 frames)
                t0 = time.time(); r3 = BG.check(clip, g, mtpl, np.zeros(2), excl=excl, nbforce=[(-1, g - 8), (-1, g - 15), (1, g + 8), (1, g + 15)])
                TT['mov'] += time.time() - t0
                pxs = bool(r3.get('why') == 'ok' and r3['nbg'] >= HP['PXS'] * mtpl.sum() and r3['nmov'] < HP['PXM'] * mtpl.sum())
                if HP['VSP'] and not pxs and v2 != 'object':
                    vs_, vf_ = virtual_static(clip, g, mtpl, excl)
                    if vs_: pxs = True; info.append((g, 'virtual static', vf_))
            if DHd is not None and HP['WS'] and HP['GRM'] and not mv0 and not pxs:
                wz = scale_motion(Hd, TRK, g, direction, excl)
                if wz is not None and wz[0]: mv0 = True; info.append((g, 'scale', [(q[0], round(q[1], 3), q[2]) for q in wz[1]]))
                _tr['scale'] = None if wz is None else bool(wz[0])
            if pxs: mv0 = False
            _tr['pxs'] = pxs
            if (HP['CRV'] or HP['CRM']) and not mv0 and not pxs and v2 != 'light' and len(held) % HP['CRN'] == 0:
                hb_ = [h for h in P if 0 < (g - h) * direction <= 8]; dd_ = 2 * np.sqrt(mg.sum() / np.pi)
                k_ = g - HP['CRL'] * direction
                if hb_ and np.linalg.norm(P[g] - P[max(hb_, key=lambda h: (g - h) * direction)]) < dd_ and 0 <= k_ < clip.n:
                    if HP['CRM']: t0 = time.time(); cv_, cd_ = T7.crm(clip, g, mtpl, direction, excl); TT['crv'] += time.time() - t0
                    else: cv_, cd_ = cover_rev(Hd, g, k_, mtpl)
                    _tr['crv'] = (cv_, cd_)
                    if cv_ == 'moving': mv0 = True; pmv = True; info.append((g, 'cover/reveal', cd_))
            if DHd is not None and HP['UPD'] and v2 != 'light':
                bgpos = rb is not None and rb.get('why') == 'ok' and rb['nmov'] >= HP['UVM'] * mg.sum() and rb['nbg'] <= HP['UVB'] * mg.sum()
                if mv0 or bgpos: DHd.update(g, mtpl); col0 = DHd.col0; nupd += 1
            mv = bool(mv0) and pmv; pmv = bool(mv0)   # persistent: 2 consecutive frames
            _tr['mv0'] = bool(mv0); _tr['mv'] = mv; _tr['P'] = [round(float(x), 2) for x in P[g]]; _tr['A'] = A[g]; T7.TRC.append(_tr)
            if mv: last_mov = g; ever = True; vlast = v.copy(); nstop = 0; MVF.append(int(g))
            elif last_mov is not None and HP['STOPCK'] and direction > 0:
                # stopped after moving: the spot must have shown background before the object arrived (frames >= its own size of travel
                # before the last motion); a static structure the carried shape slid onto matches those frames -> not a stopped target
                if HP['STP'] and last_mov - 8 in P and last_mov in P: vlast = (P[last_mov] - P[last_mov - 8]) / 8.0
                if nstop % 5 == 0 and vlast is not None and np.hypot(*vlast) > BG.BP['MINV']:
                    t0 = time.time(); dd_ = 2 * np.sqrt(mg.sum() / np.pi); L_ = int(np.ceil((dd_ + BG.BP['LMARG']) / np.hypot(*vlast)))
                    hs = [(-1, last_mov - L_), (-1, last_mov - int(1.5 * L_))]
                    if HP['STP']: hs = stp_frames(clip, g, mg, last_mov, L_, TRK, tr)
                    rs_ = BG.check(clip, g, mg, v, excl=excl, nbforce=hs) if L_ <= 3 * BG.BP['LMAX'] else {}
                    _tr['stop'] = dict(hs=hs, L=L_, vl=[round(float(x), 2) for x in vlast], why=rs_.get('why'), nbg=rs_.get('nbg'), nmov=rs_.get('nmov'), a=int(mg.sum()), lm=int(last_mov))
                    TT['bg'] += time.time() - t0
                    if HP['STP'] and rs_.get('why') == 'ok' and rs_['nbg'] >= HP['GLB'] * mg.sum() and rs_['nmov'] < 0.2 * mg.sum():
                        cc_ = slip_cc(Hd, tr, AP, g, mg, TMs); _tr['slip'] = cc_; STPS['static'] += 1
                        if cc_ is None or cc_ <= HP['SLC']: rs_ = {}; STPS['cont'] += 1
                    if rs_.get('why') == 'ok' and rs_['nbg'] >= HP['GLB'] * mg.sum() and rs_['nmov'] < 0.2 * mg.sum():
                        held[g] = mo
                        for h in list(held):
                            if (h - last_mov) * direction > 0: held.pop(h)
                        why = f"static after stop bg {rs_['nbg']}/{int(mg.sum())}"; break
                nstop += 1
            held[g] = mo; info.append((g, round(r['res1'], 1), round(r['res2'], 1), round(cd, 1), r['sc'], int(bool(mv))) + ((r.get('src'), r.get('parts'), r.get('flow'), r.get('cov')) if r.get('mode') == 'D' else ()))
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
                st = max(np.linalg.norm(P[h] - P[g]) for h in win) < HP['SD'] and (not HP['GRM'] or max(abs(np.log(A[h] / A[g])) for h in win) < HP['SA'])
            else: st = False
            if st:
                if still0 is None: still0 = min(win, key=lambda h: (h - g) * direction)
            else: still0 = None
            held[g] = mo; info.append((g, round(r['res1'], 1), round(r['res2'], 1), round(cd, 1), r['sc']))
            if still0 is not None and abs(T[g] - T[still0]) > limit:
                for h in list(held):
                    if abs(T[h] - T[still0]) > limit + 1e-6: held.pop(h)
                why = 'still'; break
        m = mg; f = g
    st_ = dict(f=int(f), m=m, v=v.copy(), last_mov=last_mov, mvf=MVF, AP=AP, CM=CMd)
    return held, dict(ev0, _st=st_, ndg=ndg, n=len(held), ncol=ncol, nd=nd, nupd=nupd, dsteps=[q for q in info if len(q) > 6 or q[1] == 'scale'][:40], cm=None if CMd is None else (round(CMd.sepo, 2), round(CMd.sepb, 2)), why=why, sho=SHOL,
                      rr=None if rr is None else round(rr, 2), thr=round(thr, 2), anmov=an_mov, ever=ever, lv=LV, l2=L2[:6] + L2[-4:], steps=info[:3] + info[-3:])


# ---------------- T69 tex69 helpers
HP.update(TXS=0, RQX=0, RQO=0, RQSAT=0, STS=0, CRV=0, TXM=12, CRL=3, CRN=2)
HP.update(CRM=0, MRG=0, STP=0, SLC=1.0, SOV=0.2)
# T78 (design 055 §128): GLS item 3 scale-aware glued-anchor test (proposal track whose proposals scale consistently with lag, log-linear
# lam of the SCV matched-crop scale fits, same sign, ratio <= GLR; CVG=1 also needs a region cover test 'yes' on one of them (item 1));
# TSF item 4 fix: a small early proposal must not cut the backward hold short -> second backward hold from the largest early proposal.
HP.update(GLS=0, CVG=1, GLR=3.0, TSF=0, TSFA=1.5, TSFN=4, OWNX=0)
SCM = set(); CUR = {}
def load_scm():
    for fn in [x for x in os.environ.get('SCJ', '').split(',') if x]:
        if not os.path.exists(fn): continue
        for l in open(fn):
            d = json.loads(l)
            if 'sc' not in d: continue
            q = [(lam, cv) for lam, cv in d['sc'] if lam is not None]
            pos = [x for x in q if x[0] > 0]; neg = [x for x in q if x[0] < 0]; best = max(pos, neg, key=len)
            if len(best) < 2: continue
            a_ = [abs(x[0]) for x in best]
            if max(a_) > HP['GLR'] * max(min(a_), 1e-6): continue
            if HP['CVG'] and not any(x[1] == 'yes' for x in best): continue
            SCM.add((d['tag'], int(d['id'])))

for kv in [x for x in os.environ.get('HP', '').split(',') if x]:
    k, v = kv.split('=')
    if k in HP: HP[k] = type(HP[k])(float(v))
TT.update(tx=0.0, txr=0.0, crv=0.0)
TXS_ = dict(snap=0, snap_rem=0, crv_calls=0, crv_mov=0, sts=0, rq_sat=0, rq_notobj=0)


def _img(Hd, f, s):
    return Hd.clip.img(f) if s == 1 else cv2.imread(f'{C.M.RUNS}/{Hd.clip.tag}_frames/{f:06d}.jpg')


def tex_snap(Hd, g, mo):
    """T69 TXS: output mask snapped to the tex69 regions lying mostly inside it (crop segmentation, never grows)."""
    if not HP['TXS'] or mo.sum() < HP['MINPX']: return mo
    t0 = time.time(); y0, y1, x0, x1 = bbox(mo); d = int(max(HP['TXM'], 0.5 * np.sqrt(mo.sum())))
    y0, y1, x0, x1 = max(0, y0 - d), min(H, y1 + d), max(0, x0 - d), min(W, x1 + d)
    S = TX.segment(np.ascontiguousarray(Hd.clip.img(g)[y0:y1, x0:x1]), TX.palette(Hd.clip))
    sn, nrem = TX.snap(S, mo[y0:y1, x0:x1]); out = np.zeros_like(mo); out[y0:y1, x0:x1] = sn
    TXS_['snap'] += 1; TXS_['snap_rem'] += nrem; TT['tx'] += time.time() - t0
    return out


def tex_model(Hd, tr, AP):
    """T69 RQX: stored object model = s0 statistics of the verified object px (anchor + last confirmed frames, scale s of the anchor);
    the model's own spread over these frames = its frame-to-frame variability (noise baseline of the object)."""
    s = AP['s']; pal = TX.palette(Hd.clip); us = []; ns = []
    for f in sorted(set([AP['f0']] + sorted(tr)[-6:])):
        m = _up(AP['m0'] if f == AP['f0'] else tr[f], s)
        if m.sum() < 4: continue
        y0, y1, x0, x1 = bbox(m); y0, x0 = max(0, y0 - 2), max(0, x0 - 2); y1, x1 = y1 + 2, x1 + 2
        im = _img(Hd, f, s)[y0:y1, x0:x1]; ci, gi, _ = TX.features(np.ascontiguousarray(im), pal); F = TX.onehot(ci, gi, len(pal))
        u, n = TX.mask_desc(F, m[y0:y1, x0:x1], len(pal)); us.append(u); ns.append(n)
    if not us: return None
    U = np.array(us); mu = U.mean(0); nu = float(np.mean([TX.dist(u, mu) for u in U])) if len(U) > 1 else 0.0
    return dict(u=mu, nu=nu, n=float(np.mean(ns)))


def tex_cands(Hd, g, s, wy0, wy1, wx0, wx1):
    """T69 RQX: tex69 regions of the search window (holes filled = enclosed parts belong to the region)."""
    S = TX.segment(np.ascontiguousarray(_img(Hd, g, s)[wy0:wy1, wx0:wx1]), TX.palette(Hd.clip)); return S


def cover_rev(Hd, g, k, mg):
    """T69 CRV: cover / reveal between g and k (rotation-warped into g) in a crop around the mask."""
    t0 = time.time(); clip = Hd.clip; pal = TX.palette(clip); nc = len(pal)
    y0, y1, x0, x1 = bbox(mg); d = 18; y0, y1, x0, x1 = max(0, y0 - d), min(H, y1 + d), max(0, x0 - d), min(W, x1 + d)
    Hm = homog(clip, k, g, 1); Ik = cv2.warpPerspective(clip.img(k), Hm, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    val = cv2.warpPerspective(np.ones((H, W), np.uint8), Hm, (W, H), flags=cv2.INTER_NEAREST) > 0
    Fg = TX.onehot(*TX.features(np.ascontiguousarray(clip.img(g)[y0:y1, x0:x1]), pal)[:2], nc)
    Fk = TX.onehot(*TX.features(np.ascontiguousarray(Ik[y0:y1, x0:x1]), pal)[:2], nc)
    v, dtl = TX.cover_reveal(Fg, Fk, nc, mg[y0:y1, x0:x1], cv2.erode(val[y0:y1, x0:x1].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
    TXS_['crv_calls'] += 1; TXS_['crv_mov'] += v == 'moving'; TT['crv'] += time.time() - t0
    return v, dtl



# ---------------- T70 STP helpers (inserted by mk_hold70.py)
STPS = dict(static=0, cont=0, frames_cut=0)


def stp_frames(clip, g, mg, lm, L_, TRK, tr):
    """T70 STP: evidence frames before the arrival at lags L_, 1.5 L_, 2 L_, 3 L_ (<= 3 LMAX) where the object's own known mask (held /
    confirmed) does not overlap the current mask (< SOV); unknown position = the kinematic assumption (as before). First two."""
    out = []
    for q in (1.0, 1.5, 2.0, 3.0):
        L = int(round(q * L_)); h = lm - L
        if L > 3 * BG.BP['LMAX'] or h < 0: break
        mh = TRK.get(h, tr.get(h))
        if mh is not None:
            wm = cv2.warpPerspective(mh.astype(np.uint8), homog(clip, h, g, 1), (W, H), flags=cv2.INTER_NEAREST) > 0
            if (wm & mg).sum() >= HP['SOV'] * mg.sum(): STPS['frames_cut'] += 1; continue
        out.append((-1, h))
        if len(out) == 2: break
    return out


def slip_cc(Hd, tr, AP, g, mg, TMs):
    """T70 STP: region statistics of the current mask vs the stored object model (anchor + confirmed frames; in units of the model's own
    variability, as RQX). None = no model (then the hold is not ended)."""
    if 's' not in AP: return None
    if 'm' not in TMs: TMs['m'] = tex_model(Hd, tr, AP)
    TM = TMs['m']
    if TM is None: return None
    s = AP['s']; pal = TX.palette(Hd.clip); m = _up(mg, s)
    y0, y1, x0, x1 = bbox(m); y0, x0 = max(0, y0 - 2), max(0, x0 - 2); y1, x1 = y1 + 2, x1 + 2
    ci, gi, _ = TX.features(np.ascontiguousarray(_img(Hd, g, s)[y0:y1, x0:x1]), pal); F = TX.onehot(ci, gi, len(pal))
    u, n = TX.mask_desc(F, m[y0:y1, x0:x1], len(pal))
    return float(TX.dist(u, TM['u']) / max(TX.P['KM'] * TM['nu'], TX.floor_(min(n, TM['n'])), 0.05))


def main():
    st, tags = sys.argv[1], sys.argv[2:]
    IN, OUT = os.environ['IN'], os.environ['OUT']; os.makedirs(OUT, exist_ok=True)
    hl = open(os.environ.get('HLOG', f'{OUT}/holdlog.jsonl'), 'a'); tt = time.time(); nfr = 0; nheld = 0; load_scm()
    for tag in tags:
        clip = C.clip_of(st, tag); Hd = Holder(clip); t1 = time.time(); nf = 0; CUR['tag'] = tag
        BS = dict(calls=0, rem=0, add=0, unkf=0, untest=0, lead=0, trail=0); BC = dict(calls=0, rem=0, add=0, unkf=0, untest=0, lead=0, trail=0, dropped=0)
        for k_ in TT: TT[k_] = 0.0
        DHS.update(calls=0, ok=0, parts=0, flow=0, both=0, ends={}, ws_calls=0, ws_true=0, upd=0, border=0)
        for k_ in TXS_: TXS_[k_] = 0
        DGS.clear(); DGS['win'] = 0; RQS.update(dormant=0, searched=0, reacq=0, refused={}, frames_fwd=0, frames_bwd=0)
        for fn in sorted(glob.glob(f'{IN}/{tag}_*.pkl')):
            A = pickle.load(open(fn, 'rb')); a, b = A['a'], A['b']; nf += b - a + 1; VED.clear(); VED.update(A.get('drop72', {}))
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
            tracks = {}; CONF = {}; CONFI = {}
            for f, v in fr.items():
                for oi, p in v:
                    u = C.up(p); tracks.setdefault(oi, {})[f] = u; CONF.setdefault(f, []).append(u); CONFI.setdefault(f, []).append((oi, u))
            drop = set()
            conf_at = lambda g: CONF.get(g, [])
            add = {}
            if HP['HOLD']:
                for oi, tr in tracks.items():
                    if len(tr) < HP['NMIN']: continue
                    if HP['ANC']:
                        t0 = time.time(); gl, gi = PC.glued(clip, tr, {}); TT['anc'] += time.time() - t0
                        if gl and HP['GLS'] and (tag, int(oi) % 100000) in SCM:
                            gl = False; hl.write(json.dumps(dict(tag=tag, obj=int(oi), n=0, why='glued skipped: scale motion', gi=gi)) + '\n')
                        if gl:
                            hl.write(json.dumps(dict(tag=tag, obj=int(oi), n=0, why='glued anchor', gi=gi)) + '\n'); continue
                    fs = sorted(tr); runs = [[fs[0]]]
                    for f in fs[1:]:
                        if f == runs[-1][-1] + 1: runs[-1].append(f)
                        else: runs.append([f])
                    bans = []; hf_ = set(tr)
                    for run in runs:
                        nla = 0
                        for f0, dr in ((run[-1], 1), (run[0], -1)):
                            held, ev = hold(Hd, tr, oi, f0, dr, a, b, conf_at, BS, confi=CONFI)
                            nla += ev['why'] == 'light anchor'
                            if HP['RQ'] and dr == 1:
                                t0 = time.time(); nxt = min([f for f in fs if f > run[-1]] + [b + 1])
                                for g, mg in rq_chain(Hd, tr, oi, ev, a, b, conf_at, BS, CONFI, bans, nxt, hl, tag).items(): add.setdefault(g, []).append((300000 + oi, mg))
                                TT['rqall'] += time.time() - t0
                            ev.pop('_st', None); ev['tag'] = tag; hl.write(json.dumps(ev, default=str) + '\n')
                            for g, mg in held.items(): add.setdefault(g, []).append((100000 + oi, mg))
                            hf_ |= set(held)
                        if HP['DROPC'] and nla == 2:     # variant T66b: a confirmed run judged light at both ends is removed from the output
                            for f in run: drop.add((f, oi))
                    if HP['TSF'] and 60000 <= int(oi) % 100000 < 70000 and len(runs) > 1:
                        # item 4 fix: the track's earliest verified support must not be lost because a small early proposal starts the track
                        e_ = min(hf_); cand_ = [r_[0] for r_ in runs[1:int(HP['TSFN'])]]
                        fb = max(cand_, key=lambda f: tr[f].sum())
                        if tr[fb].sum() >= HP['TSFA'] * tr[fs[0]].sum():
                            tr2 = {f: tr[f] for f in tr if f >= fb}
                            held2, ev2 = hold(Hd, tr2, oi, fb, -1, a, b, conf_at, BS, confi=CONFI)
                            nadd = 0
                            for g, mg in held2.items():
                                if g < e_: add.setdefault(g, []).append((100000 + oi, mg)); nadd += 1
                            ev2.pop('_st', None); ev2['tag'] = tag; ev2['tsf'] = nadd; hl.write(json.dumps(ev2, default=str) + '\n')
            if drop:
                for f in list(fr): fr[f] = [(oi, p) for oi, p in fr[f] if (f, oi) not in drop]
                BC['dropped'] += len(drop)
            if HP['SHC']:
                # variant: own-shadow zones (bg66.shadow_zones) removed from the confirmed (detector) masks too; nothing else changed
                t0 = time.time()
                for f, v in fr.items():
                    nv = []; allm = [C.up(p) for _, p in v]
                    for j, (oi, p) in enumerate(v):
                        m = allm[j]; ex = np.zeros((H, W), bool)
                        for jj, mm in enumerate(allm):
                            if jj != j: ex |= mm
                        if oi < 100000 and oi in tracks:
                            rb_ = BG.check(clip, f, m, vel_of(clip, tracks[oi], f, {}), excl=ex)
                            if rb_.get('nshz', 0) > 0:
                                k2 = m & ~rb_['shz']
                                if k2.sum() >= 0.5 * m.sum(): p = pack(k2); BC['rem'] += int(m.sum() - k2.sum())
                        nv.append((oi, p))
                    fr[f] = nv
                TT['shc'] += time.time() - t0
            for g, lst in add.items():
                out = [C.up(p) for _, p in fr.get(g, [])]
                for hid, mg in lst:
                    if any((mg & o).sum() >= HP['RA'] * mg.sum() for o in out): continue
                    fr.setdefault(g, []).append((hid, pack(mg))); out.append(mg); nheld += 1
            Bd = dict(A); Bd['frames'] = fr; Bd['hold69'] = dict(HP)
            pickle.dump(Bd, open(f'{OUT}/{os.path.basename(fn)}', 'wb'))
        nfr += nf
        with open(f'{OUT}/time_{tag}.txt', 'w') as fh:
            fh.write(f"{time.time() - t1:.2f} {nf} {Hd.nstep} {Hd.tstep:.2f} {Hd.tcol:.2f} {TT['mov']:.2f} {TT['st']:.2f} {TT['bg']:.2f} {TT['anc']:.2f} {TT['bgc']:.2f} {TT['lt2']:.2f} {TT['sat']:.2f} {TT['vs']:.2f} {TT['lanc']:.2f} {TT['shc']:.2f} {TT['dh']:.2f} {TT['dhf']:.2f} {TT['ws']:.2f} {TT['upd']:.2f} {TT['dg']:.2f} {TT['rq']:.2f} {TT['rqc']:.2f} {TT['rqall']:.2f} {TT['tx']:.2f} {TT['txr']:.2f} {TT['crv']:.2f} {T7.ST['crm_t']:.2f} {T7.ST['mrg_t']:.2f}\n")
        if os.environ.get('TR70'):
            with open(os.environ['TR70'], 'a') as fh:
                for q in T7.TRC: fh.write(json.dumps(dict(q, tag=tag), default=str) + '\n')
        T7.TRC.clear()
        with open(f'{OUT}/bgstat_{tag}.json', 'w') as fh: json.dump(dict(held=BS, conf=BC, dh=DHS, dg=DGS, rq=RQS, tx=dict(TXS_), t70=dict(T7.ST, **STPS)), fh)
        for k_ in T7.ST: T7.ST[k_] = 0
        for k_ in STPS: STPS[k_] = 0
    print(f'hold69 {st} {len(tags)} tags {nfr} frames, {nheld} held regions added, {time.time() - tt:.0f} s', flush=True)


if __name__ == '__main__':
    main()
