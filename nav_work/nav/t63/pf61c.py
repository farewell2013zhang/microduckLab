"""t61c/pf61c.py: T61c post-filter of a T61 ALL run (design 055 §109). Builds on t61b/pf61b (RR re-registration, PX disocclusion, VD S4
view dependence; copied unchanged in t61c/pf61b.py) with these changes:
  1. a frame the per-frame test rejected is NEVER output (T61b gap-filled rejected frames of a surviving object from the track); gap fill
     only for frames that could not be judged (clip ends).
  2. ST see-through test replaces LT (per-px gain/offset, which explains almost any small dark / bright animal): the change px are
     compared with frame k at the registered position. The background texture of frame k under the region (edges |grad| >= TE) is
     the test material:
       textured (>= max(STNE, STNF x n) k-edge px): light change if >= STP of those edges are still there in r at the same warped place
         (+-1 px) with the same gradient direction (cos >= STCOS; a light gain keeps the sign) and magnitude ratio in [0.2, 5], AND the
         ratio image log(r) - log(k) is smooth (residual std <= STRS x background texture std); 'object' if edges mostly gone
         (< STO) or the ratio image carries texture (> STRO); in between = unknown.
       texture-free: undecidable alone -> unknown.
     An unknown frame is evidence only with TEMPORAL support: the region keeps its shape (area ratio in [0.5, 2], IoU >= CIOU after
     shift) and translates coherently relative to its local static surroundings (ring re-registration) over >= 3 consecutive frames
     (consecutive steps in the same direction, total >= CT px). A light artefact flickers or stays put (patio light spot, camera still).
  3. object level 'glued to static structure' (S3 and main objects): over the object's life its centroid displacement relative to its
     local static surroundings (ring-registered, so parallax of near structure moves with it) stays bounded (max |D| <= GL0 + GL1 x
     sqrt(area)) while some of its frames were explained by pose error / parallax / out of view -> the whole object is dropped.
     A real mover's displacement relative to the background grows with lag in one direction.
  4. PX additions: (a) a region on the far side of a near edge whose colour continues the far background (mean colour within PXC of the
     far ring px and closer to far than to near) and no wider than 2 DP + J + 4 -> disocclusion; (b) object level: on most frames on the
     far side of a near edge and its epipolar width grows with the camera translation (Spearman >= PXR over >= 4 frames, growth >= 2 px)
     -> disocclusion sliver, object dropped.
  5. main objects (ids not S3 / S4, i.e. NEW + S1 + S2) on frames where they do not overlap a NEW (reference) region by >= 30 % are judged
     too (C12 additions only; NEW's own detections are never touched): object level glued / kept-fraction (< KEEPFR) / no evidence -> its
     judged frames are removed; MAINFR=1 also removes single rejected judged frames of surviving objects.
Usage: pf61c.py SET TAG [TAG ...]   env OUT (two outputs: OUT/main1 with the main-object filter, OUT/main0 without), PF tests
(default RR,ST,PX,VD,GL,TC), MAINFR (0/1). OUT/judge_<tag>.jsonl, OUT/time_<tag>.txt."""
import sys, os, glob, pickle, json, time
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t61c')
import common61b as C
import numpy as np, cv2
import pf61b as B
M = C.M; H, W = C.H, C.W; PP = B.PP
PP.update(TE=6.0, STNE=6, STNF=0.06, STP=0.6, STO=0.35, STCOS=0.8, STRS=0.6, STRO=1.0, CIOU=0.3, CT=1.5, GL0=2.0, GL1=0.3, PXC=15.0, PXR=0.7,
          MAINOV=0.3)
TESTS = set(os.environ.get('PF', 'RR,ST,PX,VD,GL,TC').split(','))
B.TESTS.clear(); B.TESTS.update(TESTS)
MAINFR = os.environ.get('MAINFR', '0') == '1'
NEWDIR = dict(fresh59='t59/out/sets/fresh59/NEW', sim='t59/out/sets/sim/NEW', yard61='t61/out/sets/yard61/NEW', dP='t61/out/ref/probe58', dY='t60/out/sets/yard/NEW')
blur, rot_H, rereg, corr_px = B.blur, B.rot_H, B.rereg, B.corr_px
STATIC_WHY = ('pose error', 'parallax', 'out of view')
NOCHG = 'no short-lag change (unknown)'


def grad(g):
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3) / 8; gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3) / 8; return gx, gy


def see_through(clip, r, k, m, off):
    """m: bool mask (H, W) of the change px at r. Returns ('light' | 'object' | 'unknown', info)"""
    ys, xs = np.nonzero(m)
    if len(xs) < 4: return 'unknown', dict(st='tiny')
    P = 3; y0, y1, x0, x1 = max(ys.min() - P, 0), min(ys.max() + P + 1, H), max(xs.min() - P, 0), min(xs.max() + P + 1, W)
    Hm, _, _ = rot_H(clip, r, k)
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float64)
    p = Hm @ np.stack([xx.ravel(), yy.ravel(), np.ones(xx.size)])
    qx = (p[0] / p[2] + off[0]).astype(np.float32).reshape(xx.shape); qy = (p[1] / p[2] + off[1]).astype(np.float32).reshape(xx.shape)
    inb = (qx >= 1) & (qx <= W - 2) & (qy >= 1) & (qy <= H - 2)
    ir = blur(clip.img(r))[y0:y1, x0:x1]; ik = cv2.remap(blur(clip.img(k)), qx, qy, cv2.INTER_LINEAR)
    gr = cv2.cvtColor(ir, cv2.COLOR_BGR2GRAY); gk = cv2.cvtColor(ik, cv2.COLOR_BGR2GRAY)
    R = m[y0:y1, x0:x1] & inb
    if R.sum() < 4: return 'unknown', dict(st='out of view')
    rx, ry = grad(gr); kx, ky = grad(gk); mr = np.hypot(rx, ry); mk = np.hypot(kx, ky)
    Ek = R & (mk >= PP['TE']); ne = int(Ek.sum()); n = int(R.sum())
    lr = np.log(gr + 8); lk = np.log(gk + 8); L = lr - lk
    Rf = R.astype(np.float32); den = cv2.blur(Rf, (5, 5)) + 1e-6
    Ls = cv2.blur(L * Rf, (5, 5)) / den; Ks = cv2.blur(lk * Rf, (5, 5)) / den
    rs_ = float(np.std((L - Ls)[R])); tex = float(np.std((lk - Ks)[R]))
    info = dict(n=n, ne=ne, tex=round(tex, 3), rres=round(rs_, 3))
    cr = ir / (ir.sum(2, keepdims=True) + 1); ck = ik / (ik.sum(2, keepdims=True) + 1); info['dchr'] = round(float(np.abs(cr - ck).max(2)[R].mean()), 3)
    if ne < max(PP['STNE'], PP['STNF'] * n) or tex < 0.02:
        info['st'] = 'texture-free'; return 'unknown', info
    # edge kept: best over the 3x3 neighbourhood of r
    ey, ex = np.nonzero(Ek); ok = np.zeros(ne, bool)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            yy2 = np.clip(ey + dy, 0, gr.shape[0] - 1); xx2 = np.clip(ex + dx, 0, gr.shape[1] - 1)
            cs = (rx[yy2, xx2] * kx[ey, ex] + ry[yy2, xx2] * ky[ey, ex]) / (mr[yy2, xx2] * mk[ey, ex] + 1e-6)
            rat = mr[yy2, xx2] / (mk[ey, ex] + 1e-6)
            ok |= (cs >= PP['STCOS']) & (rat >= 0.2) & (rat <= 5)
    pres = float(ok.mean()); rr = rs_ / max(tex, 0.02)
    info.update(pres=round(pres, 2), rr=round(rr, 2))
    if pres >= PP['STP'] and rr <= PP['STRS']: info['st'] = 'light'; return 'light', info
    if pres < PP['STO'] or rr > PP['STRO']: info['st'] = 'object'; return 'object', info
    info['st'] = 'between'; return 'unknown', info


def disocc_test(clip, r, k, m, off, J):
    """pf61b disocclusion test + far-background colour continuation (4a). returns (is_disocc, info)"""
    Rk, tk = clip.rel(r, k)
    if np.linalg.norm(tk) < PP['PXT']: return False, dict(px='no translation')
    ring = (cv2.dilate(m.astype(np.uint8), np.ones((2 * PP['RR'] + 1,) * 2, np.uint8)) > 0) & ~m
    ir = blur(clip.img(r)); g = cv2.cvtColor(ir, cv2.COLOR_BGR2GRAY); gm = np.hypot(*grad(g))
    ys, xs = np.nonzero(ring & (gm >= PP['RTEX']))
    if len(xs) < 20: return False, dict(px='ring untextured')
    if len(xs) > 600: s = np.linspace(0, len(xs) - 1, 600).astype(int); xs, ys = xs[s], ys[s]
    a, f, u, info = corr_px(clip, r, k, xs, ys, off, J)
    if a.sum() < 15: return False, dict(px='ring unmatched')
    e = np.array(info['rdir']); Tz = info['Tz']; rho = info['brho'][a]; xa, ya = xs[a].astype(float), ys[a].astype(float)
    vx = e[0] - xa * e[2]; vy = e[1] - ya * e[2]; den = np.maximum(1 + rho * Tz, 0.05)
    ux, uy = rho * vx / den, rho * vy / den
    by, bx = np.nonzero(m); cx, cy = bx.mean(), by.mean()
    ed = np.array([e[0] - cx * e[2], e[1] - cy * e[2]]); el = np.linalg.norm(ed)
    if el < 1e-9: return False, dict(px='no epipolar direction')
    d = ed / el; plen = ux * d[0] + uy * d[1]
    lo, hi = np.percentile(plen, 5), np.percentile(plen, 95); DP = float(hi - lo)
    ext = float((bx * d[0] + by * d[1]).max() - (bx * d[0] + by * d[1]).min() + 1)
    near = plen >= lo + 0.75 * DP; far = plen <= lo + 0.25 * DP
    side = float(((cx - xa[near].mean()) * d[0] + (cy - ya[near].mean()) * d[1])) if near.any() else 0.0
    inf = dict(DP=round(DP, 1), ext=round(ext, 1), side=round(side, 1))
    if DP >= PP['PXD'] and ext <= DP + J + 2 and side > 0: return True, inf
    if 'PX2' in TESTS or True:
        if near.sum() >= 5 and far.sum() >= 5 and DP >= PP['PXD'] and side > 0 and ext <= 2 * DP + J + 4:
            mc = ir[m].mean(0); ia = ir[ya.astype(int), xa.astype(int)]
            dfar = float(np.abs(mc - ia[far].mean(0)).max()); dnear = float(np.abs(mc - ia[near].mean(0)).max())
            inf.update(dfar=round(dfar, 1), dnear=round(dnear, 1))
            if dfar <= PP['PXC'] and dfar < dnear: inf['px2'] = 1; return True, inf
    return False, inf


def judge(clip, r, m, before, after=(), need_both=False):
    """as pf61b.judge with ST instead of LT. Returns (keep, reason, info); reason 'kept' (object evidence) | 'kept-unknown' (needs temporal
    support) | a rejection."""
    ys, xs = np.nonzero(m); n = len(xs); info = dict(n=n)
    if n == 0: return False, 'empty', info
    xs = xs.astype(np.float32); ys = ys.astype(np.float32)
    def change(lags, rr):
        mt = np.zeros(n, bool); fl = np.zeros(n, bool); fl_all = np.ones(n, bool); unk = np.ones(n, bool); offs = {}
        for k in lags:
            if 'RR' in TESTS and rr:
                off, J, ri = rereg(clip, r, k, m); Bw = int(np.clip(np.round(PP['BW0'] + PP['BW1'] * ri['ang']), 1, PP['BWMAX']))
                a, f, u, ci = corr_px(clip, r, k, xs, ys, (0.0, 0.0), Bw); ri['Bw'] = Bw
                if 'dx' in ri and (off[0] or off[1]) and ri['rres'] < PP['RRES'] and 0 <= ri['r0'] and ri['rres'] < PP['RRGAIN'] * ri['r0']:
                    a2, f2, u2, _ = corr_px(clip, r, k, xs, ys, off, J); a = a | a2; f = f & f2; u = u & ~a
                else: off = (0.0, 0.0)
            else:
                off, J, ri = (0.0, 0.0), 1, {}
                a, f, u, ci = corr_px(clip, r, k, xs, ys, off, J)
            mt |= a; fl |= f; fl_all &= f; unk &= u; offs[k] = (off, J, ri)
        ch = (fl_all if need_both else fl) & ~mt
        return ch, unk & ~mt, offs
    ch0, _, _ = change(before, False)
    if after: c2, _, _ = change(after, False); ch0 &= c2
    ch, unk, offs = change(before, True)
    if after:
        c2, u2, o2 = change(after, True); ch &= c2; unk |= u2; offs.update(o2)
    info.update(chg0=int(ch0.sum()), chg=int(ch.sum()), unk=int(unk.sum()))
    if ch0.sum() < PP['CHGMIN']: return False, NOCHG, info   # untestable at this lag (slow / stopped / held): cannot tell
    if 'RR' in TESTS:
        if unk.sum() >= PP['UNK'] * n and ch.sum() < PP['CHG'] * n: return False, 'out of view (unknown)', info
        if ch.sum() < max(PP['CHGMIN'], PP['CHG'] * ch0.sum()): return False, 'pose error (corresponds after re-registration)', info
    k0 = before[-1]; off, J, _ = offs.get(k0, ((0.0, 0.0), 3, {}))
    verdict = 'object'
    if 'ST' in TESTS:
        sel = np.zeros((H, W), bool)
        if ch.sum() >= 8: sel[ys[ch].astype(int), xs[ch].astype(int)] = True
        else: sel = m
        verdict, si = see_through(clip, r, k0, sel, off); info.update({('st_' + q): v for q, v in si.items()})
        if verdict == 'light': return False, 'light change (see-through: texture kept)', info
    if 'PX' in TESTS:
        isd, pi = disocc_test(clip, r, k0, m, off, J); info.update(pi)
        if isd: return False, 'parallax disocclusion', info
    return True, ('kept-unknown' if verdict == 'unknown' else 'kept'), info


# ---------------- temporal: displacement relative to the local static surroundings
def centroid(m):
    ys, xs = np.nonzero(m); return np.array([xs.mean(), ys.mean()]) if len(xs) else None


def reldisp(clip, a, ma, b, mb, cache):
    """displacement of the region from frame a to b relative to its ring-registered static surroundings, plus shape agreement"""
    key = (a, b)
    if key in cache: return cache[key]
    Hm, _, _ = rot_H(clip, b, a)
    off, J, ri = rereg(clip, b, a, mb)
    if not ('dx' in ri and (off[0] or off[1]) and ri['rres'] < PP['RRES'] and 0 <= ri['r0'] and ri['rres'] < PP['RRGAIN'] * ri['r0']): off = (0.0, 0.0)
    wa = cv2.warpPerspective(ma.astype(np.uint8), Hm, (W, H), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP) > 0   # ma in b coords (static)
    Mt = np.float32([[1, 0, -off[0]], [0, 1, -off[1]]]); wa = cv2.warpAffine(wa.astype(np.uint8), Mt, (W, H), flags=cv2.INTER_NEAREST) > 0
    ca, cb = centroid(wa), centroid(mb)
    if ca is None or cb is None: cache[key] = None; return None
    d = cb - ca
    Ms = np.float32([[1, 0, d[0]], [0, 1, d[1]]]); ws = cv2.warpAffine(wa.astype(np.uint8), Ms, (W, H), flags=cv2.INTER_NEAREST) > 0
    iou = float((ws & mb).sum() / max((ws | mb).sum(), 1)); ar = float(mb.sum() / max(wa.sum(), 1))
    cache[key] = (d, iou, ar); return cache[key]


def coherent(clip, tr, f, cache):
    """>= 3 consecutive track frames incl. f with kept shape and coherent translation vs the static surroundings"""
    for w in ((f - 2, f - 1, f), (f - 1, f, f + 1), (f, f + 1, f + 2)):
        if not all(g in tr for g in w): continue
        r1 = reldisp(clip, w[0], tr[w[0]], w[1], tr[w[1]], cache); r2 = reldisp(clip, w[1], tr[w[1]], w[2], tr[w[2]], cache)
        if r1 is None or r2 is None: continue
        if not all(0.5 <= q[2] <= 2.0 and q[1] >= PP['CIOU'] for q in (r1, r2)): continue
        D = r1[0] + r2[0]
        if np.linalg.norm(D) >= PP['CT'] and float(r1[0] @ r2[0]) > 0: return True
    return False


def glued(clip, tr, cache):
    """max |cumulative displacement vs static surroundings| over the object's life <= GL0 + GL1 sqrt(area) -> glued (True / False / None)"""
    fs = sorted(tr)
    if len(fs) < 4: return None, {}
    D = np.zeros(2); mx = 0.0; n = 0
    for a, b in zip(fs[:-1], fs[1:]):
        if b - a > 2: continue
        q = reldisp(clip, a, tr[a], b, tr[b], cache)
        if q is None: continue
        D = D + q[0]; mx = max(mx, float(np.linalg.norm(D))); n += 1
    if n < 3: return None, {}
    area = float(np.median([tr[f].sum() for f in fs])); gl = PP['GL0'] + PP['GL1'] * np.sqrt(area)
    return bool(mx <= gl), dict(maxD=round(mx, 1), gl=round(gl, 1), npair=n)


def width_grows(clip, recs):
    """PX object level: far side of a near edge on most frames and epipolar width grows with camera translation"""
    px = [(j['f'], j['info']['ext']) for j in recs if 'ext' in j['info'] and j['info'].get('side', 0) > 0]
    allpx = [j for j in recs if 'ext' in j['info']]
    if len(px) < 4 or len(px) < 0.6 * max(len(allpx), 1): return False, {}
    f0 = px[0][0]; tt = np.array([np.linalg.norm(clip.rel(f0, f)[1]) for f, _ in px]); ee = np.array([e for _, e in px])
    if np.ptp(tt) < 1e-6 or np.ptp(ee) < 2: return False, {}
    rk = lambda v: np.argsort(np.argsort(v)).astype(float)
    rho = float(np.corrcoef(rk(tt), rk(ee))[0, 1])
    return bool(rho >= PP['PXR'] and ee[np.argmax(tt)] - ee[np.argmin(tt)] >= 2), dict(wrho=round(rho, 2))


def evaluate_object(clip, oi, src, tr, J, judge_frames, mode):
    """judge frames, temporal support, object rules. mode 'S3' | 'S4' | 'main'. Returns the set of frames to output (of tr) or None (= keep
    all, main objects with no judged frames)."""
    j0 = len(J); kept = {}; recs = []; cache = {}
    for f in judge_frames:
        if mode == 'S4':
            ok, why, inf = judge(clip, f, tr[f], (f - 4, f - 8), (), need_both=True)
        else:
            if f - 2 < 0 or f + 2 >= clip.n: continue
            ok, why, inf = judge(clip, f, tr[f], (f - 1, f - 2), (f + 1, f + 2))
        if ok and why == 'kept-unknown' and 'TC' in TESTS:
            if not coherent(clip, tr, f, cache): ok, why = False, 'unknown see-through, no coherent translation (light artefact?)'
            else: why = 'kept (unknown see-through + coherent translation)'
        rec = dict(tag=clip.tag, obj=oi, src=src, f=f, keep=ok, why=why, info=inf); J.append(rec)
        if mode == 'main' and why == NOCHG: continue      # main objects (found over longer windows): neutral, not judged
        recs.append(rec)
        if ok: kept[f] = True
    nj = len(recs)
    if nj == 0 and mode != 'main': return None
    drop = None
    if 'GL' in TESTS and (any(any(s in r['why'] for s in STATIC_WHY) for r in recs) or not kept):
        g, gi = glued(clip, tr, cache)
        if g: drop = 'glued to static structure ' + json.dumps(gi)
    if drop is None and 'PX' in TESTS:
        wg, wi = width_grows(clip, recs)
        if wg: drop = 'disocclusion sliver: width grows with camera translation ' + json.dumps(wi)
    if drop is None and nj and len(kept) < PP['KEEPFR'] * nj: drop = f'kept fraction {len(kept)}/{nj}'
    if mode == 'main' and nj == 0 and drop is None: return None
    if mode == 'S3' and drop is None:
        kf = sorted(kept); good = [f for f in kf if len([g for g in kf if f <= g < f + PP['S3SPAN']]) >= PP['S3NSEED']]
        if not good: drop = 'too few kept frames in span'
    if mode == 'S4' and drop is None:
        f0 = judge_frames[0]; rec = recs[0]
        if 'VD' in TESTS and rec['keep']:
            fe = max(tr); full = clip.T[fe] - clip.T[f0] >= PP['S4HOLD'] - 0.07
            mv = max(np.linalg.norm(clip.rel(f0, g)[1]) for g in range(f0, min(fe + 2, clip.n)))
            rot = max(np.degrees(np.arccos(np.clip((np.trace(clip.rel(f0, g)[0]) - 1) / 2, -1, 1))) for g in range(f0, min(fe + 2, clip.n)))
            if not full and (mv >= PP['VDT'] or rot >= PP['VDR']): drop = 'view dependent (hold ended while the camera moved)'
        if drop is None and not rec['keep']: drop = 'first frame rejected'
    J.append(dict(tag=clip.tag, obj=oi, src=src, f=-1, keep=drop is None, why=drop or 'object kept', info=dict(nj=nj, nkept=len(kept))))
    if drop is not None: return set()
    if mode == 'S4': return set(tr)            # S4 hold frames are not change frames: judged by the onset (+ VD)
    if mode == 'main':
        rej = {r['f'] for r in recs if not r['keep']}
        return set(tr) - rej if MAINFR else set(tr)
    out = set(kept)
    kf = sorted(kept)
    for a, b in zip(kf[:-1], kf[1:]):         # gap fill only with frames that could not be judged
        for g in range(a + 1, b):
            if g in tr and not (2 <= g < clip.n - 2) and b - a <= 3: out.add(g)
    return out


def newregs(st, tag):
    nd = NEWDIR.get(st[:2] if st[:2] in ('dP', 'dY') else st)
    R = {}
    for fn in sorted(glob.glob(f'{C.N}/{nd}/{tag}_*.pkl')):
        c = pickle.load(open(fn, 'rb'))
        for f, v in c['frames'].items():
            U = np.zeros((H, W), bool)
            for _, p in v: U |= C.up(p)
            R[f] = U
    return R


def main():
    st, tags = sys.argv[1], sys.argv[2:]
    out = os.environ['OUT']
    for s in ('main0', 'main1'): os.makedirs(f'{out}/{s}', exist_ok=True)
    for tag in tags:
        clip = C.clip_of(st, tag); Jl = []; t0 = time.time(); nreg = 0; NR = newregs(st, tag); tmain = 0.0
        for fn in C.chunk_files(st, tag)[:int(os.environ.get('NCHUNK', 10 ** 6))]:
            A = pickle.load(open(fn, 'rb')); src = C.objsrc(A)
            tracks = {}
            for f, v in A['frames'].items():
                for oi, p in v: tracks.setdefault(oi, {})[f] = C.up(p)
            keep0, keep1 = {}, {}
            for oi, tr in tracks.items():
                nreg += len(tr)
                if oi in src:
                    fs = sorted(tr) if src[oi] == 'S3' else [min(tr)]
                    k = evaluate_object(clip, oi, src[oi], tr, Jl, fs, src[oi]); keep0[oi] = keep1[oi] = (set(tr) if k is None else k)
                else:
                    keep0[oi] = set(tr); t1 = time.time()
                    jf = [f for f in sorted(tr) if not ((tr[f] & NR.get(f, np.zeros((H, W), bool))).sum() >= PP['MAINOV'] * tr[f].sum())]
                    k = evaluate_object(clip, oi, 'main', tr, Jl, jf, 'main') if jf else None
                    keep1[oi] = set(tr) if k is None else (k | (set(tr) - set(jf)))
                    tmain += time.time() - t1
            for nm, kp in (('main0', keep0), ('main1', keep1)):
                fr = {f: [(oi, p) for oi, p in v if f in kp[oi]] for f, v in A['frames'].items()}
                Bd = dict(A); Bd['frames'] = fr; Bd['pf61c'] = sorted(TESTS) + [nm, f'MAINFR={int(MAINFR)}']
                pickle.dump(Bd, open(f'{out}/{nm}/{os.path.basename(fn)}', 'wb'))
        with open(f'{out}/judge_{tag}.jsonl', 'w') as fh:
            for j in Jl: fh.write(json.dumps(j, default=float) + '\n')
        dt = time.time() - t0
        print(f'{tag} regions {nreg} judged {len(Jl)} kept {sum(j["keep"] for j in Jl)} time {dt:.0f} s (main {tmain:.0f} s) frames {clip.n}', flush=True)
        with open(f'{out}/time_{tag}.txt', 'w') as fh: fh.write(f'{dt:.2f} {nreg} {len(Jl)} {tmain:.2f} {clip.n}\n')


if __name__ == '__main__':
    main()
