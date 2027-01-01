"""t79/post79.py SET TAG [TAG ...]: T78 outline post-step on the hold output (design 055 §128).
Env IN = hold79 output chunk dir; OUT_F = STC + PER, OUT_S = STC only (item 2 off), OUT_P = PER only (item 1b off); QP = 'K=V,...';
QLOG = jsonl of changes.
- STC (item 1b, spill rejection by the region-level cover test): per output region m at g, colour-boundary regions (cov79.segment) that lie
  inside m, touch its outline and differ in colour from the rest (the body). At lags +-4 / +-8 the local static law (surround homography,
  m excluded) is fitted; a region whose outer edges follow the static law, whose interior stays at the static-law position, while the
  body's outer outline does NOT follow the static law (cov79.static_region) is static background; removed when static at >= STN lags and
  at no lag not static (untestable lags are unknown, dropped). >= KEEP of m stays, the connected part holding the body is kept.
- PER (item 2, persistent mover regions): per object (base id), mover regions get identities tracked by region correspondence: the mover
  law g-1 -> g = translation + scale (about the object centre) that best matches the previous regions' colours (interior + boundary px,
  after the camera-rotation pre-warp); every tracked region is carried by the law and re-matched to the colour regions at g (overlap with its
  prediction + colour). A region stays while matched; it leaves only on evidence: static law better than the mover law on >= LVS frames,
  or not matched / outside the hold region on >= LVN consecutive frames. A new region inside the hold region joins at once when it lies on
  the carried mover area (the mover's own surface), else after JN frames on the mover law. Output = union of the tracked regions
  (removals cut the hold mask, additions are added at half resolution). A gap in the hold output resets the object."""
import sys, os, glob, pickle, json, time
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
sys.path.insert(0, f'{N}/t79'); sys.path.insert(0, f'{N}/t66')
import common61b as C, bg66 as BG, cov79 as CV
import numpy as np, cv2
H, W = C.H, C.W; WW, WH = W // 2, H // 2
QP = dict(STC=1, PER=1, TP=0, TPK=5, TPV=0, PPL=0, PST=0, STN=2, KEEP=0.5, SMAX=0.5, CT=8.0, TAUC=14.0, LVS=2, LVN=3, JN=3, R=10, MINP=30, DMV=1.5)
for kv in [x for x in os.environ.get('QP', '').split(',') if x]:
    k, v = kv.split('='); QP[k] = type(QP[k])(float(v))
ST = dict(calls=0, stc=0, stc_px=0, per_frames=0, per_add=0, per_rem=0, leave_static=0, leave_miss=0, join_now=0, join_late=0, t_stc=0.0, t_per=0.0)
_HL = {}
k3 = np.ones((3, 3), np.uint8)


def up(p): return np.unpackbits(p)[:H * W].reshape(H, W).astype(bool)
def half(m): return cv2.resize(m.astype(np.uint8), (WW, WH), interpolation=cv2.INTER_AREA) > 0
def full(m): return cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0


def hlab(clip, f):
    k = (clip.tag, f)
    if k not in _HL:
        if len(_HL) > 40: _HL.pop(next(iter(_HL)))
        _HL[k] = cv2.resize(BG.blab(clip, f), (WW, WH), interpolation=cv2.INTER_AREA).astype(np.float32)
    return _HL[k]


def rotA(clip, g, h):
    """half-res homography mapping g px -> h px for a static point at infinity (camera rotation)"""
    Rr, t = clip.rel(g, h); K = C.M.KH; A = K @ Rr @ np.linalg.inv(K)
    S = np.array([[2, 0, 0.5], [0, 2, 0.5], [0, 0, 1.0]]); Si = np.linalg.inv(S); return Si @ A @ S


def warp_in(clip, g, h):
    """frame h (half-res Lab) resampled into g's coordinates (rotation pre-warp)"""
    return cv2.warpPerspective(hlab(clip, h), rotA(clip, g, h), (WW, WH), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)


def boxof(m, f=0.5, mn=8):
    ys, xs = np.nonzero(m); hh, ww = ys.max() - ys.min() + 1, xs.max() - xs.min() + 1; gy, gx = max(mn, int(f * hh)), max(mn, int(f * ww))
    return (max(0, ys.min() - gy), min(WH, ys.max() + 1 + gy), max(0, xs.min() - gx), min(WW, xs.max() + 1 + gx))


# ---------------------------------------------------------------- STC (item 1b)
def stc(clip, g, m, excl):
    """T79: + TP (thin pieces: the connected parts of the mask removed by an opening with a TPK x TPK square are candidates of their own,
    whatever share of their colour regions lies outside the mask: a thin static strip (baseboard band, wall
    edge) merged into one colour region with a same-coloured part of the mover is separated by shape) and PPL (per lag the verdict of
    the plane + parallax law vs the body law, cov79.static_region_pp, replaces the plane-only verdict when it is not unknown)."""
    mh = half(m)
    if mh.sum() < QP['MINP']: return None
    Lg = hlab(clip, g); box = boxof(mh, 0.3, 4); lab = CV.segment(Lg, box)
    edge = mh & ~(cv2.erode(mh.astype(np.uint8), k3, borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0)
    regs = []
    for r in np.unique(lab[mh]):
        if r < 0: continue
        R_ = lab == r; S = R_ & mh
        if S.sum() < 8 or S.sum() < 0.6 * R_.sum() or S.sum() > QP['SMAX'] * mh.sum() or not (S & edge).any(): continue
        body = mh & ~S
        if np.linalg.norm(Lg[S].mean(0) - Lg[body].mean(0)) < QP['CT']: continue
        regs.append((int(r), S))
    if QP['TP']:
        kk = int(QP['TPK']); op = cv2.morphologyEx(mh.astype(np.uint8), cv2.MORPH_OPEN, np.ones((kk, kk), np.uint8)) > 0; thin = mh & ~op
        if thin.sum() >= 8:
            n_, cc_ = cv2.connectedComponents(thin.astype(np.uint8), connectivity=8)
            for i in range(1, n_):
                S = cc_ == i
                if S.sum() < 8 or S.sum() > QP['SMAX'] * mh.sum(): continue
                if any((S & S2).sum() >= 0.8 * S.sum() for _, S2 in regs): continue
                if np.linalg.norm(Lg[S].mean(0) - Lg[mh & ~S].mean(0)) < QP['CT']: continue
                regs.append((1000 + i, S))
    if not regs: return None
    wide = boxof(mh, 1.0, 16); vt = {r: [] for r, _ in regs}; pinf = {r: [] for r, _ in regs}
    allc = np.any([S for _, S in regs], 0); body0 = mh & ~allc
    if body0.sum() < 0.3 * mh.sum(): body0 = mh
    for k in (-8, -4, 4, 8):
        if not 0 <= g + k < clip.n: continue
        L1w = warp_in(clip, g, g + k)
        if QP['PPL']:
            Hm, e = CV.static_law(Lg, L1w, CV.dil(mh | excl, 3), wide, k)
            if Hm is None: continue
            BL = CV.body_laws(Lg, L1w, Hm, e, body0, int(QP['R']))
        else:
            Hm, _ = CV.static_h(Lg, L1w, CV.dil(mh | excl, 3), wide, k)
            if Hm is None: continue
        for r, S in regs:
            v = CV.static_region(Lg, L1w, Hm, S, mh & ~S)
            if QP['PPL']:
                v2, inf_ = CV.static_region_pp(Lg, L1w, Hm, e, S, BL); pinf[r].append((k, None if v2 is None else int(v2), inf_, e is not None))
                if v2 is not None: v = v2
            if v is not None: vt[r].append(bool(v))
    rem = np.zeros_like(mh); cut = []
    for r, S in regs:
        ok_ = sum(vt[r]) >= QP['STN'] and all(vt[r])
        # TPV: a thin piece (1-3 px wide at half res) is matched at sub-pixel precision; one non-static lag among >= 3 static ones is the
        # rounding noise of a 1 px line, not motion (a moving thin part never shows static at 3 lags while the body moves)
        if QP['TPV'] and r >= 1000 and sum(vt[r]) >= 3 and len(vt[r]) - sum(vt[r]) <= 1: ok_ = True
        if ok_: rem |= S; cut.append((r, int(S.sum()), vt[r]))
    if not cut: return dict(nocut=1, vt=vt) if os.environ.get("STCDBG") else None
    keep = mh & ~rem
    if keep.sum() < QP['KEEP'] * mh.sum(): return dict(guard=1, cut=cut)
    n, cc, st_, _ = cv2.connectedComponentsWithStats(keep.astype(np.uint8), connectivity=8)
    if n > 2: keep = cc == (1 + int(np.argmax(st_[1:, 4])))
    out = m & ~(full(mh & ~keep) & ~full(CV.dil(keep, 0)))
    return dict(mask=out, cut=cut, px=int((m & ~out).sum()))


# ---------------------------------------------------------------- PER (item 2)
def mover_law(L0w, Lg, regm, R):
    """translation + scale (about the regions' centre) that best matches the previous regions' colours (prev image already rotation-warped
    into g) -> (dx, dy, s, cost at law, cost at static)"""
    ys, xs = np.nonzero(regm)
    if len(ys) < 8: return None
    ed = regm & ~(cv2.erode(regm.astype(np.uint8), k3) > 0); ey, ex = np.nonzero(ed)
    ys = np.concatenate([ys, ey]); xs = np.concatenate([xs, ex])
    if len(ys) > 800: i_ = np.linspace(0, len(ys) - 1, 800).astype(int); ys, xs = ys[i_], xs[i_]
    cy, cx = ys.mean(), xs.mean(); v0 = L0w[ys, xs]; best = None; stat = None
    for s in (0.94, 1.0, 1.06):
        bx = cx + s * (xs - cx); by = cy + s * (ys - cy)
        for dy in range(-R, R + 1):
            yy = np.rint(by + dy).astype(int); oky = (yy >= 0) & (yy < WH)
            for dx in range(-R, R + 1):
                xx = np.rint(bx + dx).astype(int); ok = oky & (xx >= 0) & (xx < WW)
                if ok.sum() < 0.7 * len(ys): continue
                d = Lg[yy[ok], xx[ok]] - v0[ok]; c = float(np.minimum(np.sqrt((d * d).sum(-1)) / 10.0, 3.0).mean())
                if s == 1.0 and dx == 0 and dy == 0: stat = c
                if best is None or c < best[3] - 1e-9 or (abs(c - best[3]) < 1e-9 and abs(dx) + abs(dy) < abs(best[0]) + abs(best[1])): best = (dx, dy, s, c)
    if best is None: return None
    return best + (stat if stat is not None else 3.0, cx, cy)


def aff(m, law):
    dx, dy, s, _, _, cx, cy = law
    M = np.float32([[s, 0, cx * (1 - s) + dx], [0, s, cy * (1 - s) + dy]])
    return cv2.warpAffine(m.astype(np.uint8), M, (WW, WH), flags=cv2.INTER_NEAREST) > 0


def per_seq(clip, seq, ql, tag, b):
    """seq {g: full-res union mask}. Returns {g: (half-res output mask, info)}"""
    out = {}; regs = []; pend = []; prev = None; SL = {}
    for g in sorted(seq):
        raw = half(seq[g])
        if raw.sum() < QP['MINP']: regs = []; pend = []; prev = None; continue
        Lg = hlab(clip, g); box = boxof(raw | (np.any([r['m'] for r in regs], 0) if regs else raw), 0.3, 6); lab = CV.segment(Lg, box)
        segs = [(int(r), lab == r) for r in np.unique(lab[CV.dil(raw, 4)]) if r >= 0]
        cols = {r: Lg[c].mean(0) for r, c in segs}
        if prev is None or prev != g - 1 or not regs:
            regs = [dict(m=c & raw, col=cols[r], miss=0, stat=0, outc=0) for r, c in segs if (c & raw).sum() >= 0.5 * c.sum() and (c & raw).sum() >= 4]
            pend = []; prev = g; out[g] = (raw, dict(init=len(regs))); continue
        A = rotA(clip, g - 1, g)
        wm = lambda m: cv2.warpPerspective(m.astype(np.uint8), A, (WW, WH), flags=cv2.INTER_NEAREST) > 0
        L0w = cv2.warpPerspective(hlab(clip, g - 1), A, (WW, WH), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        allp = np.any([wm(r['m']) for r in regs], 0)
        law = mover_law(L0w, Lg, allp, int(QP['R']))
        if law is None: regs = []; prev = None; out[g] = (raw, dict(nolaw=1)); continue
        mvd = np.hypot(law[0], law[1]) + abs(law[2] - 1) * np.sqrt(allp.sum())
        used = set(); nr = []; info = dict(law=[int(law[0]), int(law[1]), law[2]], rl=0, rs=0, jn=0, jl=0)
        for r in regs:
            pr = aff(wm(r['m']), law); prd = CV.dil(pr, 2); got = np.zeros_like(raw)
            for sid, c in segs:
                if sid in used: continue
                if (c & prd).sum() >= 0.5 * c.sum() and np.linalg.norm(cols[sid] - r['col']) < QP['TAUC']: got |= c & prd; used.add(sid)
            if got.sum() >= 4:
                # region present in the hold mask: its outline there is the hold's (no boundary growth); dropped by the hold: persists
                r['drop'] = (got & raw).sum() < 0.5 * got.sum(); r['m'] = got if r['drop'] else got & raw; r['miss'] = 0
            elif (pr & raw).sum() >= 0.3 * max(pr.sum(), 1): r['m'] = pr & raw; r['miss'] = 0; r['drop'] = False     # deforming part: follows the body inside the hold region
            else: r['m'] = pr; r['miss'] += 1; r['drop'] = True
            r['outc'] = r['outc'] + 1 if (r['m'] & raw).sum() < 0.2 * max(r['m'].sum(), 1) else 0
            if r['miss'] >= QP['LVN'] or r['outc'] >= QP['LVN']: info['rl'] += 1; ST['leave_miss'] += 1; continue
            nr.append(r)
        regs = []; left_ = []
        for r in nr:
            ys, xs = np.nonzero(r['m'])
            if r.get('drop') and not (mvd >= QP['DMV'] and len(ys) >= 6): info['rl'] += 1; ST['leave_miss'] += 1; continue
            if mvd >= QP['DMV'] and len(ys) >= 6:
                # the region at g vs g-1: static = same px in the rotation-warped g-1; mover = px moved back by the law
                dx, dy, s, _, _, cx, cy = law
                bx = np.rint(cx + (xs - dx - cx) / s).astype(int); by = np.rint(cy + (ys - dy - cy) / s).astype(int)
                ok = (bx >= 0) & (bx < WW) & (by >= 0) & (by < WH)
                cs = float(np.minimum(np.linalg.norm(L0w[ys, xs] - Lg[ys, xs], axis=1) / 10, 3).mean())
                if QP['PST']:
                    # PST: the static position is given by the local static law (surround plane homography g -> g-1, mover excluded), not by the
                    # rotation pre-warp alone: under camera translation a static region does not stay at the same px
                    if SL.get('g') != g:
                        SL['g'] = g; SL['H'], _ = CV.static_h(Lg, L0w, CV.dil(raw | allp, 3), boxof(raw, 1.0, 16), 1)
                    if SL['H'] is not None:
                        qx, qy = CV.hmap(SL['H'], ys, xs); cs = min(cs, CV._cost(Lg, L0w, ys, xs, qx, qy))
                cm = float(np.minimum(np.linalg.norm(L0w[by[ok], bx[ok]] - Lg[ys[ok], xs[ok]], axis=1) / 10, 3).mean()) if ok.sum() >= 6 else 3.0
                r['stat'] = r['stat'] + 1 if (cs < cm - 0.15 and cs < 0.5) else 0     # static only on a good match at the static position
                if r['stat'] >= QP['LVS']: info['rs'] += 1; ST['leave_static'] += 1; left_.append(r['m'] & raw); continue
                # a region the hold dropped persists only on positive evidence that it moves with the mover (law clearly better than static)
                if r.get('drop') and not cm < cs - 0.15: info['rl'] += 1; ST['leave_miss'] += 1; continue
            regs.append(r)
        carried = np.any([r['m'] for r in regs], 0) if regs else np.zeros_like(raw)
        npend = []
        for sid, c in segs:
            if sid in used: continue
            ci = c & raw
            if ci.sum() < 0.5 * c.sum() or ci.sum() < 4: continue
            if (ci & CV.dil(carried, 3)).sum() >= 0.5 * ci.sum() and (ci & carried).sum() > 0:
                regs.append(dict(m=ci, col=cols[sid], miss=0, stat=0, outc=0)); info['jn'] += 1; ST['join_now'] += 1; continue
            hit = None
            for p in pend:
                if (aff(wm(p['m']), law) & ci).sum() >= 0.3 * ci.sum() and np.linalg.norm(p['col'] - cols[sid]) < QP['TAUC']: hit = p; break
            cnt = hit['cnt'] + 1 if hit else 1
            if cnt >= QP['JN']: regs.append(dict(m=ci, col=cols[sid], miss=0, stat=0, outc=0)); info['jl'] += 1; ST['join_late'] += 1
            else: npend.append(dict(m=ci, col=cols[sid], cnt=cnt))
        pend = npend; prev = g
        # removed from the hold mask only: px of not-yet-joined new regions and of regions that left on evidence; every other hold px stays
        rmv = np.zeros_like(raw)
        for p in pend: rmv |= p['m']
        for r in left_: rmv |= r
        om = (np.any([r['m'] for r in regs], 0) if regs else np.zeros_like(raw)) | (raw & ~rmv)
        if om.sum() < 0.5 * raw.sum(): om = raw; info['guard'] = 1
        out[g] = (om, info)
    return out


def main():
    st, tags = sys.argv[1], sys.argv[2:]
    IN = os.environ['IN']; OD = {k: os.environ.get(k) for k in ('OUT_F', 'OUT_S', 'OUT_P') if os.environ.get(k)}
    for d in OD.values(): os.makedirs(d, exist_ok=True)
    ql = open(os.environ['QLOG'], 'a') if os.environ.get('QLOG') else None; tt = time.time(); nfr = 0
    for tag in tags:
        clip = C.clip_of(st, tag); t1 = time.time(); fns = sorted(glob.glob(f'{IN}/{tag}_*.pkl')); CH = {fn: pickle.load(open(fn, 'rb')) for fn in fns}
        FR = {}
        for fn, A in CH.items():
            nfr += A['b'] - A['a'] + 1
            for f, v in A['frames'].items(): FR[f] = [(oi, up(p)) for oi, p in v]
        STCm = {}
        if QP['STC'] and ('OUT_F' in OD or 'OUT_S' in OD):
            t0 = time.time()
            for f in sorted(FR):
                v = FR[f]
                for j, (oi, mm) in enumerate(v):
                    ST['calls'] += 1; ex = np.zeros((WH, WW), bool)
                    for jj, (_, m2) in enumerate(v):
                        if jj != j: ex |= half(m2)
                    try: r = stc(clip, f, mm, ex)
                    except Exception as e_: r = dict(err=str(e_)[:60])
                    if r is None: continue
                    if ql: ql.write(json.dumps(dict(tag=tag, g=int(f), obj=int(oi), step='stc', **{k: v_ for k, v_ in r.items() if k != 'mask'}), default=str) + '\n')
                    if r.get('px'): STCm[(f, j)] = r['mask']; ST['stc'] += 1; ST['stc_px'] += r['px']
            ST['t_stc'] += time.time() - t0

        def run_per(base):
            t0 = time.time(); res = {}; byb = {}
            for f, v in FR.items():
                for j, (oi, mm) in enumerate(v): byb.setdefault(oi % 100000, {}).setdefault(f, []).append((j, base.get((f, j), mm)))
            for b, d in byb.items():
                seq = {f: np.any([m_ for _, m_ in L], 0) for f, L in d.items()}
                for f, (om, info) in per_seq(clip, seq, ql, tag, b).items():
                    raw = half(seq[f]); rem = raw & ~om; add = om & ~raw
                    if not rem.any() and not add.any(): continue
                    newf = (seq[f] & ~full(rem)) | (full(add) & ~seq[f])
                    if newf.sum() < 0.5 * seq[f].sum(): continue
                    ST['per_frames'] += 1; ST['per_add'] += int(add.sum()); ST['per_rem'] += int(rem.sum())
                    L = d[f]; big = max(range(len(L)), key=lambda i: L[i][1].sum())
                    for i, (j, m_) in enumerate(L): res[(f, j)] = (m_ & newf) | ((newf & ~seq[f]) if i == big else False)
                    if ql: ql.write(json.dumps(dict(tag=tag, g=int(f), base=int(b), step='per', add=int(add.sum()), rem=int(rem.sum()), **info), default=str) + '\n')
            ST['t_per'] += time.time() - t0
            return res
        VAR = {}
        if 'OUT_S' in OD: VAR['OUT_S'] = STCm
        if 'OUT_F' in OD: VAR['OUT_F'] = {**STCm, **(run_per(STCm) if QP['PER'] else {})}
        if 'OUT_P' in OD: VAR['OUT_P'] = run_per({})
        for k, mods in VAR.items():
            for fn, A in CH.items():
                fr = {}
                for f, v in A['frames'].items():
                    nv = []
                    for j, (oi, p) in enumerate(v):
                        mm = mods.get((f, j))
                        if mm is None: nv.append((oi, p))
                        elif mm.sum() >= 4: nv.append((oi, np.packbits(mm.ravel())))
                    fr[f] = nv
                Bd = dict(A); Bd['frames'] = fr; Bd['post79'] = dict(QP, var=k); pickle.dump(Bd, open(f'{OD[k]}/{os.path.basename(fn)}', 'wb'))
        nf = sum(A['b'] - A['a'] + 1 for A in CH.values())
        for d in OD.values():
            with open(f'{d}/time77p_{tag}.txt', 'w') as fh: fh.write(f'{time.time() - t1:.2f} {nf}\n')
        if ql: ql.flush()
    print(f'post79 {st} {len(tags)} tags {nfr} frames {json.dumps({k: (round(v, 1) if isinstance(v, float) else v) for k, v in ST.items()})} {time.time() - tt:.0f} s', flush=True)


if __name__ == '__main__':
    main()
