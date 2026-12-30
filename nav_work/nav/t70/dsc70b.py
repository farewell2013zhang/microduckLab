"""t61e/dsc61e.py = t61d/dsc61d.py + the MIRROR reflection class of mir61e (counted with osh, also as mir; rule in mir61e) + env FRJ=file
(per-frame hit / moving / spill / false / osh rows and per-segment found flags of both dirs, for the spill-rate accounting). t61d doc: t61d/dsc61d.py = t61c/dsc61b.py + (1) OWN-SHADOW class (T61d item 4, rule fixed before results): a false region / spill blob that is
not a refl59 reflection counts as the mover's own detached shadow / reflection (column osh, lowest class, neither false nor spill) if
  - it lies below a truth mover (each connected truth component separately; centroid below the mover's bbox bottom, top below the mover's centre, gap <= max(6 h, 40) half px),
  - within 3 mover widths horizontally (|centroid x - mover centre x| <= 3 max(w, 4)), and
  - its motion follows the mover: on >= 2 of the frames f-3..f+3 a detected region of the same run that passes the same position test lies
    near it, the mover moved >= 2 px over those frames, and every pair's horizontal displacement agrees with the mover's
    (|dx_blob - dx_mover| <= max(3, 0.5 |dx_mover|)). Untestable (too few neighbour frames / mover still) -> stays false/spill.
  Each such region is linked to the id of the region hitting the mover in that frame (osh_links). (2) drawings with draw61d.panel (title
above, legend below the image, 3x zoom of small wrong regions). Original doc (t61b/dsc61b.py):
t61b/dsc61b.py = t61/dsc61.py + per false region object ids (FOBJ: tag, frame, combo id, false2 flag) in the JSON output, for the
false-type counts of T61b. Original doc: t61/dsc61.py KIND REFDIR DIR TAG [TAG ...]: dev / final score of chunk outputs DIR vs REFDIR (both chunk pkl dirs) on the scored frames of TAGs
(case windows 0.5 / 1.0 s, pok, not clipped = drawset59 / refl59 rules). KIND twin (t58 tune / seen233: truth58 fix, default paths) | t59
(twin fresh + vision-sim: sc59 setup, truth59). Per frame: false (outline < 10 % on truth+8, not a reflection), refl (refl59 test), spill
major / minor (lk51.leak_blobs minus reflections, minor58), miss (truth >= 300 px, > 0.1 m/s, no hit), hit; moving segments (miss59 rules:
truth >= 40 px and > 0.1 m/s, runs gap <= 3, >= 3 frames) found = >= 1 hit; IoU on hit frames. Only frames present in BOTH dirs.
Env DRAW=dir: draw every frame of DIR that is false / spill / refl / miss (and newly missed segment frames) as original | result.
Env LIST=file: per-frame lines. Prints a JSON line per dir.
T61 addition (user 2026-12-26): false2 / spill2 = a false region within max(16, 0.5 x truth bbox size) half px of the truth mask counts as
spill, not false (old false / spill kept); s4g = false frames of S4 regions (combo ids >= 10000) split into beside_mover /
disocclusion_sliver / light_highlight (rules in s4group)."""
import sys, os, glob, pickle, json
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
kind, refd, dd, tags = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
if kind == 't59':
    sys.path.insert(0, f'{N}/t59'); import sc59
    import truth59 as TR
else:
    for p in (f'{N}/t58', f'{N}/t53/e51', f'{N}/seg44'): sys.path.insert(0, p)
    import truth58 as TR
import numpy as np, cv2
import ref46 as M, clip51 as CL, eval53 as E, render44 as R4, lk51 as LK, minor58 as MN
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t66'); import draw61d as DR, mir61e as MR
OSHL = []; MIRF = set(); FRJ = []
TR.patch(M)
K9 = np.ones((9, 9), np.uint8); K17 = np.ones((17, 17), np.uint8)
def unpack(p): return np.unpackbits(p)[:M.H * M.W].reshape(M.H, M.W).astype(bool)
def frames(cdir, tag):
    FR = {}
    for fn in sorted(glob.glob(f'{cdir}/{tag}_*.pkl')):
        c = pickle.load(open(fn, 'rb'))
        for f in range(c['a'], c['b'] + 1): FR.setdefault(f, [])
        for f, v in c['frames'].items(): FR[f] = [unpack(p) for oi, p in v]; IDS[(cdir, tag, f)] = [oi for oi, p in v]
    return FR
IDS = {}; FOBJ = []
def adj_dist(tmh):
    """T61 user rule 2026-12-26 (fixed before results): 'next to a mover' = the region lies within max(16, 0.5 x max(truth bbox w, h)) half px
    of the truth mask in the same frame"""
    ys, xs = np.nonzero(tmh)
    if not len(xs): return None
    return max(16.0, 0.5 * max(xs.max() - xs.min() + 1, ys.max() - ys.min() + 1))
def near_truth(m, tmh, dist):
    if dist is None: return False
    dt = cv2.distanceTransform((~tmh).astype(np.uint8), cv2.DIST_L2, 3)
    return bool(dt[m].min() <= dist) if m.any() else False
def s4group(m, img, tmh, dist):
    """S4 false region type (fixed rule, 2026-12-26): beside a mover (near_truth) | parallax disocclusion sliver (thin: min side of the
    rotated bounding box <= 6 px or elongation >= 3) | light / highlight on a static surface (rest)"""
    if near_truth(m, tmh, dist): return 'beside_mover'
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    (_, _), (w, h), _ = cv2.minAreaRect(max(cs, key=cv2.contourArea))
    if min(w, h) <= 6 or max(w, h) >= 3 * max(min(w, h), 1): return 'disocclusion_sliver'
    return 'light_highlight'
def mirror(tmh):
    ys = np.where(tmh.any(1))[0]; xs = np.where(tmh.any(0))[0]
    if len(ys) == 0: return None, None
    return (int(xs.min()), int(xs.max()), int(ys.max()) - int(ys.min()) + 1), int(ys.max())
def isrefl(m, mir, yb):
    if mir is None: return False
    x0, x1, h = mir; yy, xx = np.where(m)
    if len(yy) == 0 or yy.min() <= yb or yy.min() - yb > 4 * h: return False
    cols = np.unique(xx); w = cols.max() - cols.min() + 1; tw = x1 - x0 + 1
    return ((cols >= x0 - 4) & (cols <= x1 + 4)).mean() >= 0.6 and w <= 1.6 * tw
def comps(t):
    """one bbox dict per truth mover (connected component >= 10 half px)"""
    n, lab, st, cen = cv2.connectedComponentsWithStats(t.astype(np.uint8), 8); out = []
    for i in range(1, n):
        if st[i, 4] < 10: continue
        x, y, w, h = st[i, :4]; out.append(dict(x0=x, x1=x + w - 1, y0=y, y1=y + h - 1, cx=cen[i, 0], cy=cen[i, 1], w=w, h=h))
    return out
def below(m, b):
    ys, xs = np.nonzero(m)
    if not len(xs) or b is None: return None
    bx, by = xs.mean(), ys.mean()
    if by > b['y1'] and ys.min() > b['cy'] and by - b['y1'] <= max(6 * b['h'], 40) and abs(bx - b['cx']) <= 3 * max(b['w'], 4): return bx, by
    return None
def isown(m, f, FR, TH):
    for b in comps(TH(f)):
        p = below(m, b)
        if p is None: continue
        pairs = []
        for g in range(f - 3, f + 4):
            if g == f or g not in FR: continue
            cg = comps(TH(g))
            if not cg: continue
            bg = min(cg, key=lambda c: np.hypot(c['cx'] - b['cx'], c['cy'] - b['cy']))
            if np.hypot(bg['cx'] - b['cx'], bg['cy'] - b['cy']) > 3 * max(b['w'], b['h']) + 10: continue
            best = None
            for mg in FR[g]:
                q = below(mg, bg)
                if q is None: continue
                d = np.hypot(q[0] - p[0], q[1] - p[1])
                if d <= 2 * bg['w'] + abs(bg['cx'] - b['cx']) + 6 and (best is None or d < best[0]): best = (d, q)
            if best: pairs.append((best[1][0] - p[0], bg['cx'] - b['cx'], bg['cy'] - b['cy']))
        if len(pairs) < 2 or max(np.hypot(dx, dy) for _, dx, dy in pairs) < 2: continue
        if all(abs(xb - xt) <= max(3, 0.5 * abs(xt)) for xb, xt, _ in pairs): return True
    return False
def score(FRS, tag, clip, S, ev_all):
    """per frame dict for each dir"""
    Z = clip.Z; out = [dict() for _ in FRS]; THc = {}
    def TH(g):
        if g not in THc: THc[g] = LK.truth_half(S, Z, g, R4) if 0 <= g < clip.n else np.zeros((M.H, M.W), bool)
        return THc[g]
    for f in ev_all:
        tmh = TH(f); d8 = cv2.dilate(tmh.astype(np.uint8), K9) > 0; d16 = cv2.dilate(tmh.astype(np.uint8), K17) > 0
        sp = float(Z['tspeed'][f]); npx = int(Z['npx'][f]); mir, yb = mirror(tmh)
        for di, FR in enumerate(FRS):
            regs = FR[f]; hit = False; fl = False; rf = False; iou = 0.0; fadj = False; fl2 = False; s4g = []; osh = False; wrong = []; ownm = []
            dist = adj_dist(tmh) if npx >= 40 else None; ids = IDS.get((DIRS[di], tag, f), [])
            for ri, m in enumerate(regs):
                ar = m.sum(); i8 = (m & d8).sum(); i16 = (m & d16).sum()
                if i16 < 0.1 * ar:
                    if isrefl(m, mir, yb): rf = True; ownm.append(m)
                    elif isown(m, f, FR, TH) or MR.ismirror(m, clip.img(f), tmh):
                        if not isown(m, f, FR, TH): MIRF.add((di, tag, f))
                        osh = True; ownm.append(m)
                        hid = [ids[j] for j, mm in enumerate(regs) if j < len(ids) and (mm & d8).sum() >= 0.3 * mm.sum()]
                        OSHL.append((tag, int(f), int(ids[ri]) if ri < len(ids) else -1, [int(x) for x in hid], di))
                    else:
                        wrong.append(m)
                        fl = True
                        if near_truth(m, tmh, dist): fadj = True
                        else: fl2 = True
                        if ri < len(ids) and ids[ri] >= 10000: s4g.append(s4group(m, clip.img(f), tmh, dist)); FOBJ.append((tag, int(f), int(ids[ri]), int(not near_truth(m, tmh, dist)), di))
                        elif ri < len(ids): FOBJ.append((tag, int(f), int(ids[ri]), int(not near_truth(m, tmh, dist)), di))
                elif (i8 >= 0.3 * ar or i8 >= 75) and npx >= 40:
                    if sp >= 0.05: hit = True
                    iou = max(iou, float((m & tmh).sum() / max((m | tmh).sum(), 1)))
            bl0 = LK.leak_blobs(regs, tmh); bl1 = [b for b in bl0 if not isrefl(b[3], mir, yb)]
            if len(bl1) < len(bl0): rf = True; ownm += [b[3] for b in bl0 if isrefl(b[3], mir, yb)]
            bl2 = [b for b in bl1 if not isown(b[3], f, FR, TH)]
            bl = [b for b in bl2 if not MR.ismirror(b[3], clip.img(f), tmh)]
            if len(bl) < len(bl2): MIRF.add((di, tag, f))
            if len(bl) < len(bl1): osh = True; ownm += [b[3] for b in bl1 if not any(b is c for c in bl)]
            wrong += [b[3] for b in bl]
            kd = MN.frame_kind(clip.img(f), bl, tmh)[0] if bl else None
            if npx >= 300 and sp > 0.1 and not hit: wrong.append(tmh)
            FRJ.append((di, tag, int(f), int(hit), int(npx >= 40 and sp > 0.1), kd or '', int(fl), int(osh)))
            out[di][f] = dict(osh=osh, wrong=wrong, ownm=ownm, false2=fl2, spill2=bool(kd) or fadj, s4g=s4g, false=fl, refl=rf, spill=kd, miss=npx >= 300 and sp > 0.1 and not hit, hit=hit, iou=iou if hit else None,
                              mov=npx >= 40 and sp > 0.1, hitany=any(((m & d8).sum() >= 0.3 * m.sum() or (m & d8).sum() >= 75) and (m & d16).sum() >= 0.1 * m.sum() for m in regs) and npx >= 40, tmh=tmh, regs=regs, bl=bl)
    return out
def segs(R):
    fs = sorted(f for f, r in R.items() if r['mov']); out = []; cur = []
    for f in fs:
        if cur and f - cur[-1] > 3: out.append(cur); cur = []
        cur.append(f)
    if cur: out.append(cur)
    return [s for s in out if len(s) >= 3]
DRAW = os.environ.get('DRAW'); LIST = os.environ.get('LIST')
tot = [dict(osh=0, frames=0, false2=0, spill2=0, s4g={}, false=0, spill_major=0, spill_minor=0, refl=0, miss=0, seg=0, seg_found=0, iou=[], hit=0, mov=0) for _ in range(2)]
F2L = []; S2L = []; EVW = {}; lines = []; newmiss = []; S4EX = {}; SEGJ = []
if DRAW: os.makedirs(DRAW, exist_ok=True)
for tag in tags:
    clip = M.Clip(tag); T = clip.T; S = TR.seg(tag)
    FRS = [frames(refd, tag), frames(dd, tag)]; DIRS = [refd, dd]
    ev = set()
    for c in E.cases_of(tag):
        for Wd in (0.5, 1.0):
            i0, i1 = E.windows(tag, T, c, Wd); ev.update(f for f in range(i0, i1 + 1) if f in FRS[0] and f in FRS[1] and S['pok'][f] and not CL.clipped(tag, f))
    evw = sorted(ev); EVW[tag] = evw
    if os.environ.get('ALLF'): ev = {f for f in FRS[1] if f in FRS[0] and f < len(S['pok']) and S['pok'][f] and not CL.clipped(tag, f)}
    ev = sorted(ev)
    if not ev: continue
    RS = score(FRS, tag, clip, S, ev)
    # segments on all common chunk frames (miss59 rule), only frames scored here
    for di in range(2):
        R = RS[di]; t = tot[di]; t['frames'] += len(R)
        for f, r in R.items():
            t['false2'] += r['false2']; t['spill2'] += r['spill2']
            for g_ in set(r['s4g']): t['s4g'][g_] = t['s4g'].get(g_, 0) + 1; S4EX.setdefault(g_, []).append((tag, f))
            t['osh'] += r['osh']; t['false'] += r['false']; t['refl'] += r['refl']; t['miss'] += r['miss']; t['hit'] += r['hit']; t['mov'] += r['mov']
            if r['spill']: t['spill_' + r['spill']] += 1
            if r['iou'] is not None: t['iou'].append(r['iou'])
        for sg in segs(R):
            t['seg'] += 1; fnd = any(R[f]['hitany'] for f in sg); t['seg_found'] += fnd; SEGJ.append((di, tag, sg[0], sg[-1], int(fnd)))
            if di == 1 and not fnd and any(RS[0][f]['hitany'] for f in sg): newmiss.append((tag, sg[0], sg[-1]))
    nm = {(tag, f) for t_, a, b in newmiss if t_ == tag for f in range(a, b + 1)}
    for f in ev:
        r = RS[1][f]; r0 = RS[0][f]
        if r['false2']: F2L.append((tag, int(f)))
        if r['spill2']: S2L.append((tag, int(f)))
        st = [k for k in ('false', 'refl', 'osh', 'miss') if r[k]] + ([f'spill_{r["spill"]}'] if r['spill'] else [])
        st0 = [k for k in ('false', 'refl', 'osh', 'miss') if r0[k]] + ([f'spill_{r0["spill"]}'] if r0['spill'] else [])
        if os.environ.get('DRAWX') and r['false'] and f not in set(EVW[tag]):
            os.makedirs(os.environ['DRAWX'], exist_ok=True); pan = DR.panel(clip.img(f), r['regs'], r['tmh'], [f'{os.environ.get("VNAME", "")} {tag} f{f}: false outside the case windows', 'red = false region'], r['bl'], wrong=r['wrong'], own=r['ownm'])
            cv2.imwrite(f"{os.environ['DRAWX']}/false_all_{tag}_{f}.jpg", pan, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if st or st0: lines.append(f'{tag} {f} ref={"+".join(st0) or "ok"} new={"+".join(st) or "ok"}')
        if DRAW and ((any(k in ('false', 'miss', 'osh') for k in st) or r['spill'] or (tag, f) in nm) and (st != st0 or os.environ.get('DRAWALL'))):
            lab = '+'.join(st) or 'newly_missed'
            pan = DR.panel(clip.img(f), r['regs'], r['tmh'], [f'{os.environ.get("VNAME", os.path.basename(dd))} {tag} f{f}: {lab}', f'baseline NEW: {"+".join(st0) or "ok"}'], r['bl'], wrong=r['wrong'], own=r['ownm'])
            cv2.imwrite(f'{DRAW}/{lab}_{tag}_{f}.jpg', pan, [cv2.IMWRITE_JPEG_QUALITY, 80])
for di in range(2): tot[di]['mir'] = sum(1 for x in MIRF if x[0] == di)
if os.environ.get('FRJ'): json.dump(dict(cols='di tag f hit mov spill false osh'.split(), rows=FRJ, segs=SEGJ), open(os.environ['FRJ'], 'w'))
for t in tot: t['iou'] = round(float(np.mean(t['iou'])), 3) if t['iou'] else None
print(json.dumps(dict(osh_links=[x[:4] for x in OSHL if x[4] == 1], osh_links_ref=[x[:4] for x in OSHL if x[4] == 0], ref=refd, dir=dd, refc=tot[0], newc=tot[1], newly_missed=newmiss, fobj=[x[:4] for x in FOBJ if x[4] == 1], evw=EVW, false2f=F2L, spill2f=S2L, falsef=[(t_, f_) for d_, t_, f_, h_, m_, k_, fl_, o_ in FRJ if d_ == 1 and fl_], s4ex={k: v[:200] for k, v in S4EX.items()})))
if LIST: open(LIST, 'w').write('\n'.join(lines) + '\n')
