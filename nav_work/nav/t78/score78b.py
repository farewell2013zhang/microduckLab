"""t61e/score61e.py = t61d/score61d.py + the MIRROR reflection class of mir61e (counted with osh). t61d doc: t61d/score61d.py = t61c/score61b.py + the T61d own-shadow class osh (same rule as dsc61d.isown, per animal: below the animal, within 3
animal widths, horizontal motion follows the animal on >= 2 of f-3..f+3, animal moved >= 2 px; lowest class, neither false nor spill; linked
to the region hitting that animal) + draw61d panels (title above, legend below, 3x zoom of small wrong regions). Results into t61d.
Original doc: t61b/score61b.py = t61/score61.py with results / drawings into t61b (OUTD = detector chunk dir). Original: t61/score61.py = t60/score60.py with (1) separate data dir TD (root + truth; default t61 = y61 yard; t60 for the old yard) and detector dir
OUTD (default t61/out/sets/<CDIR or SET>/DET), results / drawings always into t61; (2) the refl59 rule: a false region or spill blob wholly
below an animal (its own shadow / reflection: >= 60 % of its columns inside the animal columns +-4 px, width <= 1.6x, top within 4 animal
heights) is class refl (lowest), neither false nor spill. Original: t60/score60.py SET DET TAG [TAG ...] : 3-class scorer for T60 (backyard / CDnet), detector chunks t60/out/sets/<CDIR or SET>/DET/*.pkl.
Truth: t60/truth/TAG/NNNNNN.png class maps (0 static, 1 plant / CDnet unknown+outside-ROI, 2 falling leaf, 3 plant shadow / CDnet shadow,
10+k mover k) + truth/TAG.stats.npz (per-animal px and speed). Half res (180 x 320) like the T58 scorer.
Evaluated frames: union of the case windows [i0, i0 + 1 s] (as post59, W 1.0 covers W 0.5), frames present in the chunk outputs.
Rules (fixed before any result was seen; T58 definitions with the neutral class removed first):
  neutral mask NE = classes 1-3 dilated 7x7 (same 3 px tolerance as the truth in lk51.leak_blobs); each detected region m -> ms = m & ~NE
  * neutral-only region: ms < 30 px (LEAKMIN) -> not scored (info: plant / leaf detection)
  * FALSE region: ms >= 30 and (ms & truth dilated 17x17) < 0.1 |ms|  (post53 classify on the non-neutral part)  -> false frame
  * HIT on mover k: (m & mask_k dilated 9x9) >= 0.3 |m| or >= 75 px, mask_k >= 40 full-res px  (post53 classify)
  * SPILL: blobs >= 30 px of (non-false regions' ms) & ~(truth dilated 7x7); major / minor = t58 minor58.frame_kind
  * mover segments: per animal, evaluated frames visible (>= 40 full px) and moving (speed > 0.1 m/s), gaps <= 8 frames (0.5 s) merged,
    >= 3 frames; found = a hit on that animal in the segment or <= 3 frames after it. Visits (whole fly-in..fly-out) found = any hit.
  * IoU: best hit region vs the animal mask (half res) on hit frames.
  * plant / leaf / shadow detected area (info only): detected px on each neutral class / that class's px, pooled over evaluated frames.
Writes res/sets/score60_SET_DET.json, lists res/sets/{false,spill,missed}_SET_DET.txt; DRAW=1 draws every false / spill frame into
draw/SET_DET/wrong/ and every missed segment's frames into draw/SET_DET/missed/ (original | result: magenta outline + hatch = detected,
green = truth mover, cyan = spill blob, thin blue outline + light blue tint = neutral (plant / leaf / shadow / unknown))."""
import sys, os, json, glob, pickle, collections
import numpy as np, cv2
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; DT = os.environ.get('TD', f'{N}/t61'); R = f'{DT}/root'; D = f"{N}/t78"
sys.path.insert(0, f'{N}/t58'); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, f'{N}/t70')
import minor58 as MN
SET, DET, TAGS = sys.argv[1], sys.argv[2], sys.argv[3:]
CD = os.environ.get('CDIR', SET); OUT = os.environ.get('OUTD', f'{D}/out/sets/{CD}/{DET}'); DRAW = os.environ.get('DRAW') == '1'
H, W = 320, 180; K7 = np.ones((7, 7), np.uint8); K9 = np.ones((9, 9), np.uint8); K17 = np.ones((17, 17), np.uint8); LEAKMIN = 30
RES = f'{D}/res/sets'; os.makedirs(RES, exist_ok=True)


sys.path.insert(0, f'{N}/t60')
from draw60 import unpack, half, dil, hatch
sys.path.insert(0, f'{N}/t66'); import draw61d as DR
import dsc_own as OW, mir61e as MR


def isrefl(m, tmh):
    ys = np.where(tmh.any(1))[0]; xs = np.where(tmh.any(0))[0]
    if len(ys) == 0: return False
    x0, x1, h, yb = int(xs.min()), int(xs.max()), int(ys.max()) - int(ys.min()) + 1, int(ys.max())
    yy, xx = np.where(m)
    if len(yy) == 0 or yy.min() <= yb or yy.min() - yb > 4 * h: return False
    cols = np.unique(xx); w = cols.max() - cols.min() + 1; tw = x1 - x0 + 1
    return ((cols >= x0 - 4) & (cols <= x1 + 4)).mean() >= 0.6 and w <= 1.6 * tw


F2L = []; S2L = []; FID = {}; FIDS = []; EVW = {}
def main():
    rows = dict(osh=[], osh_links=[], frames=0, refl=[], false_frames=[], false_events=0, spill=[], seg=[], visits=[], iou=[], vm_frames=0, vm_hit=0,
                neu_px=collections.Counter(), neu_det=collections.Counter(), neu_frames=0, neu_only_frames=0, per_tag={}, vmh=[])
    fails = glob.glob(f'{OUT}/*.fail')
    for tag in TAGS:
        Z = np.load(f'{R}/diag45/out/{tag}.pose45.npz'); T = Z['sim_t']; ST = np.load(f'{DT}/truth/{tag}.stats.npz')
        apx, spd = ST['apx'], ST['spd']; na = apx.shape[1]
        cases = json.load(open(f'{R}/diag45/out/{tag}.cases45.json'))['cases']
        FR = {}
        for fn in sorted(glob.glob(f'{OUT}/{tag}_*.pkl')):
            c = pickle.load(open(fn, 'rb'))
            for f, v in c['frames'].items(): FR[f] = [p for _, p in v]; FID[(tag, f)] = [o for o, _ in v]
        class LazyFR(dict):
            def __missing__(self, g): v = [unpack(p) for p in FR[g]]; self[g] = v; return v
            def __contains__(self, g): return g in FR
        FRM = LazyFR(); THc = {}
        def THY(g, tag=tag, THc=THc):
            if g not in THc:
                p = f'{DT}/truth/{tag}/{g:06d}.png'; cl_ = cv2.imread(p, cv2.IMREAD_UNCHANGED) if os.path.exists(p) else None
                THc[g] = half(cl_ >= 10) if cl_ is not None else np.zeros((H, W), bool)
            return THc[g]
        ev = set()
        for c in cases:
            i0 = c['i0']; i1 = int(np.searchsorted(T, T[i0] + 1.0 + 1e-6)); ev.update(f for f in range(i0, i1 + 1) if f in FR)
        EVW[tag] = sorted(ev)
        if os.environ.get('ALLF'): ev = set(FR)
        ev = sorted(ev); pt = dict(osh=0, frames=len(ev), refl=0, false2=0, spill2=0, false=0, spill_major=0, spill_minor=0, seg=0, seg_found=0, visits=0, visits_found=0, vm=0, vm_hit=0)
        hits = collections.defaultdict(set); falsef = []
        for f in ev:
            cl = cv2.imread(f'{DT}/truth/{tag}/{f:06d}.png', cv2.IMREAD_UNCHANGED)
            mk = [half(cl == 10 + k) for k in range(na)]; tmh = half(cl >= 10); neu = half((cl >= 1) & (cl <= 3)); NE = dil(neu, K7)
            d16 = dil(tmh, K17); d7 = dil(tmh, K7); regs = [unpack(p) for p in FR[f]]
            _ic = {}
            def IMG(tag=tag, f=f):
                if 'i' not in _ic: _ic['i'] = cv2.resize(cv2.imread(f'{R}/t53/runs/{tag}_frames/{f:06d}.jpg'), (W, H), interpolation=cv2.INTER_AREA)
                return _ic['i']
            nonfalse = np.zeros((H, W), bool); wrong = []; ownm = []; isosh = False; isfalse = False; neuonly = False; isrefl_f = False; fadj = False; false2 = False
            # T61 user rule 2026-12-26: a false region within max(16, 0.5 x animal bbox size) half px of an animal counts as spill (false2 / spill2)
            ys_, xs_ = np.nonzero(tmh); adjd = max(16.0, 0.5 * max(xs_.max() - xs_.min() + 1, ys_.max() - ys_.min() + 1)) if len(xs_) else None
            dtt = cv2.distanceTransform((~tmh).astype(np.uint8), cv2.DIST_L2, 3) if adjd is not None else None
            for ri_, m in enumerate(regs):
                ms = m & ~NE; a = m.sum()
                if ms.sum() < LEAKMIN: neuonly = neuonly or (m & neu).sum() > 0
                elif (ms & d16).sum() < 0.1 * ms.sum():
                    if isrefl(ms, tmh): isrefl_f = True; ownm.append(m)
                    elif OW.isown(ms, f, FRM, THY) or MR.ismirror(ms, IMG(), tmh):
                        isosh = True; ownm.append(m); rows['osh_links'].append((tag, int(f), [int(k) for k in range(na) if f in hits[k]]))
                    else:
                        isfalse = True; wrong.append(m); FIDS.append((tag, int(f), int(FID[(tag, f)][ri_]), int(f in set(EVW[tag]))))
                        if adjd is not None and ms.any() and dtt[ms].min() <= adjd: fadj = True
                        else: false2 = True
                    continue
                else: nonfalse |= ms
                for k in range(na):
                    if apx[f, k] >= 40:
                        i8 = (m & dil(mk[k], K9)).sum()
                        if i8 >= 0.3 * a or i8 >= 75: hits[k].add(f)
            for k in range(na):   # IoU of the best region on hit frames
                if f in hits[k]:
                    rows['iou'].append(max(((m & mk[k]).sum() / max(1, (m | mk[k]).sum())) for m in regs))
            det = np.zeros((H, W), bool)
            for m in regs: det |= m
            for c_ in (1, 2, 3):
                hc = half(cl == c_); rows['neu_px'][c_] += int(hc.sum()); rows['neu_det'][c_] += int((hc & det).sum())
            rows['neu_frames'] += int(neu.any()); rows['neu_only_frames'] += int(neuonly)
            if isfalse: falsef.append(f); pt['false'] += 1
            if isrefl_f: pt['refl'] += 1; rows['refl'].append((tag, f))
            fp = nonfalse & ~d7; blobs = []
            if fp.sum() >= LEAKMIN:
                n_, lab, st, cen = cv2.connectedComponentsWithStats(fp.astype(np.uint8), 8)
                blobs = [(int(st[i, 4]), float(cen[i, 0]), float(cen[i, 1]), lab == i) for i in range(1, n_) if st[i, 4] >= LEAKMIN]
                b0 = len(blobs); blobs = [b for b in blobs if not isrefl(b[3], tmh)]; isrefl_f = isrefl_f or len(blobs) < b0
                b1 = len(blobs); ownm += [b[3] for b in blobs if OW.isown(b[3], f, FRM, THY) or MR.ismirror(b[3], IMG(), tmh)]; blobs = [b for b in blobs if not (OW.isown(b[3], f, FRM, THY) or MR.ismirror(b[3], IMG(), tmh))]; isosh = isosh or len(blobs) < b1
                wrong += [b[3] for b in blobs]
            if isosh: pt['osh'] += 1; rows['osh'].append((tag, f))
            kind = None
            if blobs:
                img = cv2.resize(cv2.imread(f'{R}/t53/runs/{tag}_frames/{f:06d}.jpg'), (W, H), interpolation=cv2.INTER_AREA)
                kind, feats = MN.frame_kind(img, blobs, tmh); pt[f'spill_{kind}'] += 1; rows['spill'].append((tag, f, kind, [b[0] for b in blobs]))
            pt['false2'] += false2; pt['spill2'] += bool(kind) or fadj
            if false2: F2L.append((tag, int(f), int(f in set(EVW[tag]))))
            if bool(kind) or fadj: S2L.append((tag, int(f), int(f in set(EVW[tag]))))
            if os.environ.get('DRAWX') and isfalse and f not in set(EVW[tag]):
                img = cv2.imread(f'{R}/t53/runs/{tag}_frames/{f:06d}.jpg'); os.makedirs(os.environ['DRAWX'], exist_ok=True)
                cv2.imwrite(f"{os.environ['DRAWX']}/false_all_{tag}_{f:06d}.jpg", DR.panel(img, regs, tmh, [f'{DET} {tag} f{f}: false outside the case windows', 'red = false region'], [b[3] for b in blobs], neu=neu, wrong=wrong, own=ownm))
            if DRAW and (isfalse or kind or isosh):
                img = cv2.imread(f'{R}/t53/runs/{tag}_frames/{f:06d}.jpg'); os.makedirs(f'{D}/draw/{SET}_{DET}/wrong', exist_ok=True)
                lab_ = '+'.join(q for q, v in (('false', isfalse), (f'spill_{kind}', kind), ('osh', isosh)) if v)
                cv2.imwrite(f'{D}/draw/{SET}_{DET}/wrong/{lab_}_{tag}_{f:06d}.jpg',
                            DR.panel(img, regs, tmh, [f'{DET} {tag} f{f} t {T[f]:.2f}s: {lab_}', f'regions {len(regs)}'], [b[3] for b in blobs], neu=neu, wrong=wrong, own=ownm))
        # false events: false frames <= 2 frames apart
        evn = sum(1 for i, f in enumerate(falsef) if i == 0 or f - falsef[i - 1] > 2); rows['false_events'] += evn; pt['false_events'] = evn
        rows['false_frames'] += [(tag, f) for f in falsef]
        evs = set(ev)
        for k in range(na):
            vm = [f for f in ev if apx[f, k] >= 40 and spd[k, f] > 0.1]
            pt['vm'] += len(vm); pt['vm_hit'] += sum(f in hits[k] for f in vm)
            rows['vmh'] += [(tag, k, int(f), int(f in hits[k])) for f in vm]   # T67: per-frame visible-moving hit dump
            segs = []
            for f in vm:
                if segs and f - segs[-1][-1] <= 8: segs[-1].append(f)
                else: segs.append([f])
            for sg in segs:
                if len(sg) < 3: continue
                fnd = any(g in hits[k] for g in range(sg[0], sg[-1] + 4))
                rows['seg'].append(dict(tag=tag, k=k, f0=sg[0], f1=sg[-1], n=len(sg), found=bool(fnd), px=int(np.median(apx[sg, k]))))
                pt['seg'] += 1; pt['seg_found'] += int(fnd)
            vis = [f for f in ev if apx[f, k] >= 40]
            if vis:
                rows['visits'].append(dict(tag=tag, k=k, f0=vis[0], f1=vis[-1], found=bool(any(f in hits[k] for f in vis)))); pt['visits'] += 1; pt['visits_found'] += int(rows['visits'][-1]['found'])
        rows['frames'] += len(ev); rows['vm_frames'] += pt['vm']; rows['vm_hit'] += pt['vm_hit']; rows['per_tag'][tag] = pt
        print(tag, pt, flush=True)
    # missed segments: draw every frame of the segment (+3 after)
    missed = [s for s in rows['seg'] if not s['found']]
    with open(f'{RES}/missed_{SET}_{DET}.txt', 'w') as fo:
        for s in missed:
            fo.write(f"{s['tag']} animal {s['k']} frames {s['f0']}-{s['f1']} ({s['n']} visible-moving) median px {s['px']}\n")
            if DRAW:
                tag = s['tag']; FRm = {}
                for fn in sorted(glob.glob(f'{OUT}/{tag}_*.pkl')):
                    c = pickle.load(open(fn, 'rb'))
                    for f, v in c['frames'].items():
                        if s['f0'] <= f <= s['f1']: FRm[f] = [unpack(p) for _, p in v]
                od = f"{D}/draw/{SET}_{DET}/missed/{tag}_a{s['k']}_{s['f0']:06d}"; os.makedirs(od, exist_ok=True)
                for f in range(s['f0'], s['f1'] + 1):
                    cl = cv2.imread(f'{DT}/truth/{tag}/{f:06d}.png', cv2.IMREAD_UNCHANGED); img = cv2.imread(f'{R}/t53/runs/{tag}_frames/{f:06d}.jpg')
                    cv2.imwrite(f'{od}/{f:06d}.jpg', DR.panel(img, FRm.get(f, []), half(cl >= 10), [f'{DET} {tag} f{f}: MISSED animal {s["k"]}', f'px {int((cl >= 10).sum())}'], [], neu=half((cl >= 1) & (cl <= 3)), wrong=[half(cl == 10 + s['k'])]))
    with open(f'{RES}/false_{SET}_{DET}.txt', 'w') as fo:
        for t, f in rows['false_frames']: fo.write(f'{t} {f}\n')
    with open(f'{RES}/spill_{SET}_{DET}.txt', 'w') as fo:
        for t, f, k, a in rows['spill']: fo.write(f'{t} {f} {k} blobs {a}\n')
    sm = dict(osh_frames=len(rows['osh']), osh_links=rows['osh_links'], set=SET, det=DET, tags=TAGS, fails=len(fails), frames=rows['frames'], refl_frames=len(rows['refl']), false2=sum(p_['false2'] for p_ in rows['per_tag'].values()), spill2=sum(p_['spill2'] for p_ in rows['per_tag'].values()), false_frames=len(rows['false_frames']), false_events=rows['false_events'],
              spill_major=sum(1 for s in rows['spill'] if s[2] == 'major'), spill_minor=sum(1 for s in rows['spill'] if s[2] == 'minor'),
              seg=len(rows['seg']), seg_found=sum(s['found'] for s in rows['seg']), visits=len(rows['visits']), visits_found=sum(v['found'] for v in rows['visits']),
              vm_frames=rows['vm_frames'], vm_hit=rows['vm_hit'], iou_med=float(np.median(rows['iou'])) if rows['iou'] else None,
              iou_p10=float(np.percentile(rows['iou'], 10)) if rows['iou'] else None,
              neu_area={str(c): (rows['neu_det'][c] / rows['neu_px'][c] if rows['neu_px'][c] else None) for c in (1, 2, 3)},
              neu_only_frames=rows['neu_only_frames'], neu_frames=rows['neu_frames'], per_tag=rows['per_tag'], segs=rows['seg'], visit_rows=rows['visits'], vmh=rows['vmh'])
    sm['fids'] = FIDS; sm['false2f'] = F2L; sm['spill2f'] = S2L
    json.dump(sm, open(f'{RES}/score61_{SET}_{DET}.json', 'w'), indent=1, default=int)
    print('SUMMARY', {k: v for k, v in sm.items() if k not in ('per_tag', 'segs', 'visit_rows', 'tags', 'vmh')}, flush=True)


main()
