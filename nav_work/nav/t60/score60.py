"""t60/score60.py SET DET TAG [TAG ...] : 3-class scorer for T60 (backyard / CDnet), detector chunks t60/out/sets/<CDIR or SET>/DET/*.pkl.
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
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; D = os.environ.get('T60D', f'{N}/t60'); R = f'{D}/root'   # T60D: smoke tests only
sys.path.insert(0, f'{N}/t58'); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import minor58 as MN
SET, DET, TAGS = sys.argv[1], sys.argv[2], sys.argv[3:]
CD = os.environ.get('CDIR', SET); OUT = f'{D}/out/sets/{CD}/{DET}'; DRAW = os.environ.get('DRAW') == '1'
H, W = 320, 180; K7 = np.ones((7, 7), np.uint8); K9 = np.ones((9, 9), np.uint8); K17 = np.ones((17, 17), np.uint8); LEAKMIN = 30
RES = f'{D}/res/sets'; os.makedirs(RES, exist_ok=True)


from draw60 import unpack, half, dil, hatch, panel


def main():
    rows = dict(frames=0, false_frames=[], false_events=0, spill=[], seg=[], visits=[], iou=[], vm_frames=0, vm_hit=0,
                neu_px=collections.Counter(), neu_det=collections.Counter(), neu_frames=0, neu_only_frames=0, per_tag={})
    fails = glob.glob(f'{OUT}/*.fail')
    for tag in TAGS:
        Z = np.load(f'{R}/diag45/out/{tag}.pose45.npz'); T = Z['sim_t']; ST = np.load(f'{D}/truth/{tag}.stats.npz')
        apx, spd = ST['apx'], ST['spd']; na = apx.shape[1]
        cases = json.load(open(f'{R}/diag45/out/{tag}.cases45.json'))['cases']
        FR = {}
        for fn in sorted(glob.glob(f'{OUT}/{tag}_*.pkl')):
            c = pickle.load(open(fn, 'rb'))
            for f, v in c['frames'].items(): FR[f] = [p for _, p in v]
        ev = set()
        for c in cases:
            i0 = c['i0']; i1 = int(np.searchsorted(T, T[i0] + 1.0 + 1e-6)); ev.update(f for f in range(i0, i1 + 1) if f in FR)
        ev = sorted(ev); pt = dict(frames=len(ev), false=0, spill_major=0, spill_minor=0, seg=0, seg_found=0, visits=0, visits_found=0, vm=0, vm_hit=0)
        hits = collections.defaultdict(set); falsef = []
        for f in ev:
            cl = cv2.imread(f'{D}/truth/{tag}/{f:06d}.png', cv2.IMREAD_UNCHANGED)
            mk = [half(cl == 10 + k) for k in range(na)]; tmh = half(cl >= 10); neu = half((cl >= 1) & (cl <= 3)); NE = dil(neu, K7)
            d16 = dil(tmh, K17); d7 = dil(tmh, K7); regs = [unpack(p) for p in FR[f]]
            nonfalse = np.zeros((H, W), bool); isfalse = False; neuonly = False
            for m in regs:
                ms = m & ~NE; a = m.sum()
                if ms.sum() < LEAKMIN: neuonly = neuonly or (m & neu).sum() > 0
                elif (ms & d16).sum() < 0.1 * ms.sum(): isfalse = True; continue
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
            fp = nonfalse & ~d7; blobs = []
            if fp.sum() >= LEAKMIN:
                n_, lab, st, cen = cv2.connectedComponentsWithStats(fp.astype(np.uint8), 8)
                blobs = [(int(st[i, 4]), float(cen[i, 0]), float(cen[i, 1]), lab == i) for i in range(1, n_) if st[i, 4] >= LEAKMIN]
            kind = None
            if blobs:
                img = cv2.resize(cv2.imread(f'{R}/t53/runs/{tag}_frames/{f:06d}.jpg'), (W, H), interpolation=cv2.INTER_AREA)
                kind, feats = MN.frame_kind(img, blobs, tmh); pt[f'spill_{kind}'] += 1; rows['spill'].append((tag, f, kind, [b[0] for b in blobs]))
            if DRAW and (isfalse or kind):
                img = cv2.imread(f'{R}/t53/runs/{tag}_frames/{f:06d}.jpg'); os.makedirs(f'{D}/draw/{SET}_{DET}/wrong', exist_ok=True)
                lab_ = ('false' if isfalse else '') + (f'spill_{kind}' if kind else '')
                cv2.imwrite(f'{D}/draw/{SET}_{DET}/wrong/{lab_}_{tag}_{f:06d}.jpg',
                            panel(img, regs, tmh, neu, [b[3] for b in blobs], [f'{tag} f{f} t {T[f]:.2f}s', f'{DET}: {lab_}', f'regions {len(regs)}']))
        # false events: false frames <= 2 frames apart
        evn = sum(1 for i, f in enumerate(falsef) if i == 0 or f - falsef[i - 1] > 2); rows['false_events'] += evn; pt['false_events'] = evn
        rows['false_frames'] += [(tag, f) for f in falsef]
        evs = set(ev)
        for k in range(na):
            vm = [f for f in ev if apx[f, k] >= 40 and spd[k, f] > 0.1]
            pt['vm'] += len(vm); pt['vm_hit'] += sum(f in hits[k] for f in vm)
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
                    cl = cv2.imread(f'{D}/truth/{tag}/{f:06d}.png', cv2.IMREAD_UNCHANGED); img = cv2.imread(f'{R}/t53/runs/{tag}_frames/{f:06d}.jpg')
                    cv2.imwrite(f'{od}/{f:06d}.jpg', panel(img, FRm.get(f, []), half(cl >= 10), half((cl >= 1) & (cl <= 3)), [], [f'{tag} f{f}', f'{DET}: MISSED animal {s["k"]}', f'px {int((cl >= 10).sum())}']))
    with open(f'{RES}/false_{SET}_{DET}.txt', 'w') as fo:
        for t, f in rows['false_frames']: fo.write(f'{t} {f}\n')
    with open(f'{RES}/spill_{SET}_{DET}.txt', 'w') as fo:
        for t, f, k, a in rows['spill']: fo.write(f'{t} {f} {k} blobs {a}\n')
    sm = dict(set=SET, det=DET, tags=TAGS, fails=len(fails), frames=rows['frames'], false_frames=len(rows['false_frames']), false_events=rows['false_events'],
              spill_major=sum(1 for s in rows['spill'] if s[2] == 'major'), spill_minor=sum(1 for s in rows['spill'] if s[2] == 'minor'),
              seg=len(rows['seg']), seg_found=sum(s['found'] for s in rows['seg']), visits=len(rows['visits']), visits_found=sum(v['found'] for v in rows['visits']),
              vm_frames=rows['vm_frames'], vm_hit=rows['vm_hit'], iou_med=float(np.median(rows['iou'])) if rows['iou'] else None,
              iou_p10=float(np.percentile(rows['iou'], 10)) if rows['iou'] else None,
              neu_area={str(c): (rows['neu_det'][c] / rows['neu_px'][c] if rows['neu_px'][c] else None) for c in (1, 2, 3)},
              neu_only_frames=rows['neu_only_frames'], neu_frames=rows['neu_frames'], per_tag=rows['per_tag'], segs=rows['seg'], visit_rows=rows['visits'])
    json.dump(sm, open(f'{RES}/score60_{SET}_{DET}.json', 'w'), indent=1, default=int)
    print('SUMMARY', {k: v for k, v in sm.items() if k not in ('per_tag', 'segs', 'visit_rows', 'tags')}, flush=True)


main()
