"""t52/dev52.py (copy of t51/dev51.py, seg52 instead of seg51) VARIANT [KEY=VAL ...]: tune-only dev scoring of a ref48 switch set on the devset48 windows (cached flows).
Prints one summary: MISS / FOUND segments detected, NEG false objects + still-target frames, CLIP gate numbers."""
import sys, os, json, pickle, time, collections
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t52'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t51'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/seg44')
import numpy as np, cv2
import seg52b as S2, ex52b as X, clip51 as CL, ref46 as M, ref47 as Q, ref48 as R8, ref51 as R9, seg51 as SG, core51 as C, eval51 as E, devset48 as DS, render44 as R4, lk51 as LK
ERR = [('ERR', 't42v_l_s217', 7435, 7490), ('ERR', 't42v_l_s217', 6455, 6500), ('ERR', 't42v_l_s218', 8740, 8768), ('ERR', 't42v_l_s218', 6250, 6290)]   # t50: T49 tune error windows
K9 = np.ones((9, 9), np.uint8); K17 = np.ones((17, 17), np.uint8)


def main():
    name = sys.argv[1]
    C.SCACHE = None
    for kv in sys.argv[2:]:
        k, v = kv.split('=')
        if k in X.XP or k in S2.PS2:
            tgt = X.XP if k in X.XP else S2.PS2; tgt[k] = type(tgt[k])(eval(v)) if not isinstance(tgt[k], str) else v; continue
        tgt = R9.X9 if k in R9.X9 else C.CX if k in C.CX else R8.X if k in R8.X else Q.P2 if k in Q.P2 else SG.PS if k in SG.PS else M.P
        tgt[k] = type(tgt[k])(float(v)) if not isinstance(tgt[k], (list, tuple)) else eval(v)
    clips = {}; Ss = {}; rows = []; t0 = time.time(); nfr = 0
    bodies = []
    for kind, tag, a, b in DS.sets() + ERR:
        if tag not in clips: clips[tag] = M.Clip(tag); Ss[tag] = dict(np.load(f'{M.N}/seg44/seg/{tag}.seg44.npz'))
        clip = clips[tag]; Z = clip.Z
        res, B, _T = S2.run(clip, list(range(a, b + 1)), log=lambda s: None); nfr += b - a + 1
        hits = []; falsef = []; stillf = []; ious = []; labelled = []; leaks = []
        for f in range(a, b + 1):
            if CL.clipped(tag, f): continue   # t51: renderer near-plane clipping = invalid twin image, excluded
            tm = R4.mask_of(Ss[tag], f) if Z['npx'][f] > 0 else np.zeros((640, 360), bool)
            tmh = cv2.resize(tm.astype(np.uint8), (M.W, M.H), interpolation=cv2.INTER_NEAREST) > 0
            d8 = cv2.dilate(tmh.astype(np.uint8), K9) > 0; d16 = cv2.dilate(tmh.astype(np.uint8), K17) > 0
            sp = float(Z['tspeed'][f]); npx = int(Z['npx'][f])
            regs = [o['track'][f] for o in res.values() if f in o['track'] and o['start'] <= f <= o['end']]
            if regs: labelled.append(f)
            for bl in LK.leak_blobs(regs, tmh): leaks.append((f, bl[0], int(bl[1]), int(bl[2])))
            for bb_ in B[f]:
                if bb_['strict'] or (bb_.get('m50') and bb_['m50'].get('why')):
                    bb = bb_['body']; bodies.append(dict(kind=kind, tag=tag, f=f, area=bb_['area'], z=bb_['z'], dv=bb_['dv'], tests=bb_['tests'], m50=bb_.get('m50'),
                                                       ov=float((bb & d8).sum() / max(bb.sum(), 1)), sp=sp, npx=npx, still_wrong=bool(sp < 0.05 and E.still_wrong(Z, clip.T, f))))
            h_ = False; bi = 0.0
            for m in regs:
                ar = m.sum(); i8 = (m & d8).sum(); i16 = (m & d16).sum(); h = bool(i8 >= 0.3 * ar or i8 >= 75)
                if i16 < 0.1 * ar: falsef.append(f)
                if h and sp < 0.05 and npx >= 40 and E.still_wrong(Z, clip.T, f): stillf.append(f)
                if h and sp >= 0.05 and npx >= 40: h_ = True; bi = max(bi, Q.iou(m, tmh))
            if h_: hits.append(f)
            if h_ and npx >= 300 and sp > 0.1: ious.append(bi)
        nobj = len(set((tuple(sorted(o['track']))[0]) for o in res.values()))
        rows.append(dict(kind=kind, tag=tag, a=a, b=b, hits=hits, falsef=sorted(set(falsef)), stillf=sorted(set(stillf)), ious=ious, lab=labelled,
                         objs=[(o['start'], o['end'], o['seeds'][:3]) for o in res.values()], st={oi: o.get('st') for oi, o in res.items()}, leaks=leaks))
    ms = 1000 * (time.time() - t0) / nfr
    pickle.dump(bodies, open(f'/Users/samsung-pc/MicroduckLab/nav_work/nav/t52/out/devb_{name}.pkl', 'wb'))
    pickle.dump(rows, open(f'/Users/samsung-pc/MicroduckLab/nav_work/nav/t52/out/dev_{name}.pkl', 'wb'))
    L = [f'== {name} {" ".join(sys.argv[2:])}  ({ms:.0f} ms/frame)']
    for kind in ('MISS', 'FOUND', 'NEG', 'CLIP', 'ERR'):
        R = [r for r in rows if r['kind'] == kind]
        L.append(f"LEAK {kind}: windows with leak blobs {sum(bool(r['leaks']) for r in R)}/{len(R)}, blob-frames {sum(len(r['leaks']) for r in R)}: " + str([(r['tag'][-4:], r['a'], r['leaks'][:2]) for r in R if r['leaks']][:6]))
    for r in [r for r in rows if r['kind'] == 'ERR']:
        L.append(f"ERR {r['tag'][-4:]} {r['a']}-{r['b']}: objs {r['objs']} hits {len(r['hits'])} false {r['falsef'][:4]} still {r['stillf'][:4]}")
    for kind in ('MISS', 'FOUND'):
        R = [r for r in rows if r['kind'] == kind]
        L.append(f"{kind}: detected {sum(bool(r['hits']) for r in R)}/{len(R)}; false-frame windows {sum(bool(r['falsef']) for r in R)}; still-target frames {sum(len(r['stillf']) for r in R)}")
    R = [r for r in rows if r['kind'] == 'NEG']
    L.append(f"NEG: windows with false frames {sum(bool(r['falsef']) for r in R)}/{len(R)}; still-target frames {sum(len(r['stillf']) for r in R)}; bad: " +
             str([(r['tag'][-4:], r['a'], r['falsef'][:3], r['stillf'][:3]) for r in R if r['falsef'] or r['stillf']][:8]))
    for r in [r for r in rows if r['kind'] == 'CLIP']:
        L.append(f"CLIP {r['a']}-{r['b']}: labelled {r['lab'][:1]}..{r['lab'][-1:]} n{len(r['lab'])} hits {len(r['hits'])} false {r['falsef'][:5]} still {r['stillf'][:5]} iou_med {np.median(r['ious']) if r['ious'] else 0:.3f}")
    ia = [x for r in rows if r['kind'] in ('MISS', 'FOUND') for x in r['ious']]
    L.append(f"IoU median (MISS+FOUND hit frames) {np.median(ia) if ia else 0:.3f} n {len(ia)}")
    print('\n'.join(L), flush=True)
    open('/Users/samsung-pc/MicroduckLab/nav_work/nav/t52/logs/dev52.txt', 'a').write('\n'.join(L) + '\n')


if __name__ == '__main__':
    main()
