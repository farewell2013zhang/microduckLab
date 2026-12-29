"""t48/dev49.py VARIANT [KEY=VAL ...]: tune-only dev scoring of a ref48 switch set on the devset48 windows (cached flows).
Prints one summary: MISS / FOUND segments detected, NEG false objects + still-target frames, CLIP gate numbers."""
import sys, os, json, pickle, time, collections
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t49'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/seg44')
import numpy as np, cv2
import ref46 as M, ref47 as Q, ref48 as R8, ref49 as R9, seg49 as SG, core49 as C, eval49 as E, devset48 as DS, render44 as R4
K9 = np.ones((9, 9), np.uint8); K17 = np.ones((17, 17), np.uint8)


def main():
    name = sys.argv[1]
    C.SCACHE = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t49/cache_s'
    for kv in sys.argv[2:]:
        k, v = kv.split('='); tgt = R9.X9 if k in R9.X9 else C.CX if k in C.CX else R8.X if k in R8.X else Q.P2 if k in Q.P2 else SG.PS if k in SG.PS else M.P
        tgt[k] = type(tgt[k])(float(v)) if not isinstance(tgt[k], (list, tuple)) else eval(v)
    clips = {}; Ss = {}; rows = []; t0 = time.time(); nfr = 0
    for kind, tag, a, b in DS.sets():
        if tag not in clips: clips[tag] = M.Clip(tag); Ss[tag] = dict(np.load(f'{M.N}/seg44/seg/{tag}.seg44.npz'))
        clip = clips[tag]; Z = clip.Z
        res, B = SG.run(clip, list(range(a, b + 1)), None, log=lambda s: None, store=False); nfr += b - a + 1
        hits = []; falsef = []; stillf = []; ious = []; labelled = []
        for f in range(a, b + 1):
            tm = R4.mask_of(Ss[tag], f) if Z['npx'][f] > 0 else np.zeros((640, 360), bool)
            tmh = cv2.resize(tm.astype(np.uint8), (M.W, M.H), interpolation=cv2.INTER_NEAREST) > 0
            d8 = cv2.dilate(tmh.astype(np.uint8), K9) > 0; d16 = cv2.dilate(tmh.astype(np.uint8), K17) > 0
            sp = float(Z['tspeed'][f]); npx = int(Z['npx'][f])
            regs = [o['track'][f] for o in res.values() if f in o['track'] and o['start'] <= f <= o['end']]
            if regs: labelled.append(f)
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
                         objs=[(o['start'], o['end'], o['seeds'][:3]) for o in res.values()]))
    ms = 1000 * (time.time() - t0) / nfr
    pickle.dump(rows, open(f'/Users/samsung-pc/MicroduckLab/nav_work/nav/t49/out/dev_{name}.pkl', 'wb'))
    L = [f'== {name} {" ".join(sys.argv[2:])}  ({ms:.0f} ms/frame)']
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
    open('/Users/samsung-pc/MicroduckLab/nav_work/nav/t49/logs/dev49.txt', 'a').write('\n'.join(L) + '\n')


if __name__ == '__main__':
    main()
