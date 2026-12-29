"""t52/rescore47/dev47.py: T47 saved outputs (t47/out/eval47 pkl) scored on the dev52 windows (devset48 sets + ERR) with the exact dev52 per-frame
rules (hit, false frame, still-target frame, leak blobs). Also any frame range: dev47.py RANGE tag a b. Light (no flows)."""
import sys, glob, pickle
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t53/e51'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/seg44')
import numpy as np, cv2
import ref46 as M, ref47 as Q, clip51 as CL, eval51 as E, devset48 as DS, render44 as R4, lk51 as LK
ERR = [('ERR', 't42v_l_s217', 7435, 7490), ('ERR', 't42v_l_s217', 6455, 6500), ('ERR', 't42v_l_s218', 8740, 8768), ('ERR', 't42v_l_s218', 6250, 6290)]
K9 = np.ones((9, 9), np.uint8); K17 = np.ones((17, 17), np.uint8); OUT = f'{M.N}/t53/e47/out/eval47'
def unpack(p): return np.unpackbits(p)[:M.H * M.W].reshape(M.H, M.W).astype(bool)
FRS = {}
def frames(tag):
    if tag not in FRS:
        FR = {}
        for fn in sorted(glob.glob(f'{OUT}/{tag}_*.pkl')):
            c = pickle.load(open(fn, 'rb'))
            for f, v in c['frames'].items(): FR.setdefault(f, []).extend(unpack(p) for oi, p in v)
            for f in range(c['a'], c['b'] + 1): FR.setdefault(f, [])
        FRS[tag] = FR
    return FRS[tag]
def score(sets):
    clips = {}; Ss = {}; rows = []
    for kind, tag, a, b in sets:
        if tag not in clips: clips[tag] = M.Clip(tag); Ss[tag] = dict(np.load(f'{M.N}/t53/seg/{tag}.seg44.npz'))
        clip = clips[tag]; Z = clip.Z; FR = frames(tag)
        hits = []; falsef = []; stillf = []; ious = []; leaks = []; cov = 0
        for f in range(a, b + 1):
            if CL.clipped(tag, f): continue
            if f in FR: cov += 1
            tm = R4.mask_of(Ss[tag], f) if Z['npx'][f] > 0 else np.zeros((640, 360), bool)
            tmh = cv2.resize(tm.astype(np.uint8), (M.W, M.H), interpolation=cv2.INTER_NEAREST) > 0
            d8 = cv2.dilate(tmh.astype(np.uint8), K9) > 0; d16 = cv2.dilate(tmh.astype(np.uint8), K17) > 0
            sp = float(Z['tspeed'][f]); npx = int(Z['npx'][f]); regs = FR.get(f, [])
            for bl in LK.leak_blobs(regs, tmh): leaks.append((f, bl[0]))
            h_ = False; bi = 0.0
            for m in regs:
                ar = m.sum(); i8 = (m & d8).sum(); i16 = (m & d16).sum(); h = bool(i8 >= 0.3 * ar or i8 >= 75)
                if i16 < 0.1 * ar: falsef.append(f)
                if h and sp < 0.05 and npx >= 40 and E.still_wrong(Z, clip.T, f): stillf.append(f)
                if h and sp >= 0.05 and npx >= 40: h_ = True; bi = max(bi, Q.iou(m, tmh))
            if h_: hits.append(f)
            if h_ and npx >= 300 and sp > 0.1: ious.append(bi)
        rows.append(dict(kind=kind, tag=tag, a=a, b=b, hits=hits, falsef=sorted(set(falsef)), stillf=sorted(set(stillf)), ious=ious, leaks=leaks, cov=cov))
    return rows
def summary(rows, name):
    L = [f'== {name}']
    L.append(f"coverage: frames with T47 output {sum(r['cov'] for r in rows)} / {sum(r['b'] - r['a'] + 1 for r in rows)}")
    for kind in ('MISS', 'FOUND', 'NEG', 'CLIP', 'ERR', 'RANGE'):
        R = [r for r in rows if r['kind'] == kind]
        if not R: continue
        lf = sorted(set((r['tag'], f) for r in R for f, _ in r['leaks']))
        L.append(f"{kind}: n {len(R)} detected {sum(bool(r['hits']) for r in R)}; false-frame windows {sum(bool(r['falsef']) for r in R)}, false frames {sum(len(r['falsef']) for r in R)}; "
                 f"still frames {sum(len(r['stillf']) for r in R)}; leak windows {sum(bool(r['leaks']) for r in R)}, spill frames {len(lf)}, blob-frames {sum(len(r['leaks']) for r in R)}; hit frames {sum(len(r['hits']) for r in R)}")
    ia = [x for r in rows if r['kind'] in ('MISS', 'FOUND', 'RANGE') for x in r['ious']]
    L.append(f"IoU median (hit frames) {np.median(ia) if ia else 0:.3f} n {len(ia)}")
    return '\n'.join(L)
if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'RANGE':
        rows = score([('RANGE', sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))]); print(summary(rows, f'T47 {sys.argv[2]} {sys.argv[3]}-{sys.argv[4]}'))
        r = rows[0]; print('false', r['falsef'], 'leakf', sorted(set(f for f, _ in r['leaks'])), 'hits', len(r['hits']))
    else:
        rows = score(DS.sets() + ERR); pickle.dump(rows, open(f'{M.N}/t53/e47r/dev47.pkl', 'wb')); print(summary(rows, 'T47 on dev52 windows'))
