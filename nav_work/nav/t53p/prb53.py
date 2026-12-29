"""t53p/prb53.py (t53d copy + T53n/T53p eval-chunk sources). t53c/prb53.py: score any detector output on a frame range with the post51 per-frame rules (false = outline < 10 % on truth+8 px,
hit = >= 30 % / 75 px on truth+4 px, spill blob = lk51.leak_blobs >= 30 px outside truth+3 px). Sources: e47 / e51 eval chunk pkls
(t53/e47/out/eval47, t53/e51/out/eval51), t53c eval chunks (out/eval53) or a probe pkl (out/probe_NAME.pkl).
usage: prb53.py SRC TAG A B [draw]  -> summary line; per-frame lines to logs/prb_SRC_TAG_A_B.txt; draw: wrong frames -> draw/"""
import sys, glob, pickle, os
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t53/e51'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/seg44')
import numpy as np, cv2
import ref46 as M, ref47 as Q, clip51 as CL, eval51 as E, render44 as R4, lk51 as LK
D = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t53p'
K9 = np.ones((9, 9), np.uint8); K17 = np.ones((17, 17), np.uint8)
def unpack(p): return np.unpackbits(p)[:M.H * M.W].reshape(M.H, M.W).astype(bool)
DIRS = dict(e47=f'{M.N}/t53/e47/out/eval47', e51=f'{M.N}/t53/e51/out/eval51', e53=f'{D}/out/eval53', ntune=f'{M.N}/t53d/out/sets/tune/T53n', nseen=f'{M.N}/t53d/out/sets/seen233/T53n', ptune=f'{D}/out/sets/tune/T53p')   # t53p: T53n eval chunks (read-only)
def frames(src, tag):
    FR = {}
    if src in DIRS:
        for fn in sorted(glob.glob(f'{DIRS[src]}/{tag}_*.pkl')):
            c = pickle.load(open(fn, 'rb'))
            for f in range(c['a'], c['b'] + 1): FR.setdefault(f, [])
            for f, v in c['frames'].items(): FR[f] = [unpack(p) for oi, p in v]
    else:
        P = pickle.load(open(f'{D}/out/probe_{src}.pkl', 'rb'))
        for f in range(P['a'], P['b'] + 1): FR[f] = []
        for o in P['res'].values():
            for f, p in o['track'].items():
                if o['start'] <= f <= o['end']: FR[f].append(unpack(p))
    return FR
def score(src, tag, a, b, draw=False, clip=None):
    clip = clip or M.Clip(tag); Z = clip.Z; S = dict(np.load(f'{M.N}/t53/seg/{tag}.seg44.npz')); FR = frames(src, tag)
    L = []; nmov = 0; nfound = 0; falsef = []; spillf = []; nblob = 0; ious = []; cov = 0; misses = []; spinf = [0, 0]; wrong = []
    for f in range(a, b + 1):
        if CL.clipped(tag, f) or f not in FR: continue
        cov += 1
        tmh = LK.truth_half(S, Z, f, R4); d8 = cv2.dilate(tmh.astype(np.uint8), K9) > 0; d16 = cv2.dilate(tmh.astype(np.uint8), K17) > 0
        sp = float(Z['tspeed'][f]); npx = int(Z['npx'][f]); regs = FR[f]
        bl = LK.leak_blobs(regs, tmh); hit = False; fl = False; bi = 0.0
        for m in regs:
            ar = m.sum(); i8 = (m & d8).sum(); i16 = (m & d16).sum()
            if i16 < 0.1 * ar: fl = True
            elif (i8 >= 0.3 * ar or i8 >= 75) and npx >= 40: hit = True; bi = max(bi, Q.iou(m, tmh))
        mov = npx >= 40 and sp > 0.1; spin = npx >= 40 and E.spin_only(Z, f)
        if fl and E.still_wrong(Z, clip.T, f) is False and npx >= 40 and False: pass
        st = []
        if mov: nmov += 1; nfound += hit; (None if hit else misses.append(f)); st.append('MOV')
        if spin: spinf[1] += 1; spinf[0] += hit; st.append('SPIN')
        if hit and mov: ious.append(bi)
        if fl: falsef.append(f); st.append('FALSE')
        if bl: spillf.append(f); nblob += len(bl); st.append('SPILL ' + ','.join(str(x[0]) for x in bl))
        if mov and not hit: st.append('MISS')
        if fl or bl or (mov and not hit): wrong.append((f, regs, tmh, bl, ' '.join(st)))
        L.append(f"{f} sp {sp:.2f} yaw {Z['yawr'][f]:.0f} npx {npx} det {sum(int(m.sum()) for m in regs)} hit {int(hit)} iou {bi:.2f} {' '.join(st)}")
    s = (f"{src} {tag} {a}-{b}: cov {cov} moving {nmov} found {nfound} ({100 * nfound / max(nmov, 1):.0f} %) spin {spinf[0]}/{spinf[1]} "
         f"FALSE frames {len(falsef)} {falsef[:12]} SPILL frames {len(spillf)} blobs {nblob} {spillf[:12]} IoU med {np.median(ious) if ious else 0:.3f} misses {misses[:20]}")
    open(f'{D}/logs/prb_{src}_{tag[-4:]}_{a}_{b}.txt', 'w').write(s + '\n' + '\n'.join(L) + '\n')
    paths = []
    if draw:
        os.makedirs(f'{D}/draw', exist_ok=True)
        for f, regs, tmh, bl, st in wrong:
            pan = LK.draw_panel(clip.img(f), regs, tmh, [f'{src} {tag[-4:]} f{f}', st[:40]], bl)
            p = f'{D}/draw/{src}_{tag[-4:]}_{f}.jpg'; cv2.imwrite(p, pan); paths.append(p)
    return s, paths
if __name__ == '__main__':
    s, p = score(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), len(sys.argv) > 5)
    print(s)
    if p: print('drawn', len(p), p[0], '...')
