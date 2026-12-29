"""t59/drawset59.py = t58/drawset.py with the T59 setup (sc59) and the FULL tag in file names. Original: t53d/drawset.py: drawall53 logic for any chunk dir + tag list (scored frames as post51: case windows 0.5 / 1.0 s, pok, not camera-inside-box);
false / spill / miss frames drawn original | result (magenta outline + hatch = detected, green truth, cyan false-pixel blob)."""
import sys, os, glob, pickle
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t58'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t53/e51'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/seg44')
import numpy as np, cv2
import sc59
import ref46 as M, clip51 as CL, eval53 as E, render44 as R4, lk51 as LK
import truth59 as TR
import minor58 as MN
K9 = np.ones((9, 9), np.uint8); K17 = np.ones((17, 17), np.uint8)
def unpack(p): return np.unpackbits(p)[:M.H * M.W].reshape(M.H, M.W).astype(bool)
def frames(cdir, tag):
    FR = {}
    for fn in sorted(glob.glob(f'{cdir}/{tag}_*.pkl')):
        c = pickle.load(open(fn, 'rb'))
        for f in range(c['a'], c['b'] + 1): FR.setdefault(f, [])
        for f, v in c['frames'].items(): FR[f] = [unpack(p) for oi, p in v]
    return FR
def draw(cdir, tags, od, lst, label, nodraw=False):
    os.makedirs(od, exist_ok=True); L = []; cnt = dict(false=0, spill=0, miss=0, spill_major=0, spill_minor=0)
    for tag in tags:
        clip = M.Clip(tag); Z = clip.Z; T = clip.T; S = TR.seg(tag); FR = frames(cdir, tag); ev = set()
        for c in E.cases_of(tag):
            for W in (0.5, 1.0):
                i0, i1 = E.windows(tag, T, c, W); ev.update(f for f in range(i0, i1 + 1) if f in FR and S['pok'][f] and not CL.clipped(tag, f))
        for f in sorted(ev):
            tmh = LK.truth_half(S, Z, f, R4); d8 = cv2.dilate(tmh.astype(np.uint8), K9) > 0; d16 = cv2.dilate(tmh.astype(np.uint8), K17) > 0
            sp = float(Z['tspeed'][f]); npx = int(Z['npx'][f]); regs = FR[f]; bl = LK.leak_blobs(regs, tmh); hit = False; fl = False
            for m in regs:
                ar = m.sum(); i8 = (m & d8).sum(); i16 = (m & d16).sum()
                if i16 < 0.1 * ar: fl = True
                elif (i8 >= 0.3 * ar or i8 >= 75) and npx >= 40 and sp >= 0.05: hit = True
            miss = npx >= 300 and sp > 0.1 and not hit
            kinds = [k for k, v in (('false', fl), ('spill', bool(bl)), ('miss', miss)) if v]
            if not kinds: continue
            for k in kinds: cnt[k] += 1
            kd, fs = MN.frame_kind(clip.img(f), bl, tmh) if bl else (None, [])
            if kd: cnt['spill_' + kd] += 1
            st = '+'.join(kinds).upper() + (f" blobs {[b[0] for b in bl]}" if bl else '') + (f" {kd.upper()} {[(x['width'], x['near'], x['dE']) for x in fs]}" if kd else '')
            if nodraw: L.append(f'{tag} {f} {st}'); continue
            pan = LK.draw_panel(clip.img(f), regs, tmh, [f'{label} {tag[-22:]} f{f} t{T[f]:.2f}', st[:42], f'speed {sp:.2f} truth {npx}px'], bl)
            p = f"{od}/{kinds[0]}{'_' + kd if kd and kinds[0] == 'spill' else ''}_{tag}_{f}.jpg"; cv2.imwrite(p, pan, [cv2.IMWRITE_JPEG_QUALITY, 80]); L.append(f'{p} {st}')
    open(lst, 'w').write(f'# {label} counts {cnt}\n' + '\n'.join(L) + '\n'); print(label, 'wrong frames', cnt, lst)
    return cnt
