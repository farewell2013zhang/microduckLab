"""t53c/drawall53.py [SRC]: draw EVERY wrong scored frame (false / spill / miss) of the eval chunks (default e53 = out/eval53) as
original | result (magenta outline + hatch = detected, green truth, cyan false-pixel blob) -> draw/wrong_SRC/KIND_TAG_f.jpg; list in
res/wrong_SRC.txt. Scored frames as post51: case windows 0.5 / 1.0 s, pok, not camera-inside-box."""
import sys, os
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t53c'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t53/e51'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/seg44')
import numpy as np, cv2
import ref46 as M, ref47 as Q, clip51 as CL, eval51 as E, render44 as R4, lk51 as LK, prb53 as PR
src = sys.argv[1] if len(sys.argv) > 1 else 'e53'; NODRAW = len(sys.argv) > 2 and sys.argv[2] == 'count'; D = PR.D; od = f'{D}/draw/wrong_{src}'; os.makedirs(od, exist_ok=True)
L = []; cnt = dict(false=0, spill=0, miss=0); per = {}
for tag in E.TAGS:
    clip = M.Clip(tag); Z = clip.Z; T = clip.T; S = dict(np.load(f'{M.N}/t53/seg/{tag}.seg44.npz')); FR = PR.frames(src, tag)
    ev = set()
    for c in E.cases_of(tag):
        for W in (0.5, 1.0):
            i0, i1 = E.windows(tag, T, c, W); ev.update(f for f in range(i0, i1 + 1) if f in FR and S['pok'][f] and not CL.clipped(tag, f))
    for f in sorted(ev):
        tmh = LK.truth_half(S, Z, f, R4); d8 = cv2.dilate(tmh.astype(np.uint8), PR.K9) > 0; d16 = cv2.dilate(tmh.astype(np.uint8), PR.K17) > 0
        sp = float(Z['tspeed'][f]); npx = int(Z['npx'][f]); regs = FR[f]; bl = LK.leak_blobs(regs, tmh); hit = False; fl = False
        for m in regs:
            ar = m.sum(); i8 = (m & d8).sum(); i16 = (m & d16).sum()
            if i16 < 0.1 * ar: fl = True
            elif (i8 >= 0.3 * ar or i8 >= 75) and npx >= 40 and sp >= 0.05: hit = True
        miss = npx >= 300 and sp > 0.1 and not hit
        kinds = [k for k, v in (('false', fl), ('spill', bool(bl)), ('miss', miss)) if v]
        if not kinds: continue
        for k in kinds: cnt[k] += 1; per.setdefault((tag, k), 0); per[(tag, k)] += 1
        if NODRAW: L.append(f'{tag} {f} {kinds}'); continue
        st = '+'.join(kinds).upper() + (f" blobs {[b[0] for b in bl]}" if bl else '')
        pan = LK.draw_panel(clip.img(f), regs, tmh, [f'{src} {tag[-4:]} f{f} t{T[f]:.2f}', st[:42], f'speed {sp:.2f} truth {npx}px'], bl)
        p = f"{od}/{kinds[0]}_{tag[-4:]}_{f}.jpg"; cv2.imwrite(p, pan, [cv2.IMWRITE_JPEG_QUALITY, 80]); L.append(f'{p} {st}')
open(f'{D}/res/wrong_{src}' + ('_count' if NODRAW else '') + '.txt', 'w').write('\n'.join(L) + '\n')
print('drawn' if not NODRAW else 'counted', len(L), cnt, {f'{t[-4:]}:{k}': v for (t, k), v in sorted(per.items())}, f'list {D}/res/wrong_{src}.txt')
