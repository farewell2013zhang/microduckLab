"""t49/drawdev49.py NAME tag a b [KEY=VAL ...]: rerun seg49 on one dev window (cached flows) and draw original | result (red = detection,
green = truth outline) for every 2nd frame -> draw/dev/NAME_f*.png (a strip of up to 6 frames); prints objects and per-frame body tests."""
import sys
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t49'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/seg44')
import os, numpy as np, cv2
import ref46 as M, ref47 as Q, ref48 as R8, ref49 as R9, seg49 as SG, core49 as C, eval49 as E, render44 as R4
name, tag, a, b = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
C.SCACHE = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t49/cache_s'
for kv in sys.argv[5:]:
    k, v = kv.split('='); tgt = R9.X9 if k in R9.X9 else C.CX if k in C.CX else R8.X if k in R8.X else Q.P2 if k in Q.P2 else SG.PS if k in SG.PS else M.P
    tgt[k] = type(tgt[k])(float(v))
clip = M.Clip(tag); Z = clip.Z; S = dict(np.load(f'{M.N}/seg44/seg/{tag}.seg44.npz'))
res, B = SG.run(clip, list(range(a, b + 1)), None, log=print, store=False)
for oi, o in res.items(): print('obj', oi, 'seg', o['start'], o['end'], 'seeds', o['seeds'], 'areas', [int(o['track'][f].sum()) for f in sorted(o['track'])][:12])
pans = []
for f in range(a, b + 1):
    tm = R4.mask_of(S, f) if Z['npx'][f] > 0 else np.zeros((640, 360), bool)
    tmh = cv2.resize(tm.astype(np.uint8), (M.W, M.H), interpolation=cv2.INTER_NEAREST) > 0
    print(f, f"sp {Z['tspeed'][f]:.2f} npx {Z['npx'][f]}", 'bodies', [(x['area'], int(Q.iou(x['body'], tmh) * 100), 'S' if x['strict'] else ''.join(k[0] for k, v in x['tests'].items() if v is False)) for x in B[f]][:5])
    if (f - a) % 2: continue
    im = clip.img(f); im = cv2.resize(im, (M.W, M.H)) if im.shape[0] != M.H else im.copy(); rt = im.copy()
    for o in res.values():
        if f in o['track'] and o['start'] <= f <= o['end']: rt[o['track'][f]] = (0.5 * rt[o['track'][f]] + (0, 0, 127)).astype(np.uint8)
    cs, _ = cv2.findContours(tmh.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(rt, cs, -1, (0, 255, 0), 1)
    p = np.hstack([im, np.full((M.H, 2, 3), 255, np.uint8), rt]); cv2.putText(p, f'{f} sp{Z["tspeed"][f]:.2f}', (4, 14), 0, 0.4, (255, 255, 255), 1)
    pans.append(p)
for i in range(0, len(pans), 6):
    fn = f'/Users/samsung-pc/MicroduckLab/nav_work/nav/t49/draw/dev/{name}_{i // 6}.png'
    row = pans[i:i + 6]; row += [np.zeros_like(row[0])] * ((6 if len(row) > 3 else 3) - len(row))
    cv2.imwrite(fn, np.vstack([np.hstack(row[:3]), np.hstack(row[3:6])]) if len(row) > 3 else np.hstack(row)); print('PNG', fn)
