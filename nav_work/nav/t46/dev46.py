"""t46/dev46.py TAG I0 I1 STEP NAME: run ref46 on a frame range, per-frame truth stats + panels (left original | right z map + regions)."""
import sys, time, json
import numpy as np, cv2
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t46'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/seg44')
import ref46 as M
import render44 as R4
tag, i0, i1, step, name = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
OUT = f'{M.N}/t46/dev/{name}'; import os; os.makedirs(OUT, exist_ok=True)
for kv in sys.argv[6:]:
    k, v = kv.split('='); M.P[k] = type(M.P[k])(eval(v)) if not isinstance(M.P[k], list) else eval(v)
import os
clip = M.Clip(tag, os.environ.get('POSE', 'e'))
S = dict(np.load(f'{M.N}/seg44/seg/{tag}.seg44.npz'))
Z = clip.Z
rows = []
for r in range(i0, i1 + 1, step):
    t0 = time.time(); F, best, regs, mv = M.detect(clip, r); ms = (time.time() - t0) * 1000
    tm = R4.mask_of(S, r) if Z['npx'][r] > 0 else np.zeros((640, 360), bool)
    tmh = cv2.resize(tm.astype(np.uint8), (M.W, M.H), interpolation=cv2.INTER_NEAREST) > 0
    d8 = cv2.dilate(tmh.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0; d16 = cv2.dilate(tmh.astype(np.uint8), np.ones((17, 17), np.uint8)) > 0
    rr = []
    for g in regs:
        m = g['mask']; a = m.sum(); i8 = (m & d8).sum(); i16 = (m & d16).sum()
        rr.append(dict(npx=g['npx'], area=int(a), in8=int(i8), in16=int(i16), v=g['v'], z=g['zmed'], bbox=g['bbox'],
                       hit=bool(i8 >= 0.3 * a or i8 >= 75), false=bool(i16 < 0.1 * a), fit={k: v for k, v in g['fit'].items()}))
    row = dict(r=r, t=float(clip.T[r]), npx=int(Z['npx'][r]), tsp=float(Z['tspeed'][r]), valid=bool(Z['valid'][r]), ms=ms, regs=rr)
    rows.append(row)
    print(r, f"{clip.T[r]:.2f} npx {row['npx']} sp {row['tsp']:.2f} ms {ms:.0f} regs", [(x['npx'], 'H' if x['hit'] else ('F' if x['false'] else '-'), round(x['fit']['z'], 1), round(x['fit']['g'],1), round(x['fit']['dirr'],2), round(x['fit']['agree'],2), round(x['fit']['r2'],2)) for x in rr], 'cand', [(g['npx'], round(g['fit']['z'],1), round(g['fit']['g'],1), round(g['fit']['dirr'],2), round(g['fit']['agree'],2), round(g['fit']['r2'],2)) for g in F['cand']][:6], flush=True)
    im = clip.img(r).copy(); zz = np.clip(best['z'] / 10 * 255, 0, 255).astype(np.uint8)
    zc = cv2.applyColorMap(zz, cv2.COLORMAP_JET); zc[~F['tex']] = (40, 40, 40)
    right = (0.5 * im + 0.5 * zc).astype(np.uint8)
    cs, _ = cv2.findContours(tmh.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(right, cs, -1, (0, 255, 0), 1)
    for g in F['cand']:
        cs, _ = cv2.findContours(g['mask'].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(right, cs, -1, (128, 128, 128), 1)
    for g in regs:
        cs, _ = cv2.findContours(g['mask'].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(right, cs, -1, (255, 255, 255), 1)
    pan = np.hstack([im, right]); pan = cv2.resize(pan, (720, 640), interpolation=cv2.INTER_NEAREST)
    cv2.putText(pan, f"{r} t{clip.T[r]:.2f} sp{row['tsp']:.2f} npx{row['npx']}", (5, 20), 0, 0.6, (255, 255, 255), 2)
    cv2.imwrite(f'{OUT}/{r:06d}.jpg', pan)
json.dump(rows, open(f'{OUT}/rows.json', 'w'))
