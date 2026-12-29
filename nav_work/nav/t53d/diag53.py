"""t53c/diag53.py TAG f1 f2 ...: contradiction maps + T51 body tests on single frames -> draw/diag_TAG_f.jpg, logs/diag53.txt (append)"""
import sys, time
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t53d'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t53/e51'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/seg44')
import numpy as np, cv2
import eval51 as E, ref46 as M, ref51 as R9, core51 as C, con53 as K, render44 as R4, lk51 as LK
D = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t53d'
tag = sys.argv[1]; clip = M.Clip(tag); S = dict(np.load(f'{M.N}/t53/seg/{tag}.seg44.npz')); C.SCACHE = None
lg = open(f'{D}/logs/diag53.txt', 'a')
for f in map(int, sys.argv[2:]):
    t0 = time.time(); F = C.build_F(clip, f, None, False); t1 = time.time(); CM = K.maps(clip, F); t2 = time.time()
    bl, lab, edge = R9.frame_bodies(F)
    tmh = LK.truth_half(S, clip.Z, f, R4)
    im = cv2.resize(clip.img(f), (360, 640)); a = im.copy(); b = im.copy() // 2
    rho = K.to_img(CM, 'rho', np.nan); v = np.clip(np.log(np.maximum(rho, 0.03) / 0.03) / np.log(K.CP['RHOMAX'] / 0.03) * 255, 0, 255)
    cm = cv2.applyColorMap(np.nan_to_num(v).astype(np.uint8), cv2.COLORMAP_JET); cm[~np.isfinite(rho)] = 0
    b = cv2.resize(cm, (360, 640), interpolation=cv2.INTER_NEAREST)
    c = (im * 0.5).astype(np.uint8); con = K.to_img(CM, 'con') > 0; cons = K.to_img(CM, 'cons') > 0
    up = lambda m: cv2.resize(m.astype(np.uint8), (360, 640), interpolation=cv2.INTER_NEAREST) > 0
    c[up(cons)] = (0, 160, 0); c[up(con)] = (255, 0, 255)
    cs, _ = cv2.findContours(up(tmh).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(c, cs, -1, (255, 255, 0), 1)
    L = [f'{tag} {f}: F {t1 - t0:.2f}s maps {t2 - t1:.2f}s textured {len(CM["xs"])} con {int(CM["con"].sum())} cons {int(CM["cons"].sum())} glitch {int(CM["glitch"].sum())} truth px {int(tmh.sum())}']
    for i, bb in enumerate(bl):
        mv, info = K.body_test(F, CM, bb['body'])
        ins = (bb['body'] & tmh).sum() / max(bb['body'].sum(), 1)
        L.append(f'  body {i} strict {int(bb["strict"])} area {bb["area"]} in-truth {ins:.2f} -> {"MOVING" if mv else "bg"} {info}')
        if bb['strict']:
            cs, _ = cv2.findContours(up(bb['body']).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(a, cs, -1, (255, 0, 255) if mv else (255, 255, 255), 3)
    pan = np.hstack([a, b, c]); cv2.putText(pan, f'{tag[-4:]} {f}: strict bodies (magenta=contradiction, white=bg) | gain rho | magenta con, green consistent, cyan truth', (5, 20), 0, 0.42, (255, 255, 255), 1)
    cv2.imwrite(f'{D}/draw/diag_{tag[-4:]}_{f}.jpg', pan)
    print('\n'.join(L)); lg.write('\n'.join(L) + '\n'); lg.flush()
