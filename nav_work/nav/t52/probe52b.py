"""t52/probe52b.py (V2 code: seg52b/ex52b) NAME TAG A B [KEY=VAL ...]: seg52 on one window; per-frame table (truth px, status, gain, hypothesis, IoU, leak
blobs) + for every frame the energies of the T51 strict bodies (rug-vs-box check) -> logs/p_NAME.txt, out/p_NAME.pkl"""
import sys, time, pickle
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t52')
import numpy as np, cv2
import seg52b as S2, ex52b as X
import ref46 as M, ref47 as Q, render44 as R4, lk51 as LK, clip51 as CL, eval51 as E
name, tag, a, b = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
for kv in sys.argv[5:]:
    k, v = kv.split('='); tgt = X.XP if k in X.XP else S2.PS2
    tgt[k] = type(tgt[k])(eval(v)) if not isinstance(tgt[k], str) else v
clip = M.Clip(tag); Z = clip.Z; S = dict(np.load(f'{M.N}/seg44/seg/{tag}.seg44.npz')); t0 = time.time(); logs = []
res, B, T = S2.run(clip, list(range(a, b + 1)), log=logs.append)
ms = 1000 * (time.time() - t0) / (b - a + 1)
L = [f'== {name} {tag} {a}-{b} {" ".join(sys.argv[5:])} ({ms:.0f} ms/frame)'] + logs
K9 = np.ones((9, 9), np.uint8); rows = []
for f in range(a, b + 1):
    tm = LK.truth_half(S, Z, f, R4); d8 = cv2.dilate(tm.astype(np.uint8), K9) > 0
    regs = [(oi, o['track'][f]) for oi, o in res.items() if f in o['track'] and o['start'] <= f <= o['end']]
    bl = LK.leak_blobs([m for _, m in regs], tm); clipd = CL.clipped(tag, f)
    sp = float(Z['tspeed'][f]); yr = float(Z['yawr'][f]); npx = int(tm.sum())
    iou = max([Q.iou(m, tm) for _, m in regs], default=0.0)
    stt = '; '.join(f"o{oi} {res[oi]['st'].get(f, ('?',))[0]} g{(res[oi]['st'].get(f, ('', 0))[1] or 0):.0f} {res[oi]['st'].get(f, ('', 0, ''))[2]}" for oi, _ in regs)
    moving = npx >= 40 and (sp > 0.1 or abs(yr) > 15)
    err = 'clipped(excl)' if clipd else ('FALSE' if any((m & d8).sum() < 0.1 * m.sum() for _, m in regs) else ('LEAK ' + ','.join(str(x[0]) for x in bl) if bl else ('MISS' if moving and not regs else 'ok')))
    # rug-vs-box: energies of the T51 strict bodies at this frame
    tb = ''
    if any(bb['strict'] for bb in B.get(f, [])):
        D = X.frame_data(clip, f); es = []
        for bb in B[f]:
            if not bb['strict']: continue
            e = X.energy(D, bb['body']); inn = (bb['body'] & d8).sum() / max(bb['area'], 1)
            es.append(f"T51body a{bb['area']} in{inn:.2f} gain {e['gain'] if e else float('nan'):.0f}")
        tb = ' | ' + '; '.join(es)
    xs_ = [res[oi]['st'].get(f) for oi, _ in regs]
    rows.append(dict(f=f, npx=npx, sp=sp, yr=yr, regs=[(oi, np.packbits(m)) for oi, m in regs], iou=iou, leaks=[x[0] for x in bl], err=err, st=xs_))
    xi = [x[3] for x in xs_ if x is not None and len(x) > 3 and x[3]]
    if xi: stt += ' | ' + '; '.join(f"behpx {x['behpx']:.3f} n{x['nbeh']} pre {x['pre']} prune {x['prune']}" for x in xi)
    L.append(f"{f} npx{npx} sp{sp:.2f} yaw{yr:.0f} | {err} | iou {iou:.2f} | {stt}{tb}")
ious = [r['iou'] for r in rows if r['npx'] >= 300 and r['sp'] > 0.1 and r['regs'] and not CL.clipped(tag, r['f'])]
L.append(f"SUMMARY {name}: frames {b - a + 1}, MISS {sum(r['err'] == 'MISS' for r in rows)}, FALSE {sum(r['err'] == 'FALSE' for r in rows)}, LEAK {sum(r['err'].startswith('LEAK') for r in rows)}, "
         f"labelled {sum(bool(r['regs']) for r in rows)}, IoU median {np.median(ious) if ious else 0:.3f} (n {len(ious)}), {ms:.0f} ms/frame")
open(f'logs/p_{name}.txt', 'w').write('\n'.join(L) + '\n')
pickle.dump(dict(tag=tag, a=a, b=b, rows=rows), open(f'out/p_{name}.pkl', 'wb'))
print(L[0]); print(L[-1]); [print(l) for l in logs]
