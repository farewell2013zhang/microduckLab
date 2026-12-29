"""t50/dbgfill51.py TAG F OUT [KEY=VAL]: per-zone fill diagnosis of the strict bodies on one frame (zones joined = yellow, edge band added = cyan, truth = green)"""
import sys; sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t53/e51'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/seg44')
import numpy as np, cv2, ref46 as M, ref47 as Q, ref48 as R8, ref51 as R9, core51 as C, eval51 as E, render44 as R4, lk51 as LK
tag, f, outp = sys.argv[1], int(sys.argv[2]), sys.argv[3]
for kv in sys.argv[4:]:
    k, v = kv.split('='); R9.X9[k] = type(R9.X9[k])(float(v))
C.SCACHE = None; clip = M.Clip(tag); Z = clip.Z; S = dict(np.load(f'{M.N}/t53/seg/{tag}.seg44.npz'))
F = C.build_F(clip, f, None, False); lab, edge = Q.zones(F); tmh = LK.truth_half(S, Z, f, R4); pans = []
for kind in ('regs', 'cand'):
    for g in F[kind]:
        body, info = R9.fill_body50(F, lab, edge, g['mask'], g['fit'])
        if body is None: continue
        ok, bf, ws, ex = R9.verify(F, body)
        zj = np.zeros_like(body)
        for it in info:
            if it[-1] is True: zj |= lab == it[0]
        im = cv2.resize(clip.img(f), (360, 640)); up = lambda m: cv2.resize(m.astype(np.uint8), (360, 640), interpolation=cv2.INTER_NEAREST) > 0
        im[up(zj)] = (0.5 * im[up(zj)] + [0, 128, 128]).astype(np.uint8); im[up(body & ~zj)] = (0, 255, 255)[::-1]
        im[up(g['mask'])] = (0, 0, 255)
        cs, _ = cv2.findContours(up(tmh).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(im, cs, -1, (0, 255, 0), 1)
        print(kind, 'area', int(body.sum()), 'strict', ex['strict'], ex['tests'], (ex.get('m50') or {}).get('why'), 'leaks', [b[0] for b in LK.leak_blobs([body], tmh)], 'zones', [it for it in info if it[-1] is True][:12])
        pans.append(im)
if pans: cv2.imwrite(outp, cv2.resize(np.hstack(pans), None, fx=0.6, fy=0.6))
