"""t51/diag51.py NAME TAG A B [KEY=VAL]: frame-by-frame log of one window (frozen eval51 config + overrides): strict / vetoed bodies
(area, share inside truth dilated 4, mean Lab, dv, veto), seed vs carried frames, final region vs truth, leak blobs. -> out/diag_NAME.pkl"""
import sys, pickle, time
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t53/e51'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/seg44')
import numpy as np, cv2
import ref46 as M, ref47 as Q, ref48 as R8, ref51 as R9, seg51 as SG, core51 as C, eval51 as E, render44 as R4, lk51 as LK
name, tag, a, b = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
for kv in sys.argv[5:]:
    k, v = kv.split('='); tgt = R9.X9 if k in R9.X9 else C.CX if k in C.CX else R8.X if k in R8.X else Q.P2 if k in Q.P2 else SG.PS if k in SG.PS else M.P
    tgt[k] = type(tgt[k])(float(v))
R9.X9['LOGALL'] = 0
clip = M.Clip(tag); Z = clip.Z; S = E.truth_npz(tag) if hasattr(E, 'truth_npz') else dict(np.load(f'{M.N}/t53/seg/{tag}.seg44.npz')); t0 = time.time()
logs = []; res, B = SG.run(clip, list(range(a, b + 1)), None, log=logs.append, store=False)
print(name, f'{1000 * (time.time() - t0) / (b - a + 1):.0f} ms/frame'); print('\n'.join(l[:300] for l in logs))
K9 = np.ones((9, 9), np.uint8)
for f in range(a, b + 1):
    tmh = LK.truth_half(S, Z, f, R4); d8 = cv2.dilate(tmh.astype(np.uint8), K9) > 0; img = clip.img(f)
    sb = []
    for bb in B[f]:
        why = (bb.get('m50') or {}).get('why')
        if bb['strict'] or why:
            c = Q.mean_lab(img, bb['body'])
            sb.append(f"{'S' if bb['strict'] else 'v:' + ','.join(why)} a{bb['area']} in{(bb['body'] & d8).sum() / max(bb['area'], 1):.2f} lab{np.round(c).astype(int).tolist()} dv{np.round(bb['dv'][:2], 1).tolist()}")
    st = []
    for oi, o in res.items():
        if f in o['track']:
            m = o['track'][f]; inn = o['start'] <= f <= o['end']
            bl = LK.leak_blobs([m], tmh) if inn else []
            st.append(f"o{oi}{'seed' if f in o['seeds'] else 'carr'}{'' if inn else '(out)'} a{int(m.sum())} in{(m & d8).sum() / max(m.sum(), 1):.2f} iou{Q.iou(m, tmh):.2f} leak{[int(x[1]) for x in bl]} {o['info'].get(f, '')}")
    print(f, f"sp{Z['tspeed'][f]:.2f} yaw{Z['yawr'][f]:.0f} npx{int(tmh.sum())}", '|', '; '.join(sb), '|', '; '.join(st))
pickle.dump(dict(res={k: dict(track={f: np.packbits(m) for f, m in o['track'].items()}, start=o['start'], end=o['end'], seeds=o['seeds'], info=o['info']) for k, o in res.items()},
                 B={f: [dict((k, (np.packbits(v) if k == 'body' else v)) for k, v in bb.items()) for bb in bl] for f, bl in B.items()}), open(f'out/diag_{name}.pkl', 'wb'))
