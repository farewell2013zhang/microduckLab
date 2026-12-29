"""t50/probe51.py NAME TAG A B [KEY=VAL ...]: run the detector (eval51.FROZEN + overrides) on one window, print leak/false summary, pickle res+B."""
import sys, pickle, time
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t53/e51'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/seg44')
import numpy as np, cv2
import ref46 as M, ref47 as Q, ref48 as R8, ref51 as R9, seg51 as SG, core51 as C, eval51 as E, render44 as R4, lk51 as LK
name, tag, a, b = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
for kv in sys.argv[5:]:
    k, v = kv.split('='); tgt = R9.X9 if k in R9.X9 else C.CX if k in C.CX else R8.X if k in R8.X else Q.P2 if k in Q.P2 else SG.PS if k in SG.PS else M.P
    tgt[k] = type(tgt[k])(float(v))
C.SCACHE = None
clip = M.Clip(tag); Z = clip.Z; S = dict(np.load(f'{M.N}/t53/seg/{tag}.seg44.npz')); t0 = time.time()
logs = []; res, B = SG.run(clip, list(range(a, b + 1)), None, log=logs.append, store=False)
print(name, f'{1000 * (time.time() - t0) / (b - a + 1):.0f} ms/frame'); print('\n'.join(logs))
out = dict(res={k: dict(track={f: np.packbits(m) for f, m in o['track'].items()}, start=o['start'], end=o['end'], seeds=o['seeds']) for k, o in res.items()},
           B={f: [dict((k, (np.packbits(v) if k == 'body' else v)) for k, v in bb.items()) for bb in bl] for f, bl in B.items()})
pickle.dump(out, open(f'/Users/samsung-pc/MicroduckLab/nav_work/nav/t53/e51/out/probe_{name}.pkl', 'wb'))
for f in range(a, b + 1):
    regs = [o['track'][f] for o in res.values() if f in o['track'] and o['start'] <= f <= o['end']]
    if not regs: continue
    tmh = LK.truth_half(S, Z, f, R4); bl = LK.leak_blobs(regs, tmh)
    print(f, 'sp %.2f' % Z['tspeed'][f], 'det', sum(int(m.sum()) for m in regs), 'truth', int(tmh.sum()), 'blobs', [(x[0], int(x[1]), int(x[2])) for x in bl])
