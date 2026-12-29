"""t53c/probe53.py NAME TAG A B [KEY=VAL ...]: T53 detector (eval51.FROZEN + seg53 PS3 + con53 CP overrides) on one window -> out/probe_NAME.pkl,
logs/probe_NAME.log; prints the prb53 summary line."""
import sys, pickle, time
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t53c'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t53/e51'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/seg44')
import numpy as np
import eval51 as E, ref46 as M, ref47 as Q, ref48 as R8, ref51 as R9, core51 as C, seg53 as SG, con53 as K, prb53 as PR
SG.PS.update(E.FROZEN['PS'])
name, tag, a, b = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
for kv in sys.argv[5:]:
    k, v = kv.split('='); tgt = SG.PS3 if k in SG.PS3 else K.CP if k in K.CP else R9.X9 if k in R9.X9 else SG.PS if k in SG.PS else M.P
    tgt[k] = type(tgt[k])(float(v))
C.SCACHE = None
clip = M.Clip(tag); t0 = time.time(); logs = []
res, B = SG.run(clip, list(range(a, b + 1)), None, log=logs.append, store=False)
ms = 1000 * (time.time() - t0) / (b - a + 1)
out = dict(a=a, b=b, ms=ms, res={k: dict(track={f: np.packbits(m) for f, m in o['track'].items()}, start=o['start'], end=o['end'], seeds=o['seeds']) for k, o in res.items()})
D = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t53c'
pickle.dump(out, open(f'{D}/out/probe_{name}.pkl', 'wb'))
open(f'{D}/logs/probe_{name}.log', 'w').write(f'{name} {tag} {a}-{b} {ms:.0f} ms/frame {sys.argv[5:]}\n' + '\n'.join(logs) + '\n')
s, p = PR.score(name, tag, a, b, draw=True, clip=clip)
print(f'SUMMARY {s} ms/frame {ms:.0f}', flush=True)
