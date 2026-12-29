"""t53p/probe53p.py NAME TAG A B [KEY=VAL ...]: T53p (t53p eval53 FROZEN53 = T53n + OWNE + ZPRUNE) on one window; KEY in seg53.PS3 or
con53.CP overrides (e.g. OWNE=0 ZPRUNE=0 = T53n). Output out/probe_NAME.pkl, logs/probe_NAME.log, scored by prb53 (wrong frames drawn)."""
import sys, pickle, time, ast
Nn = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; D = f'{Nn}/t53p'
sys.path[:0] = [f'{Nn}/seg44', f'{Nn}/t53/e51', D]
import numpy as np
import prb53 as PR
import eval53 as EV
SG, K, M, C = EV.SG, EV.K, EV.M, EV.C
assert SG.__file__.startswith(D), SG.__file__
name, tag, a, b = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
for kv in sys.argv[5:]:
    k, v = kv.split('='); v = ast.literal_eval(v)
    (SG.PS3 if k in SG.PS3 else K.CP)[k] = v
C.SCACHE = None
clip = M.Clip(tag); t0 = time.time(); logs = []
res, B = SG.run(clip, list(range(a, b + 1)), None, log=logs.append, store=False)
ms = 1000 * (time.time() - t0) / (b - a + 1)
out = dict(a=a, b=b, ms=ms, res={k: dict(track={f: np.packbits(m) for f, m in o['track'].items()}, start=o['start'], end=o['end'], seeds=o['seeds']) for k, o in res.items()})
pickle.dump(out, open(f'{D}/out/probe_{name}.pkl', 'wb'))
open(f'{D}/logs/probe_{name}.log', 'w').write(f'{name} {tag} {a}-{b} {ms:.0f} ms/frame T53p PS3={SG.PS3} CP={K.CP}\n' + '\n'.join(logs) + '\n')
s, p = PR.score(name, tag, a, b, draw=True, clip=clip)
print(f'SUMMARY {s} ms/frame {ms:.0f}', flush=True)
