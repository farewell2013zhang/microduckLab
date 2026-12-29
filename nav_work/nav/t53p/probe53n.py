"""t53d/probe53n.py NAME TAG A B: T53n (t53c T53 frozen config + CEXT=0, t53c seg53/con53 code) on one window; same output/scoring as probe53.py"""
import sys, pickle, time, importlib.util
Nn = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; D = f'{Nn}/t53d'
sys.path[:0] = [f'{Nn}/seg44', f'{Nn}/t53/e51', D]
import numpy as np
import prb53 as PR   # t53d scorer
sys.path.insert(0, f'{Nn}/t53c')
spec = importlib.util.spec_from_file_location('eval53c', f'{Nn}/t53c/eval53.py'); EV = importlib.util.module_from_spec(spec); spec.loader.exec_module(EV)
SG, K, M, C = EV.SG, EV.K, EV.M, EV.C
assert SG.__file__.startswith(f'{Nn}/t53c'), SG.__file__
SG.PS3['CEXT'] = 0
name, tag, a, b = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
C.SCACHE = None
clip = M.Clip(tag); t0 = time.time(); logs = []
res, B = SG.run(clip, list(range(a, b + 1)), None, log=logs.append, store=False)
ms = 1000 * (time.time() - t0) / (b - a + 1)
out = dict(a=a, b=b, ms=ms, res={k: dict(track={f: np.packbits(m) for f, m in o['track'].items()}, start=o['start'], end=o['end'], seeds=o['seeds']) for k, o in res.items()})
pickle.dump(out, open(f'{D}/out/probe_{name}.pkl', 'wb'))
open(f'{D}/logs/probe_{name}.log', 'w').write(f'{name} {tag} {a}-{b} {ms:.0f} ms/frame T53n PS3={SG.PS3}\n' + '\n'.join(logs) + '\n')
s, p = PR.score(name, tag, a, b, draw=True, clip=clip)
print(f'SUMMARY {s} ms/frame {ms:.0f}', flush=True)
