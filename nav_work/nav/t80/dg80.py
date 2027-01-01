"""t80/dg80.py SET TAG G OUT.npz: run det80b VISB=1 SEG=3 regions for G-1, G (temporal support like bt80) and dump Lab, Ed, seg3, lab."""
import sys, os, pickle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, det80b as D, bnd80 as BN
st, tag, g, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
clip = D.C.clip_of(st, tag); pal = D.TX.palette(clip); F = D.Frames(clip, pal); F.prev = None; F.prevE = None; D.PR['VISB'] = 1
for q in (g - 1, g): R = D.regions(F, q); F.prev = (q, R['lab'].copy())
d = F.get(g); Ed = {k: v for k, v in d['E'].items()}
pickle.dump(dict(im=d['im'], Lab=d['Lab'], Ed=Ed, seg3=d['seg3'], lab=R['lab'], prevE=None), open(out, 'wb'))
print('ok', R['lab'].max() + 1)
