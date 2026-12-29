import sys, os, pickle
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t61e')
import pf61e as PF, common61b as C, numpy as np
st, tag, a, oi = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
fn = [f for f in C.chunk_files(st, tag) if os.path.basename(f).split('_')[-2] == a or os.path.basename(f).split('_')[-1] == a + '.pkl'][0]
A = pickle.load(open(fn, 'rb')); tr = {}; EX = {}
for f, v in A['frames'].items():
    for o, p in v:
        u = C.up(p); EX[f] = EX.get(f, 0) | u
        if o == oi: tr[f] = u
clip = C.clip_of(st, tag); print(tag, oi, sorted(tr)[0], sorted(tr)[-1], PF.flicker(clip, tr, lambda f: EX.get(f, np.zeros((C.H, C.W), bool))))
