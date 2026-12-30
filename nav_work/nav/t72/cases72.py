"""t72/cases72.py ROOT=name:dir[,..] SET:TAG:F0-F1 ...: per frame, the objects of each variant root (dir/<tag>_*.pkl) with area / px on truth."""
import sys, os, glob, pickle
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
for p in (f'{N}/t72', f'{N}/t71', f'{N}/t66', f'{N}/t59'): sys.path.insert(0, p)
import common61b as C, truth59 as TR, lk51 as LK, render44 as R4
import numpy as np
RT = [x.split(':') for x in os.environ['ROOTS'].split(',')]; CA = {}
def frames(d, tag):
    k = (d, tag)
    if k not in CA:
        CA[k] = {}
        for fn in glob.glob(f'{d}/{tag}_*.pkl'): CA[k].update(pickle.load(open(fn, 'rb'))['frames'])
    return CA[k]
for a in sys.argv[1:]:
    st, tag, rg = a.split(':'); f0, f1 = map(int, rg.split('-')); cl = C.clip_of(st, tag)
    S = TR.seg(tag) if st in ('sim', 'fresh59') else None
    for f in range(f0, f1 + 1):
        tm = LK.truth_half(S, cl.Z, f, R4) if S is not None else None
        out = [f'{tag[-16:]} {f} truth {None if tm is None else int(tm.sum())}']
        for nm, d in RT:
            v = frames(d.replace('ST', st), tag).get(f, [])
            out.append(nm + ' ' + ' '.join(f'{oi}:{int(C.up(p).sum())}/{"-" if tm is None else int((C.up(p) & tm).sum())}' for oi, p in v))
        print(' | '.join(out))
