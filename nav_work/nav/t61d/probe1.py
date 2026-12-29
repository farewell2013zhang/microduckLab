import sys, pickle, glob
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t61d')
import pf61c as P, common61b as C, numpy as np
st, tag, oi_want, a, b = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
clip = C.clip_of(st, tag)
for fn in C.chunk_files(st, tag):
    A = pickle.load(open(fn, 'rb'))
    if not (A['a'] <= a <= A['b']): continue
    src = C.objsrc(A); tr = {}
    for f, v in A['frames'].items():
        for oi, p in v:
            if oi == oi_want: tr[f] = C.up(p)
    print('chunk', A['a'], A['b'], 'obj', oi_want, src.get(oi_want, 'main'), 'frames', min(tr), max(tr), len(tr))
    break
fs = sorted(tr)
for f in fs[::2]:
    R, t = clip.rel(f, f - 1); ang = np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
    out = [f, tr[f].sum(), 'cam1 t %.4f ang %.2f' % (np.linalg.norm(t), ang)]
    for L in (1, 2, 4, 8, 16):
        ok, why, inf = P.judge(clip, f, tr[f], (f - L,), ())
        out.append(f'L{L}:{why[:14]} c0={inf.get("chg0")} c={inf.get("chg")} st={inf.get("st_st","")}')
    print(*out)
cache = {}
print('glued', P.glued(clip, tr, cache))
