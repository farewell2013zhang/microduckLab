"""probe: per consecutive frame pair over an S4 object's life (+-10): camera motion and region change fraction vs surface baseline"""
import sys, os, pickle, glob
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t61e')
import pf61e as PF, common61b as C, numpy as np
st, tag, a, oi = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
fn = [f for f in C.chunk_files(st, tag) if f'_{a}_' in os.path.basename(f) or os.path.basename(f).split('_')[-2] == str(a)][0]
A = pickle.load(open(fn, 'rb')); tr = {}; EX = {}
for f, v in A['frames'].items():
    for o, p in v:
        u = C.up(p); EX[f] = EX.get(f, 0) | u
        if o == oi: tr[f] = u
clip = C.clip_of(st, tag); fs = sorted(tr); f0, f1 = fs[0], fs[-1]; print('life', f0, f1, len(fs))
m0 = tr[f0]; ys, xs = np.nonzero(m0); xs = xs.astype(np.float32); ys = ys.astype(np.float32)
for g in range(max(f0 - 10, 1), min(f1 + 10, clip.n - 1)):
    R_, t_ = clip.rel(g - 1, g); ang = np.degrees(np.arccos(np.clip((np.trace(R_) - 1) / 2, -1, 1))); tt = np.linalg.norm(t_) * 1000
    m = tr.get(g, m0); ys, xs = np.nonzero(m); xs = xs.astype(np.float32); ys = ys.astype(np.float32)
    PF.CUR['excl'] = EX.get(g, m)
    rc, ru, off = PF.change_frac(clip, g, g - 1, xs, ys, m)
    sp = PF.surface_px_full(clip, g, g - 1, m, off); bc = PF.change_frac(clip, g, g - 1, sp[0], sp[1], m)[0] if sp is not None else None
    print(g, 'in' if g in tr else '  ', f'rot {ang:.3f} deg  t {tt:.2f} mm  rc {rc:.2f} ru {ru:.2f} bc', None if bc is None else round(bc, 2))
print('toggle test')
for g in fs[1:]:
    m = tr[g]; ys, xs = np.nonzero(m); xs = xs.astype(np.float32); ys = ys.astype(np.float32); PF.CUR['excl'] = EX.get(g, m)
    rc = PF.change_frac(clip, g, g - 1, xs, ys, m)[0]
    if rc < 0.5: continue
    back = [round(PF.change_frac(clip, g + j, g - 1, xs, ys, m)[0], 2) for j in range(1, 9) if g + j < clip.n]
    print('change at', g, round(rc, 2), 'vs g-1 at g+1..8:', back)
