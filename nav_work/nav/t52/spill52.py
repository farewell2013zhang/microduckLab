"""t52/spill52.py NAME A B: where the spill blobs of a probe lie (side vs the truth box: above / below / left / right, in which colour
zone, own-minus-static mean over the blob) + still images original|result (draw/spill52_NAME_f.png)"""
import sys, pickle
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t52'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t51'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/seg44')
import numpy as np, cv2
import ref46 as M, render44 as R4, lk51 as LK, ex52b as X
name, a, b = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
P = pickle.load(open(f'out/p_{name}.pkl', 'rb')); clip = M.Clip(P['tag']); S = dict(np.load(f'{M.N}/seg44/seg/{P["tag"]}.seg44.npz'))
for r in P['rows']:
    f = r['f']
    if not a <= f <= b or not r['regs']: continue
    tm = LK.truth_half(S, clip.Z, f, R4)
    regs = [np.unpackbits(m)[:M.H * M.W].reshape(M.H, M.W).astype(bool) for _, m in r['regs']]
    bl = LK.leak_blobs(regs, tm)
    if not bl: continue
    ys, xs = np.nonzero(tm); D = X.frame_data(clip, f); m = regs[0]
    ob = X.obj_field_nc(D, m); d, N = X.own_minus_static(D, m, ob) if ob is not None else (None, None)
    out = []
    for ar, cx, cy, bm in bl:
        side = []
        if len(ys):
            if cy < ys.min() + 3: side.append('above')
            if cy > ys.max() - 3: side.append('below')
            if cx < xs.min() + 3: side.append('left')
            if cx > xs.max() - 3: side.append('right')
        zs = np.bincount(D['lab'][bm]).argmax(); tex = bm & (D['g'] >= X.XP['GTEX'])
        dm = float(d[bm & (N >= 2)].mean()) if d is not None and (bm & (N >= 2)).any() else float('nan')
        dt = float(d[tex & (N >= 2)].mean()) if d is not None and (tex & (N >= 2)).any() else float('nan')
        # does the blob's zone continue inside the truth (zone straddles the true boundary)?
        zin = int(((D['lab'] == zs) & tm).sum())
        out.append(f"blob {ar}px at ({cx:.0f},{cy:.0f}) {'/'.join(side) or 'inside-bbox'} zone {zs} (zone px in truth {zin}) tex {int(tex.sum())} own-static all {dm:.2f} tex {dt:.2f} Nmed {float(np.median(N[bm])) if N is not None else 0:.0f}")
    print(f, f"truth bbox x{xs.min()}-{xs.max()} y{ys.min()}-{ys.max()}" if len(ys) else 'no truth', '|', ' || '.join(out))
    p = LK.draw_panel(clip.img(f), regs, tm, [f'{name} f{f}', r['err']], bl)
    cv2.imwrite(f'draw/spill52_{name}_{f}.png', p)
