"""t52/measure52.py NAME A B: per-frame outline geometry vs truth from a probe pkl (out/p_NAME.pkl) for frames A..B: truth / outline px,
recall, precision, IoU, leak px, REAR edge (left edge, box leaving right) and TOP / BOTTOM edge errors (median |d| px over truth rows /
columns, outline missing there = inf), right-border reach (fraction of truth pixels on the last column also in the outline) ->
logs/m_NAME_A_B.txt"""
import sys, pickle
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t51'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/seg44')
import numpy as np
import ref46 as M, render44 as R4, lk51 as LK
name, a, b = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
P = pickle.load(open(f'out/p_{name}.pkl', 'rb')); clip = M.Clip(P['tag']); S = dict(np.load(f'{M.N}/seg44/seg/{P["tag"]}.seg44.npz'))
def edge(t, m, axis, which):
    # per line (row for axis=1, column for axis=0) of the truth: first/last truth pixel vs first/last outline pixel
    d = []
    n = t.shape[0] if axis == 1 else t.shape[1]
    for i in range(n):
        tl = t[i] if axis == 1 else t[:, i]; ml = m[i] if axis == 1 else m[:, i]
        if not tl.any(): continue
        ti = np.nonzero(tl)[0]; mi = np.nonzero(ml)[0]
        if not len(mi): d.append(np.inf); continue
        d.append(abs((ti[0] - mi[0]) if which == 0 else (ti[-1] - mi[-1])))
    return float(np.median(d)) if d else float('nan'), len(d)
L = [f'== measure {name} {P["tag"]} {a}-{b}', 'f | truth px | outline px | recall | precision | IoU | leak px | rear(left) edge |dx| | top |dy| | bottom |dy| | right-border reach | status']
for r in P['rows']:
    f = r['f']
    if not a <= f <= b: continue
    t = LK.truth_half(S, clip.Z, f, R4); m = np.zeros_like(t)
    for _, p in r['regs']: m |= np.unpackbits(p)[:M.H * M.W].reshape(M.H, M.W).astype(bool)
    i = (t & m).sum(); rec = i / max(t.sum(), 1); pre = i / max(m.sum(), 1); iou = i / max((t | m).sum(), 1)
    rear = edge(t, m, 1, 0)[0]; top = edge(t, m, 0, 0)[0]; bot = edge(t, m, 0, 1)[0]
    rb = t[:, -1]; reach = (rb & m[:, -1]).sum() / rb.sum() if rb.sum() else float('nan')
    L.append(f"{f} | {t.sum()} | {m.sum()} | {rec:.2f} | {pre:.2f} | {iou:.2f} | {sum(r['leaks'])} | {rear:.1f} | {top:.1f} | {bot:.1f} | {reach:.2f} | {r['err']}")
open(f'logs/m_{name}_{a}_{b}.txt', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
