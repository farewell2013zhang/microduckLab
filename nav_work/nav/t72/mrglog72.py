"""t72/mrglog72.py SET TAG...: runs t72/hold72.py main() unchanged (HP env), records every MRG split / merge with the split's zone evidence:
env MRGLOG=file.pkl -> list of dict(tag, g, before, after (packed), rem, add, box, lab (zone labels of the crop), zones {i: (ins, tot, nmov, nbg)}).
Output pkls identical to plain hold72."""
import sys, os, pickle
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t72'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t70')
import numpy as np
import hold72 as HO
T7 = HO.T7; _orig = T7.merge_split; REC = []; TX = T7.TX; BG = T7.BG; MP = T7.MP; H, W = T7.H, T7.W
def zones(clip, g, mo, v, excl):
    a = int(mo.sum()); ys, xs = np.nonzero(mo); d = int(max(MP['PAD'], 0.5 * np.sqrt(a)))
    y0, y1, x0, x1 = max(0, ys.min() - d), min(H, ys.max() + d + 1), max(0, xs.min() - d), min(W, xs.max() + d + 1)
    S = TX.segment(np.ascontiguousarray(clip.img(g)[y0:y1, x0:x1]), TX.palette(clip)); lab = S['lab']; n = S['n']
    mr = mo[y0:y1, x0:x1]; ins = np.bincount(lab[mr], minlength=n); tot = np.bincount(lab.ravel(), minlength=n)
    exf = excl if excl is not None else np.zeros((H, W), bool); nb = [q for q in [(-1, g - MP['LAG']), (1, g + MP['LAG'])] if 0 <= q[1] < clip.n]
    zs = {}
    for i in range(n):
        if ins[i] < MP['MSMIN'] or ins[i] < 0.5 * tot[i]: continue
        z = np.zeros((H, W), bool); z[y0:y1, x0:x1] = lab == i
        r = BG.check(clip, g, z, v, excl=exf | (mo & ~z), nbforce=nb)
        zs[i] = (int(ins[i]), int(tot[i]), None if r.get('why') != 'ok' else round(r['nmov'] / max(z.sum(), 1), 3), None if r.get('why') != 'ok' else round(r['nbg'] / max(z.sum(), 1), 3))
    return (y0, y1, x0, x1), lab.astype(np.int16), zs
def wrapped(clip, g, mo, v, excl, hist):
    res, info = _orig(clip, g, mo, v, excl, hist)
    if info and (info['rem'] or info['add']):
        d = dict(tag=clip.tag, g=int(g), before=np.packbits(mo.ravel()), after=np.packbits(res.ravel()), rem=list(info['rem']), add=list(info['add']))
        if info['rem'] or os.environ.get('MRGZALL'): d['box'], d['lab'], d['zones'] = zones(clip, g, mo, v, excl)
        REC.append(d)
    return res, info
T7.merge_split = wrapped
HO.main()
pickle.dump(REC, open(os.environ['MRGLOG'], 'wb'))
print('mrglog', len(REC), 'events', sum(1 for r in REC if r['rem']), 'splits', sum(1 for r in REC if r['add']), 'merges', flush=True)
