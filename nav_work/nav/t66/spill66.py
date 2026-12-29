"""t66/spill66.py SET DIR TAG A B (scorer tool, truth): held + confirmed region px outside truth dilated 2 px, split BELOW the truth (floor side:
rows below the truth's lowest row - 3, within the truth's columns +- 4) vs elsewhere; one line per call."""
import sys, glob, pickle
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t66')
import common61b as C, numpy as np, cv2, lk51 as LK
st, d, tag, a, b = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
import os; DK = int(os.environ.get("DK", "5")); clip = C.clip_of(st, tag); sys.path.insert(0, f'{C.N}/t59'); import sc59, truth59 as TR; TR.patch(C.M); S = TR.seg(tag)
below = other = nfr = 0
for fn in sorted(glob.glob(f'{d}/{tag}_*.pkl')):
    c = pickle.load(open(fn, 'rb'))
    for f, v in c['frames'].items():
        if not a <= f <= b: continue
        tm = LK.truth_half(S, clip.Z, f, C.R4)
        if not tm.any(): continue
        u = np.zeros_like(tm)
        for oi, p in v:
            m = C.up(p)
            if (m & tm).sum() >= 0.3 * m.sum(): u |= m
        if not u.any(): continue
        nfr += 1; out = u & ~(cv2.dilate(tm.astype(np.uint8), np.ones((DK, DK), np.uint8)) > 0) if DK > 0 else u & ~tm
        ys, xs = np.nonzero(tm); yb = ys.max(); x0, x1 = xs.min() - 4, xs.max() + 4
        oy, ox = np.nonzero(out); bl = (oy >= yb - 3) & (ox >= x0) & (ox <= x1)
        below += int(bl.sum()); other += int((~bl).sum())
print(f'{tag} {a}-{b} {d}: frames {nfr}, spill px below truth (floor side) {below}, elsewhere {other}')
