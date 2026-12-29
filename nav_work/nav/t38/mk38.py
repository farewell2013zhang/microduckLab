"""t38/mk38.py TAG..: writes t38/truth/TAG.truth38.npz = truth19 with npx_v/cu_v/cv_v recomputed by truth_v38 on near/clip in-view frames;
prints changed counts (vis flips)."""
import sys, os, numpy as np, cv2
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t38'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7')
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/g7')
from truth38 import truth_v38, NEAR
from truth19 import truth_v19
from load import load
T19 = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t19/truth'; OUT = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t38/truth'
os.makedirs(OUT, exist_ok=True)
for tag in sys.argv[1:]:
    Z = dict(np.load(f'{T19}/{tag}.truth19.npz')); F = load(tag, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t9/runs')['F']
    n = len(Z['dist']); Z['npx_v19'] = Z['npx_v'].copy()
    idx = np.nonzero((Z['inview'] > 0) & ((Z['clip'] > 0) | (Z['dist'] < NEAR)) & (Z['npx_v'] > 0))[0]
    for i in idx:
        bgr = cv2.imread(F['path'][i]); m, _ = truth_v38(bgr, Z, i)
        Z['npx_v'][i] = m.sum()
        if m.any(): ys, xs = np.nonzero(m); Z['cu_v'][i], Z['cv_v'][i] = xs.mean(), ys.mean()
    np.savez(f'{OUT}/{tag}.truth38.npz', **Z)
    unk = (Z['inview'] > 0) & (Z['amb'] > 0)
    v0 = (Z['inview'] > 0) & (Z['npx_v19'] >= 40) & ~unk; v1 = (Z['inview'] > 0) & (Z['npx_v'] >= 40) & ~unk
    print(tag, 'checked', len(idx), 'clip', int((Z['clip'][idx] > 0).sum()), 'px changed', int((Z['npx_v'] != Z['npx_v19']).sum()),
          'vis', int(v0.sum()), '->', int(v1.sum()), 'lost-vis', int((v0 & ~v1).sum()), 'clip lost-vis', int((v0 & ~v1 & (Z['clip'] > 0)).sum()), flush=True)
# T38b (applied by unk38.py to existing outputs): clip frames that lose visibility under the filter become cannot-tell (amb = 1, unk38 = 1):
# the box is within ~0.2 m (ToF would see something) but its visible part cannot be told from shade/other box-coloured pixels.
