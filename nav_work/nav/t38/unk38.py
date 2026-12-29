import numpy as np, glob
for f in sorted(glob.glob('/Users/samsung-pc/MicroduckLab/nav_work/nav/t38/truth/*.truth38.npz')):
    Z = dict(np.load(f)); m = (Z['clip'] > 0) & (Z['inview'] > 0) & (Z['npx_v19'] >= 40) & (Z['npx_v'] < 40) & ~(Z['amb'] > 0)
    Z['unk38'] = m.astype(float); Z['amb'] = np.maximum(Z['amb'], Z['unk38']); np.savez(f, **Z); print(f.split('/')[-1], int(m.sum()))
