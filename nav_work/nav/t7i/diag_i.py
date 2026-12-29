"""t7i/diag_i.py TAG MODE: diagnosis on a calibration clip (uses truth): after_on hidden frames split coast/net with herr,
and ground-point range/azimuth error of the WorldPred measurements vs the true mover position (odometry->truth frame offset ignored:
compares range from the camera and the azimuth relative to the camera heading, both frame-independent)."""
import sys, json, numpy as np
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7')
from load import RUNS
tag, mode = sys.argv[1:3]
z = np.load(f'frames_{tag}_{mode}.npz'); K = [json.loads(l) for l in open(f'{RUNS}/{tag}.trk_{mode}.jsonl')]
hid = z['trk'] & ~z['vis']; a = hid & z['after']; co = z['coast']; h = z['herr']
fps = 16.67
for nm, m in (('after_on coast', a & co), ('after_on net', a & ~co), ('never coast', hid & ~z['after'] & co), ('never net', hid & ~z['after'] & ~co)):
    print(nm, '%.1fs ok %.0f%% p50 %.0f' % (m.sum() / fps, 100 * (h[m] <= 10).mean() if m.any() else -1, np.median(h[m]) if m.any() else -1))
wp = np.array([k.get('wp', 0) for k in K]); print('wp frames', wp.sum() / fps, 's; in after_on', (wp.astype(bool) & a).sum() / fps)
# after_on runs: list them with frame ranges and coast/net composition
i = 0; n = len(a)
while i < n:
    if a[i]:
        j = i
        while j < n and a[j]: j += 1
        print(' run f%d-%d %.1fs coast %.0f%% ok %.0f%% herr p50 %.0f since0 %.2f paths %s' % (i, j, (j - i) / fps, 100 * co[i:j].mean(), 100 * (h[i:j] <= 10).mean(), np.median(h[i:j]), z['since'][i], sorted(set(K[x]['path'] for x in range(i, j)))[:3]))
        i = j
    else: i += 1
