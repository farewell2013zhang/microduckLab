"""t7/netpath_check.py: design 055 T7 follow-up test 2 - training-set scenes (vision-sim data/datagen, validation seeds
1140-1142) through exactly the path trk.py / netcheck.py use (motion_net.Runner(now, prev, rel, step, normal[f-1],
height[f-1], K)) with their own training-time rel / step: recall of the 'moving solid' label (class 1) and false
'moving' outside it, as the training validation would see it. JPEG=q also round-trips the frames through JPEG q."""
import sys, os, numpy as np, cv2
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/vision-sim')
import torch; torch.set_num_threads(1)
from motion_net import Runner
net = Runner('Bb'); Q = int(os.environ.get('JPEG', '0'))
D = '/Users/samsung-pc/MicroduckLab/vision-sim/data/datagen'
tot = dict(rec=[], fp=[], any=[])
for seed in (1140, 1141, 1142):
    z = np.load(f'{D}/s{seed}.npz'); K = z['K_half']; rgb = z['rgb']; lab = z['label']
    for f in range(1, len(rgb), 3):
        a, b = rgb[f], rgb[f - 1]
        if Q:
            a = cv2.imdecode(cv2.imencode('.jpg', a, [cv2.IMWRITE_JPEG_QUALITY, Q])[1], 1); b = cv2.imdecode(cv2.imencode('.jpg', b, [cv2.IMWRITE_JPEG_QUALITY, Q])[1], 1)
        m = net(a, b, z['rel'][f], z['step'][f], z['normal'][f - 1], z['height'][f - 1], K)['mask'] > 0
        mv = (lab[f] & 7) == 1
        if mv.sum() >= 20:
            tot['rec'].append(m[mv].mean()); tot['any'].append(m[mv].mean() > 0.02)
        tot['fp'].append(m[~cv2.dilate(mv.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)].mean())
print('JPEG', Q or 'none', 'frames with mover', len(tot['rec']), 'recall p50 %.2f mean %.2f' % (np.median(tot['rec']), np.mean(tot['rec'])),
      'mover flagged (>2%%) in %.0f%% frames' % (100 * np.mean(tot['any'])), 'bg false moving %.2f%%' % (100 * np.mean(tot['fp'])))
