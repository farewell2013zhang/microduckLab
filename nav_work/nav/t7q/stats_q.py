"""t7q/stats_q.py TAG [STEP]: epi score / confidence on the mover (truth colour pixels near the truth box) vs the rest,
every STEP-th epi frame, for choosing S_HI / C_MIN (tuning run t7t_l_s9 only). Also the motion state (saccade or not)."""
import sys, numpy as np, cv2
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7q'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7')
from common import frames, K
from eq import EdgeTracker, NW, NH
from truth import box_mask
from load import RUNS
tag = sys.argv[1]; STEP = int(sys.argv[2]) if len(sys.argv) > 2 else 3
Z = np.load(f'{RUNS}/{tag}.truth.npz')
cap = {}
class T(EdgeTracker):
    def clusters(self, s, c, fr):
        cap['sc'] = (s, c); return super().clusters(s, c, fr)
tr = T(K, dict(S_HI=1e9))
S_ON, C_ON, S_BG, C_BG, ROT_ON, ROT_BG = [], [], [], [], [], []
nep = 0
for fr in frames(tag):
    cap.clear(); o = tr.update(fr); i = fr['i']
    if 'sc' not in cap: continue
    nep += 1
    if nep % STEP: continue
    s, c = cap['sc']
    m = np.zeros((640, 360), bool)
    if Z['npx'][i] >= 40 and Z['speed'][i] > 0.1:
        bm = box_mask(fr['bgr']); x0, y0, x1, y1 = [int(q) for q in (Z['x0'][i], Z['y0'][i], Z['x1'][i], Z['y1'][i])]
        pm = np.zeros_like(bm); pm[max(0, y0 - 20):max(0, y1 + 21), max(0, x0 - 20):max(0, x1 + 21)] = True
        m = bm & pm
    # mover at epi size: >= 25 % of the 4x4 cell, also its 1-cell ring (edges sit on the outline)
    mm = cv2.resize(m.astype(np.float32), (NW, NH), interpolation=cv2.INTER_AREA) > 0.25
    ring = cv2.dilate(mm.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    bg = ~cv2.dilate(mm.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    rot = tr.last['rot']
    S_ON.append(s[ring]); C_ON.append(c[ring]); ROT_ON.append(np.full(ring.sum(), rot))
    sub = bg.copy(); sub[1::2] = False; sub[:, 1::2] = False
    S_BG.append(s[sub]); C_BG.append(c[sub]); ROT_BG.append(np.full(sub.sum(), rot))
S_ON, C_ON, S_BG, C_BG, ROT_ON, ROT_BG = map(np.concatenate, (S_ON, C_ON, S_BG, C_BG, ROT_ON, ROT_BG))
print('epi frames', nep, 'mover ring px', len(S_ON), 'bg px', len(S_BG))
for rn, (a, b) in (('all', (0, 1e9)), ('rot<30', (0, 30)), ('rot30-120', (30, 120)), ('rot>120', (120, 1e9))):
    mo = (ROT_ON >= a) & (ROT_ON < b); mb = (ROT_BG >= a) & (ROT_BG < b)
    print(f'--- {rn}: mover px {mo.sum()} bg px {mb.sum()}')
    for cm in (1, 2, 3, 5):
        for sh in (2, 3, 4, 6, 10):
            on = mo & (C_ON >= cm) & (S_ON >= sh); bgp = mb & (C_BG >= cm) & (S_BG >= sh)
            print(f'  C>={cm} S>={sh}: mover ring hit {100 * on.sum() / max(mo.sum(), 1):5.1f}%  bg {100 * bgp.sum() / max(mb.sum(), 1):6.3f}%')
