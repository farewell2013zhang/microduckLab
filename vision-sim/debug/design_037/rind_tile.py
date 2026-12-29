import sys, numpy as np, cv2
sys.path.insert(0, '.'); sys.path.insert(0, sys.argv[1]); import rind
SP = sys.argv[1]; out = '/Users/samsung-pc/MicroduckLab/vision-sim/samples/design_037/rind'
import os; os.makedirs(out, exist_ok=True)
jobs = [('tile_fast_s301', [40, 70, 100, 130, 160]), ('pulsing_light_wood_s300', [89]), ('wood_fast_s300', [143, 149]), ('tile_approach_s301', [86, 87])]
for world, frames in jobs:
    z = np.load(f'data/seq036sw2b/{world}.npz')
    for t in frames:
        img = z['noisy'][t]; m = rind.maps(img); e = 1e-6
        light = (m['I'] + m['N']) / (m['I'] + m['N'] + m['R'] + m['D'] + e)
        strength = np.maximum.reduce([m['I'], m['N'], m['R'], m['D']])
        tgt = z['target_alone'][t] > 0
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY); can = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 1.2), 20, 50) > 0
        ring = cv2.dilate(tgt.astype(np.uint8), np.ones((5, 5))) & ~cv2.erode(tgt.astype(np.uint8), np.ones((5, 5))).astype(bool)
        inner = cv2.erode(tgt.astype(np.uint8), np.ones((7, 7))).astype(bool)
        bnd, ins = can & ring.astype(bool), can & inner
        f = lambda a, s: f'{a[s].mean():.2f}(n{s.sum()})' if s.sum() else '-'
        print(world, t, 'target boundary edges light', f(light, bnd), ' interior edges light', f(light, ins), ' interior strength', f(strength, ins))
        # panel: original | edge class colour (R red, I+N green, D blue, brightness=strength) | target outline
        col = np.stack([np.clip(m['R'], 0, 1), np.clip(m['I'] + m['N'], 0, 1), np.clip(m['D'], 0, 1)], -1)
        col = (col * 255).astype(np.uint8)
        o = img.copy(); cnts, _ = cv2.findContours(tgt.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(o, cnts, -1, (255, 255, 0), 1); cv2.drawContours(col, cnts, -1, (255, 255, 255), 1)
        cv2.imwrite(f'{out}/{world}_f{t:03d}.png', cv2.cvtColor(np.hstack([o, col]), cv2.COLOR_RGB2BGR))
