import numpy as np, cv2, time, torch
from pathlib import Path
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
CKPT = Path.home() / 'MicroduckLab/models_cache/sam2.1_hiera_tiny.pt'
pred = SAM2ImagePredictor(build_sam2('configs/sam2.1/sam2.1_hiera_t.yaml', str(CKPT), device='cpu'))
out = '/Users/samsung-pc/MicroduckLab/vision-sim/samples/design_037/sam2'; Path(out).mkdir(parents=True, exist_ok=True)
jobs = [('tile_fast_s301', [40, 70, 100, 130, 160]), ('pulsing_light_wood_s300', [89]), ('wood_fast_s300', [143, 149]), ('tile_approach_s301', [86, 87])]
for world, frames in jobs:
    z = np.load(f'data/seq036sw2b/{world}.npz')
    for t in frames:
        img = z['noisy'][t]; tgt = z['target_alone'][t] > 0
        ys, xs = np.nonzero(tgt); box = np.array([xs.min(), ys.min(), xs.max(), ys.max()], float)
        t0 = time.time(); pred.set_image(img)
        res = {}
        for name, kw in (('box', dict(box=box)), ('point', dict(point_coords=np.array([[xs.mean(), ys.mean()]]), point_labels=np.array([1])))):
            m, s, _ = pred.predict(multimask_output=False, **kw); m = m[0] > 0
            res[name] = m
        dt = time.time() - t0
        iou = lambda m: (m & tgt).sum() / max((m | tgt).sum(), 1)
        print(world, t, f'{dt:.1f}s', ' IoU box %.2f point %.2f' % (iou(res['box']), iou(res['point'])), ' extra(box) %d px  missed(box) %d px' % ((res['box'] & ~tgt).sum(), (tgt & ~res['box']).sum()))
        panels = [img]
        for name in ('box', 'point'):
            o = img.copy(); o[res[name]] = (0.5 * o[res[name]] + [0, 127, 0]).astype(np.uint8)
            c, _ = cv2.findContours(tgt.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(o, c, -1, (255, 255, 0), 1)
            cv2.putText(o, f'SAM2 {name} IoU {iou(res[name]):.2f}', (5, 20), 0, 0.5, (255, 255, 255), 1); panels.append(o)
        cv2.imwrite(f'{out}/{world}_f{t:03d}.png', cv2.cvtColor(np.hstack(panels), cv2.COLOR_RGB2BGR))
