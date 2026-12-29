"""Draw every counted frame that is wrong (not locked, or not well outlined): original | result.
  python debug/design_037/draw_errors.py <rec folder> <out folder> [world ...]
Red: tracker outline. Green: true outline. Yellow cross: tracker position. Prints one line per frame."""
import glob, json, os, sys
import cv2, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'design_036'))
import score as S
rec, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
names = sys.argv[3:] or [p.split('/')[-1][:-6] for p in sorted(glob.glob(f'{rec}/*.jsonl'))]
for name in names:
    R = [json.loads(l) for l in open(f'{rec}/{name}.jsonl')]
    z = np.load(f'{rec}/{name}.npz')
    use = S.counted(z['target_alone'].astype(bool), R, z)
    F, M, T = z['noisy'], z['tracker_mask'], z['target_alone'].astype(bool)
    prev = {}
    for k, r in enumerate(R):
        d = r['drops']; inc = sorted(a for a, v in d.items() if v - prev.get(a, 0) > 0); prev = d
        if not use[k]:
            continue
        locked = r['state'] == 'track' and r['u'] is not None and r['bearing_err_deg'] < 3.0
        good = r['mask_extra'] is not None and r['mask_extra'] <= 0.25 and r['mask_cover'] >= 0.6
        if locked and good:
            continue
        why = ('' if locked else 'NOT LOCKED ') + ('' if good else f"outline extra {r['mask_extra']} cover {r['mask_cover']}")
        print(f"{name} f{k:03d}  {why}  state {r['state']} path {r['lock_path']} drops+ {inc}")
        img = F[k][:, :, ::-1].copy(); res = img.copy()
        res[M[k]] = (0.5 * res[M[k]] + 0.5 * np.array([0, 0, 255])).astype(np.uint8)
        cs, _ = cv2.findContours(T[k].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(res, cs, -1, (0, 255, 0), 1)
        if r['u'] is not None:
            cv2.drawMarker(res, (int(r['u']), int(r['v'])), (0, 255, 255), cv2.MARKER_CROSS, 14, 2)
        p = np.hstack([img, np.full((img.shape[0], 6, 3), 255, np.uint8), res])
        cv2.putText(p, f'{name} f{k}', (5, 20), 0, 0.55, (255, 255, 255), 2)
        cv2.putText(p, why[:60], (5, img.shape[0] - 10), 0, 0.4, (255, 255, 255), 1)
        cv2.imwrite(f'{out}/{name}_f{k:03d}.png', p)
