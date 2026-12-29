"""Zoomed views of chosen frames: the frame around the target, tracker mask (red) and truth outline (green).
python debug/design_037/zoom_errors.py <rec dir> <out.png> world_s300:f [...]"""
import sys, numpy as np, cv2

rec, out = sys.argv[1], sys.argv[2]
tiles = []
for arg in sys.argv[3:]:
    world, f = arg.split(':')
    f = int(f)
    z = np.load(f'{rec}/{world}.npz')
    img, tg, m = z['noisy'][f].copy(), z['target_alone'][f], z['tracker_mask'][f]
    ys, xs = np.nonzero(tg | m)
    cy, cx = int(ys.mean()), int(xs.mean())
    r = max(30, int(max(np.ptp(ys), np.ptp(xs)) * 0.8))
    y0, x0 = max(0, cy - r), max(0, cx - r)
    raw = img[y0:cy + r, x0:cx + r].copy()
    over = raw.copy()
    mm = m[y0:cy + r, x0:cx + r]
    over[mm] = (0.5 * over[mm] + [127, 0, 0]).astype(np.uint8)
    cs, _ = cv2.findContours(tg[y0:cy + r, x0:cx + r].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(over, cs, -1, (0, 255, 0), 1)
    pair = np.hstack([cv2.resize(raw, (200, 200), interpolation=cv2.INTER_NEAREST), cv2.resize(over, (200, 200), interpolation=cv2.INTER_NEAREST)])
    cv2.putText(pair, f'{world[:14]} f{f}', (4, 14), 0, 0.45, (255, 255, 0), 1)
    tiles.append(pair)
while len(tiles) % 2:
    tiles.append(np.zeros_like(tiles[0]))
rows = [np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)]
cv2.imwrite(out, cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR))
print(out)
