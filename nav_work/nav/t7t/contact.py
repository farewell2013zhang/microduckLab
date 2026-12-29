"""t7t/contact.py: contact sheet of the T7t style scenes - per scene one frame (picture over labels), with style and camera tags."""
import sys, ast, numpy as np, cv2
from pathlib import Path
D = Path('/Users/samsung-pc/MicroduckLab/vision-sim/data/datagen_t7t')
OUT = sys.argv[1]; seeds = [int(s) for s in sys.argv[2:]]
col = np.array([[30, 30, 30], [230, 40, 40], [90, 110, 150], [60, 160, 70], [230, 200, 40]], np.uint8)
tiles = []
for s in seeds:
    z = np.load(D / f's{s}.npz'); info = ast.literal_eval(str(z['info']))
    vis = z['label'].reshape(len(z['label']), -1)
    f = int(np.argmax(((vis & 7) == 1).sum(1) * (np.arange(len(vis)) % 7 == 3)))
    rgb, lab = z['rgb'][f], z['label'][f]
    c = col[lab & 7]
    t = info['t7t']; cam = t['cam']
    tags = [t['style']] + [k for k in ('low', 'poster', 'blur_exp', 'defocus', 'jpeg', 'vignette') if cam.get(k)] + (['gloss'] if t['gloss'] else []) + (['camo'] if t['target_camo'] else [])
    tile = np.vstack([rgb, c])
    tile = cv2.cvtColor(tile, cv2.COLOR_RGB2BGR)
    for j, tx in enumerate([f's{s} f{f}'] + tags):
        cv2.putText(tile, tx, (3, 12 + 12 * j), 0, 0.36, (0, 0, 0), 2); cv2.putText(tile, tx, (3, 12 + 12 * j), 0, 0.36, (255, 255, 255), 1)
    tiles.append(np.pad(tile, ((2, 2), (2, 2), (0, 0)), constant_values=255))
per = 10
rows = [np.hstack(tiles[i:i + per] + [np.full_like(tiles[0], 255)] * (per - len(tiles[i:i + per]))) for i in range(0, len(tiles), per)]
cv2.imwrite(OUT, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88]); print(OUT)
