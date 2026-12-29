"""draw.py TAG I: original (net res, truth mover outline green, net blobs blue) | epi rec (logged step, = cache) | epi tru (truth step)
| oracle residual O_tru (truth depth + truth step) | truth depth. Scores shown as heat (0..20 -> black..white/red), contour at TE=4."""
import sys, numpy as np, cv2
tag, i = sys.argv[1], int(sys.argv[2])
z = np.load(f'draw_{tag}.npz'); g = lambda k: z[f'{k}_{i}']
img = cv2.cvtColor(g('small'), cv2.COLOR_RGB2BGR).copy()
def outline(im, m, col):
    c, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(im, c, -1, col, 1)
def heat(s):
    h = cv2.applyColorMap(np.clip(s / 20 * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    outline(h, s >= 4, (255, 255, 0)); outline(h, g('tm'), (0, 255, 0)); return h
o = img.copy(); outline(o, g('net'), (255, 0, 0)); outline(o, g('tm'), (0, 255, 0))
Z = g('Z'); d = cv2.applyColorMap(np.clip(np.log(np.maximum(Z, .1) / .1) / np.log(60) * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)
pan = [o, heat(g('rec')), heat(g('tru')), heat(g('O_tru')), d]
out = np.hstack([cv2.copyMakeBorder(cv2.resize(p, (180, 320), interpolation=cv2.INTER_NEAREST), 0, 0, 0, 4, cv2.BORDER_CONSTANT, value=(255, 255, 255)) for p in pan])
cv2.imwrite(f'draw/{tag}_f{i}.jpg', out, [cv2.IMWRITE_JPEG_QUALITY, 85]); print(f'draw/{tag}_f{i}.jpg', out.shape)
