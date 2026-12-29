"""t12b/draw_12b.py RUNDIR TAG OUT I1:LABEL1 [I2:LABEL2 ...]: rows of original | result (green = truth box, magenta =
tracker box, red cross = lock point; lock id, app gate [kept, deleted]) for the given frame indices, scaled 0.5."""
import sys, json, numpy as np, cv2
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7')
from load import load
RD, tag, out = sys.argv[1:4]
F = load(tag, RD)['F']; Z = np.load(f'{RD}/{tag}.truth.npz'); K = [json.loads(l) for l in open(f'{RD}/{tag}.trk_live.jsonl')]
rows = []
for a in sys.argv[4:]:
    i, lab = a.split(':', 1); i = int(i)
    im = cv2.imread(F['path'][i]); r_ = im.copy(); k = K[i]
    if np.isfinite(Z['x0'][i]): cv2.rectangle(r_, (int(Z['x0'][i]), int(Z['y0'][i])), (int(Z['x1'][i]), int(Z['y1'][i])), (0, 255, 0), 2)
    if k.get('bb'): b = k['bb']; cv2.rectangle(r_, (b[0], b[1]), (b[2], b[3]), (255, 0, 255), 2)
    if k['st'] == 'track' and k['u'] is not None: cv2.drawMarker(r_, (int(k['u']), int(k['v'])), (0, 0, 255), cv2.MARKER_CROSS, 24, 3)
    cv2.putText(r_, f'{lab} f{i}', (4, 18), 0, 0.55, (0, 0, 255), 2)
    cv2.putText(r_, f"{k['st']} id{k.get('id')} app{k.get('app')} d{Z['dist'][i]:.1f}", (4, 40), 0, 0.5, (0, 0, 255), 2)
    rows.append(np.hstack([im, r_]))
img = np.vstack(rows); img = cv2.resize(img, (img.shape[1] // 2, img.shape[0] // 2), interpolation=cv2.INTER_AREA)
cv2.imwrite(out, img, [cv2.IMWRITE_JPEG_QUALITY, 80]); print(out, img.shape)
