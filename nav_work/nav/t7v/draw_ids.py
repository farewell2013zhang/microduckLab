"""t7v/draw_ids.py TAG:i,i ...: original | old truth (magenta) + rest of its box-colour component (cyan) + bbox+20 (green) / +40 (yellow) | Be7f (red) with old-truth outline."""
import sys, numpy as np, cv2
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7t'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/vision-sim')
import twin_eval7t as E
from motion_net import Runner
net = Runner('Be7f'); K = np.array([[E.FPX, 0, E.CX], [0, E.FPX, E.CY], [0, 0, 1.0]]); O = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7v/draw'
pref = sys.argv[1]
for arg in sys.argv[2:]:
    tag, ids = arg.split(':'); F, Z, pose, mv, still = E.setup(tag)
    for i in map(int, ids.split(',')):
        rec, fp, m, a, bm = E.frame_eval(net, F, Z, pose, i, 'base', np.random.default_rng(7), K)
        bgr = cv2.cvtColor(a, cv2.COLOR_RGB2BGR); y0, y1, x0, x1 = int(Z['y0'][i]), int(Z['y1'][i]), int(Z['x0'][i]), int(Z['x1'][i])
        hm = E.box_mask(bgr); n_, lab = cv2.connectedComponents(hm.astype(np.uint8), connectivity=4)
        keep = np.unique(lab[bm]); keep = keep[keep > 0]; comp = np.isin(lab, keep)
        t = bgr.copy(); t[comp & ~bm] = (255, 255, 0); t[bm] = (255, 0, 255)
        cv2.rectangle(t, (x0 - 20, y0 - 20), (x1 + 20, y1 + 20), (0, 255, 0), 1); cv2.rectangle(t, (x0 - 40, y0 - 40), (x1 + 40, y1 + 40), (0, 255, 255), 1)
        n = bgr.copy(); n[m] = (0.4 * n[m] + (0, 0, 153)).astype(np.uint8)
        c, _ = cv2.findContours(bm.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(n, c, -1, (0, 255, 0), 1)
        for v, s in ((bgr, f'{tag} f{i} d{Z["dist"][i]:.2f}m'), (t, 'old truth mag, cut-off cyan'), (n, f'Be7f rec {rec:.2f} fp {100*fp:.1f}%')):
            cv2.putText(v, s, (3, 14), 0, 0.42, (0, 0, 0), 3); cv2.putText(v, s, (3, 14), 0, 0.42, (255, 255, 255), 1)
        g = np.full((640, 4, 3), 255, np.uint8); p = f'{O}/{pref}_{tag}_f{i}.jpg'
        cv2.imwrite(p, np.hstack([bgr, g, t, g, n]), [cv2.IMWRITE_JPEG_QUALITY, 88]); print(p)
