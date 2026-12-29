"""t7v/draw_v.py PREFIX TAG:i,i ...: original | OLD truth (box colour in projected bbox+20, magenta; gate green) |
NEW T7v truth (magenta; shifted outline green; 'AMB' = cannot tell) | Be7f (red), old truth outline green, new truth outline cyan."""
import sys, numpy as np, cv2
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7t'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/vision-sim')
import twin_eval7t as E, truth as TR
from motion_net import Runner
net = Runner('Be7f'); K = np.array([[E.FPX, 0, E.CX], [0, E.FPX, E.CY], [0, 0, 1.0]]); O = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7v/draw'
pref = sys.argv[1]
def lab(v, s):
    cv2.putText(v, s, (3, 14), 0, 0.42, (0, 0, 0), 3); cv2.putText(v, s, (3, 14), 0, 0.42, (255, 255, 255), 1)
for arg in sys.argv[2:]:
    tag, ids = arg.split(':'); F, Z, pose, mv, still = E.setup(tag)
    for i in map(int, ids.split(',')):
        rec, fp, m, a, bm = E.frame_eval(net, F, Z, pose, i, 'base', np.random.default_rng(7), K)
        bgr = cv2.cvtColor(a, cv2.COLOR_RGB2BGR); y0, y1, x0, x1 = int(Z['y0'][i]), int(Z['y1'][i]), int(Z['x0'][i]), int(Z['x1'][i])
        nm, amb = TR.truth_v(bgr, Z, i)
        o = bgr.copy(); o[bm] = (255, 0, 255); cv2.rectangle(o, (x0 - 20, y0 - 20), (x1 + 20, y1 + 20), (0, 255, 0), 1)
        nv = bgr.copy(); nv[nm] = (255, 0, 255)
        hull = cv2.convexHull(np.round(Z['uv'][i] + [Z['sx'][i], Z['sy'][i]]).astype(np.int32)); cv2.polylines(nv, [hull], True, (0, 255, 0), 1)
        r = bgr.copy(); r[m] = (0.4 * r[m] + (0, 0, 153)).astype(np.uint8)
        for msk, col in ((bm, (0, 255, 0)), (nm, (255, 255, 0))):
            c, _ = cv2.findContours(msk.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(r, c, -1, col, 1)
        rn = float(m[nm].mean()) if nm.any() else 0
        lab(bgr, f'{tag} f{i} d{Z["dist"][i]:.2f}m'); lab(o, f'old truth {int(bm.sum())}px'); lab(nv, f'new {int(nm.sum())}px shift {int(Z["sx"][i])},{int(Z["sy"][i])}' + (' AMB' if amb else ''))
        lab(r, f'Be7f rec old {rec:.2f} new {rn:.2f}')
        g = np.full((640, 4, 3), 255, np.uint8); p = f'{O}/{pref}_{tag}_f{i}.jpg'
        cv2.imwrite(p, np.hstack([bgr, g, o, g, nv, g, r]), [cv2.IMWRITE_JPEG_QUALITY, 88]); print(p)
