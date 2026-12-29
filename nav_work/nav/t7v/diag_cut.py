"""t7v/diag_cut.py: how often the twin truth (box HSV mask gated by projected bbox + 20 px) cuts off box-coloured pixels that are
connected to the gated mask; which side (top/bottom/left/right). Uses the twin_eval moving sample."""
import sys, numpy as np, cv2
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7t'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/vision-sim')
import twin_eval7t as E
for tag in ('t7r_l_s8', 't7r_l_s9', 't7t_l_s8', 't7t_l_s9'):
    F, Z, pose, mv, still = E.setup(tag)
    cut = []; side = {'b': 0, 't': 0, 'l': 0, 'r': 0}; ex = []
    for i in mv:
        bgr = cv2.imread(F['path'][i]); hm = E.box_mask(bgr)
        y0, y1, x0, x1 = int(Z['y0'][i]), int(Z['y1'][i]), int(Z['x0'][i]), int(Z['x1'][i])
        Y0, Y1, X0, X1 = max(0, y0 - 20), max(0, y1 + 21), max(0, x0 - 20), max(0, x1 + 21)
        pm = np.zeros(hm.shape, bool); pm[Y0:Y1, X0:X1] = True
        bm = hm & pm
        n, lab = cv2.connectedComponents(hm.astype(np.uint8), connectivity=8)
        keep = np.unique(lab[bm]); keep = keep[keep > 0]
        full = np.isin(lab, keep)
        lost = full & ~pm
        cut.append(lost.sum() / max(full.sum(), 1))
        if lost.sum() > 20:
            ys, xs = np.nonzero(lost)
            if (ys >= Y1).sum() > 0.5 * len(ys): side['b'] += 1
            elif (ys < Y0).sum() > 0.5 * len(ys): side['t'] += 1
            elif (xs < X0).sum() > 0.5 * len(xs): side['l'] += 1
            else: side['r'] += 1
            ex.append((round(float(cut[-1]), 3), int(i), int(lost.sum())))
    cut = np.array(cut)
    print(tag, 'n', len(mv), 'frames cut>2%', int((cut > 0.02).sum()), 'mean cut', round(float(cut.mean()), 4), side, sorted(ex)[-5:], flush=True)
