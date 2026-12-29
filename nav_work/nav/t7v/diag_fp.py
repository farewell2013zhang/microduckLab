"""t7v/diag_fp.py NET: on the twin_eval moving sample, Be7f 'background FP' pixels (outside bbox+40) that lie on box-coloured pixels
connected (4-conn, same HSV component) to the gated truth, and the projected-bbox bottom vs the truth's lowest row.
Draws the top frames: original | truth (green) + box-colour component (magenta) + bbox+20/+40 | net (red)."""
import sys, numpy as np, cv2, json
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7t'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/vision-sim')
import twin_eval7t as E
from motion_net import Runner
name = sys.argv[1]; net = Runner(name); K = np.array([[E.FPX, 0, E.CX], [0, E.FPX, E.CY], [0, 0, 1.0]])
OUT = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7v'
allr = {}
for tag in ('t7r_l_s8', 't7r_l_s9', 't7t_l_s8', 't7t_l_s9'):
    F, Z, pose, mv, still = E.setup(tag); rows = []
    for i in mv:
        rec, fp, m, a, bm = E.frame_eval(net, F, Z, pose, i, 'base', np.random.default_rng(7), K)
        y0, y1, x0, x1 = int(Z['y0'][i]), int(Z['y1'][i]), int(Z['x0'][i]), int(Z['x1'][i])
        excl = np.zeros(m.shape, bool); excl[max(0, y0 - 40):max(0, y1 + 41), max(0, x0 - 40):max(0, x1 + 41)] = True
        hm = E.box_mask(cv2.cvtColor(a, cv2.COLOR_RGB2BGR))
        n, lab = cv2.connectedComponents(hm.astype(np.uint8), connectivity=4)
        keep = np.unique(lab[bm]); keep = keep[keep > 0]; comp = np.isin(lab, keep)
        bgfp = m & ~excl
        onbox = bgfp & comp
        below = bgfp & (np.arange(m.shape[0])[:, None] > y1 + 40) & (np.arange(m.shape[1])[None, :] >= x0 - 40) & (np.arange(m.shape[1])[None, :] <= x1 + 40)
        tb = int(np.nonzero(bm.any(1))[0].max()) if bm.any() else -1
        cb = int(np.nonzero(comp.any(1))[0].max()) if comp.any() else -1
        rows.append(dict(i=int(i), fp=int(bgfp.sum()), onbox=int(onbox.sum()), below=int(below.sum()), y1=y1, truth_bot=tb, comp_bot=cb, ngate=int(bm.sum()), ncomp=int(comp.sum())))
    allr[tag] = rows
    fp = sum(r['fp'] for r in rows); ob = sum(r['onbox'] for r in rows); bl = sum(r['below'] for r in rows)
    print(tag, 'bgFP px', fp, 'on connected box colour', ob, 'below bbox+40 (box columns)', bl,
          'frames truth_bot<comp_bot-5', sum(r['truth_bot'] < r['comp_bot'] - 5 for r in rows), flush=True)
json.dump(allr, open(f'{OUT}/diag_fp_{name}.json', 'w'))
