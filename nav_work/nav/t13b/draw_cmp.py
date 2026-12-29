"""t13b/draw_cmp.py: picture | Be7f mask | Bt13a_b10 mask (red = flagged moving, green outline = truth box) for a few held-out
frames: 2 where Be7f has false blobs and b10 none, 2 where b10 still has false blobs, 2 moving frames b10 misses. Downscaled."""
import sys, json, numpy as np, cv2
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t13b')
import torch; torch.set_num_threads(1)
import eval_pr as E
from motion_net import Runner
A, B = Runner('Be7f'), Runner('Bt13a_b10')
picks = []
for tag in ('t11b_l_s60', 't9b_l_s48', 't13b_l_s1009'):
    ra = json.load(open(f'res/pr_Be7f_{tag}.json')); rb = json.load(open(f'res/pr_Bt13a_b10_{tag}.json'))
    a = {x[0]: x for k in ('moving', 'still', 'none') for x in ra[k]}; b = {x[0]: x for k in ('moving', 'still', 'none') for x in rb[k]}
    fixed = [i for i in b if i in a and a[i][4] > 0 and b[i][4] == 0]; still_fp = [i for i in b if b[i][4] > 0]
    miss = [x[0] for x in rb['moving'] if (x[1] or 0) < 0.1]
    for lst, why in ((fixed, 'fixed'), (still_fp, 'b10fp'), (miss, 'b10miss')):
        if lst: picks.append((tag, lst[len(lst) // 2], why))
rows = []
for tag, i, why in picks:
    F, Z, pose, _ = E.T.setup(tag)
    out = []
    for net in (A, B):
        m, tm, amb, q = E.run_frame(net, F, Z, pose, i)
        v = cv2.imread(F['path'][i]); v[m] = (0.5 * v[m] + [0, 0, 127]).astype(np.uint8)
        c, _ = cv2.findContours(tm.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); cv2.drawContours(v, c, -1, (0, 255, 0), 2)
        out.append(v)
    img = np.hstack([cv2.imread(F['path'][i])] + out); img = cv2.resize(img, (img.shape[1] // 3, img.shape[0] // 3))
    cv2.putText(img, f'{tag} f{i} {why}', (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    cv2.imwrite(f'draw/cmp_{why}_{tag}_f{i}.jpg', img); rows.append(img)
cv2.imwrite('draw/cmp_sheet.jpg', np.vstack(rows[:6]) if rows else np.zeros((10, 10, 3)))
print(len(rows), [p for p in picks])
