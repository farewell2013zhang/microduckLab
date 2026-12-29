import sys, numpy as np, cv2
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7')
from load import load
F = load('t9b_l_s42', '/Users/samsung-pc/MicroduckLab/nav_work/nav/t9/runs')['F']
for i in [1000, 3994]:
    z = np.load(f'rt_{i}.npz'); img = z['img']
    fr = cv2.resize(cv2.imread(F['path'][i]), (90, 160), interpolation=cv2.INTER_AREA)
    best = [(np.abs(np.rot90(img, k)[..., ::-1].astype(float) - fr).mean(), k) for k in (1, 3)]
    print(i, best); k = min(best)[1]
    cv2.imwrite(f'rt_{i}.jpg', cv2.resize(np.hstack([fr, np.ascontiguousarray(np.rot90(img, k)[..., ::-1])]), None, fx=2, fy=2))
