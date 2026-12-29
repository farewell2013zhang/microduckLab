import os, sys, numpy as np, cv2
sys.argv = ['con1.py', '8']
src = open('con1.py').read(); exec(src[:src.index('rows = []')])
out = []
for i in range(100, len(fr), 150):
    A = analyse(i)
    if A is None: continue
    W = A['Wj']; ok = (W[..., 0] > -500) & A['valid']
    g1 = cv2.cvtColor(A['imi'], cv2.COLOR_BGR2GRAY)
    g2 = np.clip(W[..., 0] * 255 / 100, 0, 255).astype(np.uint8); g1b = np.clip(lab(A['imi'])[..., 0] * 255 / 100, 0, 255).astype(np.uint8)
    fl = cv2.calcOpticalFlowFarneback(g2, g1b, None, 0.5, 3, 21, 3, 5, 1.1, 0)
    m = ok.copy(); m[:int(CY), :] = False; gm = np.abs(cv2.Sobel(g1b, cv2.CV_32F, 1, 0)) + np.abs(cv2.Sobel(g1b, cv2.CV_32F, 0, 1)); m &= gm > 40
    if m.sum() < 1000: continue
    fx, fy = fl[..., 0][m], fl[..., 1][m]
    out.append((A['n'], A['base'], np.median(fx), np.median(fy), np.median(np.hypot(fx, fy))))
    print('f%d base %.2f median flow dx %.1f dy %.1f |f| %.1f px' % out[-1], flush=True)
O = np.array(out); print('median |flow|', np.median(O[:, 4]).round(1), 'median dx', np.median(O[:, 2]).round(1), 'dy', np.median(O[:, 3]).round(1))
