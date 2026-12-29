"""t7n/cls_check.py NET TAG: what the net calls the box's pixels (calibrated argmax class shares) on the fixed moving sample."""
import sys, numpy as np, cv2, torch
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7n'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/vision-sim')
import twin_eval as E, motion_net as MN
from truth import box_mask
name, tag = sys.argv[1], sys.argv[2]
net = MN.Runner(name); F, Z, pose, mv, still = E.setup(tag)
K = np.array([[E.FPX, 0, E.CX], [0, E.FPX, E.CY], [0, 0, 1.0]]); h, w = net.meta['h'], net.meta['w']; Kn = K.copy(); Kn[:2] *= w / 360
cnt = np.zeros(5); cnt_all = np.zeros(5)
for i in mv:
    R1, C1 = pose(i); R0, C0 = pose(i - 1)
    bgr = cv2.imread(F['path'][i]); a = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (w, h), interpolation=cv2.INTER_AREA)
    b = cv2.resize(cv2.cvtColor(cv2.imread(F['path'][i - 1]), cv2.COLOR_BGR2RGB), (w, h), interpolation=cv2.INTER_AREA)
    pc, valid = MN.carried(b, R1.T @ R0, R1.T @ (C0 - C1), R0.T @ np.array([0, 0, -1.0]), float(C0[2]), Kn)
    with torch.no_grad(): o = net.net(MN.inputs(a, pc, valid))
    p = torch.softmax(o[0], 1)[0].numpy() / net.cw[:, None, None]; c = p.argmax(0)
    pm = np.zeros(bgr.shape[:2], bool); pm[max(0, int(Z['y0'][i]) - 20):max(0, int(Z['y1'][i]) + 21), max(0, int(Z['x0'][i]) - 20):max(0, int(Z['x1'][i]) + 21)] = True
    bm = cv2.resize((box_mask(bgr) & pm).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
    cnt += np.bincount(c[bm], minlength=5); cnt_all += np.bincount(c.ravel(), minlength=5)
print(name, tag, 'box px called sky/moving/floor/still/robot %', np.round(100 * cnt / cnt.sum(), 1), ' whole picture %', np.round(100 * cnt_all / cnt_all.sum(), 1))
