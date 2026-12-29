# T19: epi_score 0-diff / REFL check. usage: epi0.py VPY_DIR OUT.npz [REFL]
import sys, glob, numpy as np, cv2
sys.path.insert(0, sys.argv[1]); import vpy
if len(sys.argv) > 3: vpy.set_epi_refl(float(sys.argv[3]))
fs = sorted(glob.glob('/Users/samsung-pc/MicroduckLab/nav_work/nav/t9/runs/t9b_l_s42_frames/*.jpg'))[3000:3400:20]
rng = np.random.default_rng(0); K = np.array([[110., 0, 45], [0, 110., 80], [0, 0, 1]])
out = {}
for i in range(len(fs) - 3):
    im = [cv2.resize(cv2.imread(f)[:, :, ::-1], (90, 160), interpolation=cv2.INTER_AREA).copy() for f in fs[i:i + 3]]
    a = rng.normal(0, 0.03, 3); R, _ = cv2.Rodrigues(a); t = rng.normal(0, 0.02, 3); n = np.array([0, np.cos(0.5), np.sin(0.5)])
    s, c = vpy.epi_score(im[2], im[1], R.astype(np.float64), t, n, 0.25, K, (im[0], R @ R, 2 * t, n, 0.25), None)
    out[f's{i}'] = s; out[f'c{i}'] = c
np.savez(sys.argv[2], **out); print(len(fs), 'frames, mean s', np.mean([v.mean() for k, v in out.items() if k[0] == 's']))
