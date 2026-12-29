# kfshow.py SEED OUT: stored frame with the fitted render's edges in red, for doubtful fits (cost > 3 or < 0.1)
import sys, numpy as np, cv2
seed, out = sys.argv[1], sys.argv[2]; sys.argv = ['x']
import camfit as C
K = np.load(f'kf_s{seed}.npy'); CAM = f'/Users/samsung-pc/MicroduckLab/vision-sim/data/stepG_cam/s{seed}'
import os; HI, LO = float(os.environ.get("HI", 3)), float(os.environ.get("LO", 0.1)); sel = [r for r in K if r[11] > HI or r[11] < LO]
ims = []
for r in sel:
    a = cv2.resize(cv2.imread(f'{CAM}/{int(r[0]):05d}.jpg'), (180, 320))
    e = cv2.resize(cv2.Canny(C.render(list(r[2:5]), r[5:11]).astype(np.uint8), 30, 80), (180, 320), interpolation=cv2.INTER_NEAREST)
    a[e > 0] = (0, 0, 255); cv2.putText(a, f'{int(r[0])} {r[11]:.2f}', (3, 15), 0, 0.45, (0, 255, 0), 1); ims.append(a)
while len(ims) % 10: ims.append(np.zeros_like(ims[0]))
cv2.imwrite(out, np.vstack([np.hstack(ims[i:i + 10]) for i in range(0, len(ims), 10)]))
print(len(sel))
