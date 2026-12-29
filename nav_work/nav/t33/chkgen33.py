"""t33/chkgen33.py NPZ [OUTJPG]: per-frame camera turn (deg/frame from R_true) by plan segment, label counts, and a strip
rgb | label (black none, red moving, grey floor, blue still, green robot) of 5 frames in the longest stand."""
import sys, ast, numpy as np, cv2
z = np.load(sys.argv[1]); info = ast.literal_eval(str(z['info']).replace('array(', '(')) if False else None
s = str(z['info']); fps = float(s.split("'fps': ")[1].split(',')[0]) if "'fps'" in s else 15.0
R = z['R_true']; ang = np.degrees(np.arccos(np.clip((np.trace(R, axis1=1, axis2=2) - 1) / 2, -1, 1)))
lab = z['label'] & 7; n = len(R)
import re
segs = re.findall(r"'t0': ([\d.]+), 't1': ([\d.]+), 'vx': ([-\d.e]+), 'w': ([-\d.e]+), 'stand': (True|False)", s)
best = None
for t0, t1, vx, w, st in segs:
    f0, f1 = int(float(t0) * fps), min(n, int(float(t1) * fps))
    if f0 >= n: break
    a = ang[f0 + 2:f1]
    print(f"seg {float(t0):5.1f}-{float(t1):5.1f} stand={st} frames {f0}-{f1} turn med {np.median(a) if len(a) else 0:.3f} p95 {np.percentile(a,95) if len(a) else 0:.3f} deg/f  mov px/f {(lab[f0:f1]==1).sum((1,2)).mean():.0f} still px/f {(lab[f0:f1]==3).sum((1,2)).mean():.0f}")
    if st == 'True' and (best is None or f1 - f0 > best[1] - best[0]): best = (f0, f1)
print('n', n, 'fps', fps, 'moving frac frames with label1', ((lab == 1).sum((1, 2)) > 0).mean())
if len(sys.argv) > 2 and best:
    col = np.array([[0, 0, 0], [255, 0, 0], [128, 128, 128], [0, 90, 255], [0, 200, 0], [0, 0, 0], [0, 0, 0], [255, 255, 0]], np.uint8)
    fr = np.linspace(best[0] + 2, best[1] - 1, 5).astype(int)
    rows = [np.hstack([z['rgb'][f], col[lab[f]] if lab[f].shape == z['rgb'][f].shape[:2] else cv2.resize(col[lab[f]], z['rgb'][f].shape[1::-1], interpolation=cv2.INTER_NEAREST)]) for f in fr]
    for r_, f in zip(rows, fr): cv2.putText(r_, f"f{f}", (4, 14), 0, 0.45, (255, 255, 255), 1)
    cv2.imwrite(sys.argv[2], cv2.cvtColor(np.hstack(rows), cv2.COLOR_RGB2BGR)); print(sys.argv[2])
