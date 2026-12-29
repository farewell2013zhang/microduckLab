"""chk_cam.py SEED N...: draw the true map's obstacle feet (and 0.1 m / 0.3 m heights) onto recorded frames N... using
cam.py's pose (truth position/heading) to check the camera geometry. Writes chk_sSEED_N.jpg."""
import sys, json, math, numpy as np, cv2
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/g7')
from cam import *
seed = int(sys.argv[1]); ns = [int(x) for x in sys.argv[2:]]
CAM = f'/Users/samsung-pc/MicroduckLab/vision-sim/data/stepG_cam3/s{seed}'
T = np.load('/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053/truth_map.npz')
occ, res, x0, y0 = T['occ'].astype(bool), float(T['res']), float(T['x0']), float(T['y0'])
R = [json.loads(l) for l in open(f'/Users/samsung-pc/MicroduckLab/nav_work/nav/g/gx3_s{seed}.jsonl') if l.startswith('{"d_odom')]
R = [r for r in R if 'head' in r]; wall = np.array([r['wall'] for r in R])
idx = dict(l.split() for l in open(f'{CAM}/index.txt'))
outs = []
for n in ns:
    w = float(idx[f'{n:05d}']); k = int(np.argmin(abs(wall - w))); r = R[k]
    im = cv2.imread(f'{CAM}/{n:05d}.jpg')
    tr = r['truth']; C, Rwc = cam_pose(r['head'], tr[0], tr[1], tr[2])
    yawc = math.atan2(Rwc[1, 0], Rwc[0, 0])
    for a in yawc + np.radians(np.linspace(-40, 40, 400)):
        for rr in np.arange(0.05, 6, 0.01):
            px, py = C[0] + rr * math.cos(a), C[1] + rr * math.sin(a)
            i, j = int((px - x0) / res), int((py - y0) / res)
            if not (0 <= j < occ.shape[0] and 0 <= i < occ.shape[1]) or occ[j, i]:
                break
        for z, col in ((0.0, (0, 0, 255)), (0.1, (0, 255, 255)), (0.3, (255, 0, 255))):
            uv, ok = project(C, Rwc, np.array([[px, py, z]]))
            if ok[0] and 0 <= uv[0, 0] < 360 and 0 <= uv[0, 1] < 640:
                cv2.circle(im, (int(uv[0, 0]), int(uv[0, 1])), 1, col, -1)
    p, ro = pitch_roll(Rwc)
    cv2.putText(im, f'#{n} pitch {p:.1f} roll {ro:.1f} h {C[2]:.3f} dt {abs(wall[k]-w)*1000:.0f}ms', (4, 14), 0, 0.4, (255, 255, 255), 1)
    outs.append(im)
cv2.imwrite(f'chk_s{seed}_{"_".join(map(str, ns))}.jpg', np.hstack(outs))
