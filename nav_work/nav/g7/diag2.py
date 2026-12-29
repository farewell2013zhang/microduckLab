import os, sys, math, numpy as np
sys.argv = ['strip2.py']  # no seeds: only definitions
exec(open('strip2.py').read())
seed = 8; qi = int(os.environ.get('Q', '3'))
g, h, Rm, t, th = load_grid3(seed); PR = prior_map(g); fr = frames3(seed)
sp = spins([(f[0], f[1], f[2]) for f in fr]); walls = np.array([f[4] for f in fr])
pm_all = np.array([Rm.T @ (np.array(f[1][:2]) - t) for f in fr]); hm_all = np.array([f[1][2] - th for f in fr])
a, b = sp[qi]; CMo = ColourMap3(g, h)
for k in range(0, len(fr), FSTEP):
    if walls[k] <= walls[a] - GAP:
        C, Rwc = cam_pose(fr[k][3], pm_all[k][0], pm_all[k][1], hm_all[k]); CMo.add(lab(cv2.imread(fr[k][0])), C, Rwc)
CMs = CMo.snapshot()
frs, hcs, fos = [], [], []
for k in range(a, b + 1):
    C, Rwc = cam_pose(fr[k][3], 0.0, 0.0, fr[k][2][2]); frs.append((lab(cv2.imread(fr[k][0])), Rwc)); hcs.append(C[2]); fos.append(np.hypot(C[0], C[1]))
hc, fo = float(np.mean(hcs)), float(np.mean(fos)); Qo = query3(frs)
off_true = math.degrees(float(np.angle(np.mean([np.exp(1j * (fr[k][1][2] - th - fr[k][2][2])) for k in range(a, b + 1)]))))
p_true = pm_all[a:b + 1].mean(0)
print('spin frames', b - a + 1, 'pos spread', np.ptp(pm_all[a:b+1], 0).round(2), 'off_true', round(off_true, 1))
P, W = predict3(g, h, CMs, PR, p_true, hc, fo)
for dh in (-6, -3, 0, 3, 6):
    Q = shift(Qo, off_true + dh)
    d = np.linalg.norm(Q - P, axis=2)
    print('heading shift', dh, 'median dE', round(float(np.nanmedian(d)), 1), 'per row', np.round(np.nanmedian(d, 1), 0).astype(int).tolist())
for dr in (-2, -1, 1, 2):
    Q = np.roll(shift(Qo, off_true), dr, axis=0); d = np.linalg.norm(Q - P, axis=2)
    print('row shift', dr, round(float(np.nanmedian(d)), 1))
# pose spread of the query: yaw error between odom and truth during the spin
o = [math.degrees(((fr[k][1][2] - th - fr[k][2][2]) - math.radians(off_true) + math.pi) % (2 * math.pi) - math.pi) for k in range(a, b + 1)]
print('odom vs truth heading drift within spin (deg)', round(min(o), 1), round(max(o), 1))
