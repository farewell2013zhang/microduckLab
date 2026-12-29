"""t59/diag59/flowA.py TAG F...: does the flow follow the mover? per lag: true mover shift u (truth centroid of frame k in frame f's
rotation-compensated coords), predicted normal component n.u on the truth's textured px vs the measured normal flow D (median ratio
D/(n.u) over px with |n.u| >= 1; 1 = flow follows the mover, 0 = flow stays with the background); valid fraction."""
import sys, pickle, numpy as np, cv2, json
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; D = f'{N}/t59'; DG = f'{D}/diag59'
sys.path.insert(0, f'{N}/seg44'); sys.path.insert(0, f'{N}/t53/e51'); sys.path.insert(0, f'{N}/t58'); sys.path.append(D)
import ref46 as M, render44 as R4, lk51 as LK, truth59 as TR
tag = sys.argv[1]; FS = [int(x) for x in sys.argv[2:]]
R = pickle.load(open(f'{DG}/out/{tag}.diag.pkl', 'rb')); S0 = TR.seg(tag); Z = dict(npx=S0['npx'])
KF = np.array(json.load(open(f'{D}/vsim/K/{tag}.json'))['K'], float); KH = KF.copy(); KH[:2] /= 2; KH[0, 2] = (KF[0, 2] + .5) / 2 - .5; KH[1, 2] = (KF[1, 2] + .5) / 2 - .5
Zp = np.load(f'{D}/root/diag45/out/{tag}.pose45.npz')
for f in FS:
    tm = LK.truth_half(S0, Z, f, R4); Fr = R['F'][f]; r = Fr['roi']; img = np.full((M.H, M.W), -1); img[r['ys'], r['xs']] = np.arange(len(r['ys']))
    sel = tm & Fr['tex']; ii = img[sel]; ys, xs = np.nonzero(tm); c0 = np.array([xs.mean(), ys.mean()])
    nx = r['nx'][ii].astype(np.float32); ny = r['ny'][ii].astype(np.float32); out = []
    for j, L in enumerate(Fr['lag']):
        k = f + int(L); tk = LK.truth_half(S0, Z, k, R4)
        if not tk.any(): continue
        Rk = Zp['Re'][k].T @ Zp['Re'][f]; Hm = KH @ Rk @ np.linalg.inv(KH); yk, xk = np.nonzero(tk)
        q = np.linalg.inv(Hm) @ np.array([xk.mean(), yk.mean(), 1.0]); u = q[:2] / q[2] - c0
        pn = nx * u[0] + ny * u[1]; d = r['D'][j, ii].astype(np.float32); v = r['V'][j, ii]; m = v & (np.abs(pn) >= 1)
        out.append((int(L), np.round(u, 1).tolist(), round(float(np.median(d[m] / pn[m])), 2) if m.sum() > 5 else None, round(float(v.mean()), 2)))
    print(f'=== f{f}: (lag, true shift u, median D/(n.u), valid frac)'); [print('   ', o) for o in out]
