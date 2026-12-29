"""dev: per-lag decomposition of the prewarped flow |fl| on static px: om field (rot_correct), 2D rotation fit of fl itself."""
import sys, importlib.util, shutil, os
Nn = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; D = f'{Nn}/t55'
sys.path[:0] = [f'{Nn}/seg44', f'{Nn}/t53/e51', f'{Nn}/t53c']
import numpy as np, cv2
spec = importlib.util.spec_from_file_location('eval53c', f'{Nn}/t53c/eval53.py'); EV = importlib.util.module_from_spec(spec); spec.loader.exec_module(EV)
M, C = EV.M, EV.C
sys.path.insert(0, D); import core55 as X, lk51 as LK, render44 as R4
X.DIAG = True
tag, r = sys.argv[1], int(sys.argv[2]); cd = f'{D}/dev/dec_{r}'; os.makedirs(cd, exist_ok=True)
clip = M.Clip(tag); Sg = dict(np.load(f'{Nn}/t53/seg/{tag}.seg44.npz'))
Rw = C.raw(clip, r, cd, True); F = X.frame_rel55(clip, r, Rw, cd)
tmh = LK.truth_half(Sg, clip.Z, r, R4) if clip.Z['npx'][r] > 0 else np.zeros((M.H, M.W), bool)
st = ~(cv2.dilate(tmh.astype(np.uint8), np.ones((31, 31), np.uint8)) > 0) & F['tex']
B2 = X.rot_basis2()
print('yaw rate truth mover', clip.Z['yawr'][r], 'cam turn rate deg/s', np.degrees(X.sensor_rot_sig(clip, r, r) ))
for j, k in enumerate(Rw['ks']):
    fl = Rw['fl'][j].astype(np.float32); v = C._valid(fl, Rw['ph'][j], Rw['inb'][j]) & st
    if v.sum() < 50: continue
    ys, xs = np.nonzero(v)
    RF = np.einsum('k,kchw->chw', F['om'][j].astype(np.float32), B2)
    A = np.concatenate([B2[:, 0, ys, xs].T, B2[:, 1, ys, xs].T]); y = np.concatenate([fl[ys, xs, 0], fl[ys, xs, 1]])
    w = np.ones(len(y))
    for _ in range(5):
        o = np.linalg.lstsq(A * w[:, None], y * w, rcond=None)[0]; res = y - A @ o; s = max(1.4826 * np.median(np.abs(res)), 0.3); w = 1 / (1 + (res / (2.5 * s)) ** 2)
    R2 = np.einsum('k,kchw->chw', o.astype(np.float32), B2)
    Rk, tk = clip.rel(r, int(k)); ang = np.degrees(np.arccos(np.clip((np.trace(Rk) - 1) / 2, -1, 1)))
    print(f'lag {int(k)-r:4d} sensor rot {ang:5.1f} deg |t| {100*np.linalg.norm(tk):5.1f} cm  |fl| {np.median(np.hypot(fl[ys,xs,0],fl[ys,xs,1])):6.1f}'
          f'  |RFom| {np.median(np.hypot(RF[0,ys,xs],RF[1,ys,xs])):6.1f} |fl-RFom| {np.median(np.hypot(fl[ys,xs,0]-RF[0,ys,xs],fl[ys,xs,1]-RF[1,ys,xs])):6.1f}'
          f'  om {np.round(np.degrees(F["om"][j]),2)}  2Dfit {np.round(np.degrees(o),2)} |R2| {np.median(np.hypot(R2[0,ys,xs],R2[1,ys,xs])):6.1f} |fl-R2| {np.median(np.hypot(fl[ys,xs,0]-R2[0,ys,xs],fl[ys,xs,1]-R2[1,ys,xs])):6.1f}  n {len(xs)}')
shutil.rmtree(cd)
