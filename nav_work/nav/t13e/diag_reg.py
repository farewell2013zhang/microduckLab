"""t13e/diag_reg.py: registration residual of the carried frame before (floor homography of the given step) vs now, phase correlation
on the whole picture (Hann window), twin val vs sim sets; residual vs per-frame rotation (pitch/yaw components)."""
import sys, glob, numpy as np, cv2
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t13c')
import train_t13c as T, motion_net as MN, os
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t13e'); import regfix
VS = '/Users/samsung-pc/MicroduckLab/vision-sim/data/'
rng = np.random.default_rng(0)
for name, d, n in [('twin', 'twin_t13c_val', 120), ('t13c', 'datagen_t13c', 10)]:
    ps = sorted(glob.glob(VS + d + '/*.npz')); ps = [ps[i] for i in rng.choice(len(ps), n, replace=False)]
    rows = []
    for p in ps:
        S = T.scene_raw(p)
        if os.environ.get('FIX'): S = regfix.fix_scene(S)
        for f in range(2, len(S['fr'])):
            w = cv2.Rodrigues(S['rel'][f])[0][:, 0]
            if np.degrees(np.linalg.norm(w)) < 1.0: continue
            now = S['fr'][f].astype(np.float32); prev = S['fr'][f - 1].astype(np.float32)
            pc, valid = MN.carried(prev, S['rel'][f], S['step'][f], S['normal'][f - 1], float(S['height'][f - 1]), S['K'])
            a = cv2.cvtColor(now.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32); b = cv2.cvtColor(pc.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
            v = valid > 0.5 if valid.dtype != bool else valid
            b = np.where(v, b, a)
            win = cv2.createHanningWindow((a.shape[1], a.shape[0]), cv2.CV_32F)
            (dx, dy), resp = cv2.phaseCorrelate(b, a, win)
            # also uncompensated shift (prev raw) to show the rotation's size
            (rx, ry), _ = cv2.phaseCorrelate(cv2.cvtColor(prev.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32), a, win)
            e = np.abs(a - b)[v].mean() if v.any() else np.nan
            rows.append((dx, dy, rx, ry, resp, e, *np.degrees(w)))
    R = np.array(rows)
    good = R[:, 4] > 0.1
    print(f'{name}: n{len(R)} raw shift med |.| {np.median(np.hypot(R[:,2],R[:,3])):.2f}px | residual med |.| {np.median(np.hypot(R[good,0],R[good,1])):.2f}px p90 {np.percentile(np.hypot(R[good,0],R[good,1]),90):.2f} | resid dx~rawx slope {np.polyfit(R[good,2],R[good,0],1)[0]:.3f} dy~rawy {np.polyfit(R[good,3],R[good,1],1)[0]:.3f} | mean dx {R[good,0].mean():.2f} dy {R[good,1].mean():.2f} | abs diff {np.nanmedian(R[:,5]):.1f}')
