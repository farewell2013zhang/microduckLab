"""diag3.py: render the colour-map prediction for single query frames (per pixel, the frame's own true pose in the own
map) next to the real image. Q=spin, frames chosen across the spin."""
import os, sys, math, numpy as np
sys.argv = ['strip2.py']
exec(open('strip2.py').read())
seed = int(os.environ.get('SEED', '8')); qi = int(os.environ.get('Q', '3'))
g, h, Rm, t, th = load_grid3(seed); PR = prior_map(g); fr = frames3(seed)
sp = spins([(f[0], f[1], f[2]) for f in fr]); walls = np.array([f[4] for f in fr])
pm_all = np.array([Rm.T @ (np.array(f[1][:2]) - t) for f in fr]); hm_all = np.array([f[1][2] - th for f in fr])
a, b = sp[qi]; CMo = ColourMap3(g, h)
for k in range(0, len(fr), FSTEP):
    if walls[k] <= walls[a] - GAP:
        C, Rwc = cam_pose(fr[k][3], pm_all[k][0], pm_all[k][1], hm_all[k]); CMo.add(lab(cv2.imread(fr[k][0])), C, Rwc)
FM, FN, OM, ON = CMo.snapshot()
uu, vv = np.meshgrid(np.arange(0, 360, 2), np.arange(0, 640, 2)); uu, vv = uu.ravel(), vv.ravel()
outs = []
for k in np.linspace(a, b, 4).astype(int):
    C, Rwc = cam_pose(fr[k][3], pm_all[k][0], pm_all[k][1], hm_all[k])
    d = pix_dir(Rwc, uu, vv); hor = np.hypot(d[:, 0], d[:, 1]); az = np.arctan2(d[:, 1], d[:, 0]); tz = d[:, 2] / hor
    n = len(az); r, oi, oj = ray_first(g, h, np.full(n, C[0]), np.full(n, C[1]), az)
    gd = np.where(tz < -1e-3, C[2] / np.maximum(-tz, 1e-6), np.inf)
    out = np.full((n, 3), np.nan, np.float32); kind = np.zeros(n, int)
    fl = gd < r
    x = C[0] + np.cos(az) * np.where(fl, gd, 0); y = C[1] + np.sin(az) * np.where(fl, gd, 0)
    i = np.floor((x - h['x0']) / h['res']).astype(int); j = np.floor((y - h['y0']) / h['res']).astype(int)
    ok = fl & (i >= 0) & (j >= 0) & (i < h['w']) & (j < h['h'])
    ok2 = ok.copy(); ok2[ok] = FN[j[ok], i[ok]] >= 1
    out[ok2] = FM[j[ok2], i[ok2]]; kind[fl] = 1
    z = C[2] + r * tz
    for m in np.where(~fl & np.isfinite(r) & (z >= 0) & (z < NB * BH))[0]:
        if 0 <= oj[m] < h['h'] and 0 <= oi[m] < h['w']:
            c, okc = obstacle_colour(OM, ON, oj[m], oi[m], int(z[m] / BH))
            if okc:
                out[m] = c
            kind[m] = 2
    P = out.reshape(320, 180, 3)
    real = lab(cv2.imread(fr[k][0]))[::2, ::2]
    dE = np.linalg.norm(real - P, axis=2)
    def toim(S):
        S2 = np.nan_to_num(S.copy(), nan=0); S2[..., 0] *= 255 / 100; S2[..., 1:] += 128
        im = cv2.cvtColor(np.clip(S2, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR); im[np.isnan(S[..., 0])] = (60, 0, 60); return im
    kd = np.zeros((320, 180, 3), np.uint8); K = kind.reshape(320, 180); kd[K == 1] = (40, 90, 40); kd[K == 2] = (40, 40, 160)
    pan = np.hstack([toim(real), toim(P), kd])
    cv2.putText(pan, f'f{k} dE med {np.nanmedian(dE):.0f}', (3, 12), 0, 0.4, (255, 255, 255), 1)
    outs.append(pan)
cv2.imwrite(f'diag3_s{seed}_q{qi}.jpg', np.vstack([np.hstack(outs[:2]), np.hstack(outs[2:])]))
